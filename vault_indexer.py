#!/usr/bin/env python3
"""
Vault Indexer — Indexa notas do vault CACD para busca semântica.

Percorre o vault Obsidian, quebra as notas em chunks por seção,
gera embeddings com sentence-transformers e persiste no ChromaDB.

Usage:
    python vault_indexer.py                  # indexação incremental
    python vault_indexer.py --reindex        # força re-indexação total
    python vault_indexer.py --stats          # mostra estatísticas do índice
"""

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# ─── Configuração ────────────────────────────────────────────────────────────

VAULT_DIR = Path("/home/cal/Documents/CACD_Vault_2025")
INDEX_DIR = Path.home() / ".cache" / "cacd_vault_index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_MAX_CHARS = 3000
CHUNK_MIN_CHARS = 50
DOCTOR_SAMPLE_SIZE = 5

# Mapeamento pasta do vault → disciplina canônica (mesmo nome do parser)
FOLDER_TO_DISCIPLINE = {
    "01 - LÍNGUA PORTUGUESA": "Língua Portuguesa",
    "02 - LÍNGUA INGLESA": "Língua Inglesa",
    "03 - HISTÓRIA DO BRASIL": "História do Brasil",
    "04 - HISTÓRIA MUNDIAL": "História Mundial",
    "05 - POLÍTICA INTERNACIONAL": "Política Internacional",
    "06 - GEOGRAFIA": "Geografia",
    "07 - ECONOMIA": "Economia",
    "08 - DIREITO": "Direito",
    "09 - IDIOMA ADICIONAL (2ª Fase)": "Idioma Adicional",
    "10 - SIMULADOS & EXERCÍCIOS": "Simulados",
    "11 - FLASHCARDS & MAPAS MENTAIS": "Flashcards",
    "12 - RECURSOS ADICIONAIS": "Recursos",
}

# ─── Chunking ────────────────────────────────────────────────────────────────


@dataclass
class Chunk:
    content: str
    indexed_text: str       # texto enriquecido usado para embedding
    source_file: str        # caminho relativo ao vault
    section_title: str      # título da seção (## ou #)
    discipline: str         # disciplina canônica
    theme_path: str         # caminho temático completo (pastas intermediárias)
    content_hash: str       # hash do conteúdo para deduplicação


def detect_discipline(rel_path: Path) -> str:
    """Detecta disciplina a partir da pasta raiz do arquivo no vault."""
    parts = rel_path.parts
    if parts:
        top_folder = parts[0]
        return FOLDER_TO_DISCIPLINE.get(top_folder, "Outros")
    return "Outros"


def build_theme_path(rel_path: Path) -> str:
    """Constrói o caminho temático a partir das pastas intermediárias.

    Ex: '03 - HISTÓRIA DO BRASIL/05 - O Segundo Reinado/5.2 - Política externa'
    → 'História do Brasil > O Segundo Reinado > Política externa'
    """
    parts = []
    for p in rel_path.parent.parts:
        # Remove prefixos numéricos tipo "03 - ", "5.2 - "
        clean = re.sub(r"^\d+[\.\d]*\s*-\s*", "", p).strip()
        if clean:
            parts.append(clean)
    return " > ".join(parts) if parts else ""


def clean_obsidian_syntax(text: str) -> str:
    """Remove sintaxe específica do Obsidian que não ajuda na busca."""
    # Remove wikilinks [[texto]] → texto, [[arquivo|texto]] → texto
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    # Remove tags #tag
    text = re.sub(r"(?<!\S)#\w[\w/]*", "", text)
    # Remove frontmatter YAML
    text = re.sub(r"^---\n.*?\n---\n?", "", text, flags=re.DOTALL)
    # Remove callouts vazios
    text = re.sub(r"^>\s*\[!.*?\]\s*$", "", text, flags=re.MULTILINE)
    return text.strip()


def build_indexed_text(
    source_file: str,
    section_title: str,
    discipline: str,
    theme_path: str,
    content: str,
) -> str:
    """Monta um texto enriquecido para melhorar a recuperação semântica."""
    header_parts = [
        f"Disciplina: {discipline}",
        f"Arquivo: {source_file}",
        f"Seção: {section_title}",
    ]
    if theme_path:
        header_parts.append(f"Tema: {theme_path}")
    header = "\n".join(header_parts)
    return f"{header}\n\n{content}".strip()


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Divide texto markdown em seções por headers (# ou ##).

    Retorna lista de (título_da_seção, conteúdo).
    """
    # Regex para headers markdown nível 1-3
    header_pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)

    sections = []
    matches = list(header_pattern.finditer(text))

    if not matches:
        # Sem headers — retorna o texto inteiro como uma seção
        return [("(sem título)", text.strip())]

    # Texto antes do primeiro header
    pre_header = text[: matches[0].start()].strip()
    if pre_header and len(pre_header) >= CHUNK_MIN_CHARS:
        sections.append(("(introdução)", pre_header))

    for i, match in enumerate(matches):
        title = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body and len(body) >= CHUNK_MIN_CHARS:
            sections.append((title, body))

    return sections


def split_large_chunk(text: str, max_chars: int) -> list[str]:
    """Subdivide chunk grande em pedaços menores por parágrafos."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = text.split("\n\n")
    chunks = []
    current = []
    current_len = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if current_len + len(para) > max_chars and current:
            chunks.append("\n\n".join(current))
            current = []
            current_len = 0
        current.append(para)
        current_len += len(para)

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def chunk_file(file_path: Path, vault_dir: Path) -> list[Chunk]:
    """Processa um arquivo .md e retorna lista de chunks."""
    rel_path = file_path.relative_to(vault_dir)
    discipline = detect_discipline(rel_path)
    theme_path = build_theme_path(rel_path)

    try:
        text = file_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as e:
        print(f"  ⚠ Erro ao ler {rel_path}: {e}")
        return []

    text = clean_obsidian_syntax(text)
    if len(text) < CHUNK_MIN_CHARS:
        return []

    sections = split_into_sections(text)
    chunks = []

    for title, body in sections:
        sub_chunks = split_large_chunk(body, CHUNK_MAX_CHARS)
        for i, sub in enumerate(sub_chunks):
            if len(sub) < CHUNK_MIN_CHARS:
                continue
            suffix = f" (parte {i + 1})" if len(sub_chunks) > 1 else ""
            content_hash = hashlib.md5((str(rel_path) + title + sub).encode()).hexdigest()
            chunks.append(Chunk(
                content=sub,
                indexed_text=build_indexed_text(
                    source_file=str(rel_path),
                    section_title=f"{title}{suffix}",
                    discipline=discipline,
                    theme_path=theme_path,
                    content=sub,
                ),
                source_file=str(rel_path),
                section_title=f"{title}{suffix}",
                discipline=discipline,
                theme_path=theme_path,
                content_hash=content_hash,
            ))

    return chunks


# ─── Indexação ───────────────────────────────────────────────────────────────

def get_chroma_client(index_dir: Path) -> chromadb.ClientAPI:
    """Cria/abre o banco ChromaDB persistente."""
    index_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(index_dir))


def get_or_create_collection(
    client: chromadb.ClientAPI,
) -> chromadb.Collection:
    """Obtém ou cria a collection do vault."""
    return client.get_or_create_collection(
        name="vault_notes",
        metadata={"hnsw:space": "cosine"},
    )


def load_file_registry(index_dir: Path) -> dict[str, float]:
    """Carrega registro de arquivos já indexados (path → mtime)."""
    registry_path = index_dir / "file_registry.json"
    if registry_path.exists():
        return json.loads(registry_path.read_text())
    return {}


def save_file_registry(index_dir: Path, registry: dict[str, float]):
    """Salva registro de arquivos indexados."""
    registry_path = index_dir / "file_registry.json"
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2))


def get_collection_count(collection: chromadb.Collection) -> int:
    """Obtém total da collection, tolerando falhas do backend."""
    try:
        return collection.count()
    except Exception:
        return -1


def resolve_max_batch_size(client: chromadb.ClientAPI, default: int = 512) -> int:
    """Descobre o batch size suportado pelo backend do Chroma."""
    if hasattr(client, "get_max_batch_size"):
        try:
            value = client.get_max_batch_size()
            if isinstance(value, int) and value > 0:
                return value
        except Exception:
            pass

    value = getattr(client, "max_batch_size", None)
    if isinstance(value, int) and value > 0:
        return value

    return default


def flush_pending_batch(
    collection: chromadb.Collection,
    pending_ids: list[str],
    pending_docs: list[str],
    pending_embeds: list[list[float]],
    pending_metas: list[dict],
    max_batch_size: int,
) -> int:
    """Persiste os itens pendentes em sublotes compatíveis com o backend."""
    added = 0
    while pending_ids:
        current_size = min(len(pending_ids), max_batch_size)
        collection.add(
            ids=pending_ids[:current_size],
            documents=pending_docs[:current_size],
            embeddings=pending_embeds[:current_size],
            metadatas=pending_metas[:current_size],
        )
        del pending_ids[:current_size]
        del pending_docs[:current_size]
        del pending_embeds[:current_size]
        del pending_metas[:current_size]
        added += current_size
    return added


def inspect_index(index_dir: Path = INDEX_DIR) -> dict:
    """Inspeciona a saúde do índice local."""
    report = {
        "index_dir_exists": index_dir.exists(),
        "registry_exists": (index_dir / "file_registry.json").exists(),
        "collection_exists": False,
        "collection_count": 0,
        "sample": [],
        "errors": [],
    }

    if not index_dir.exists():
        report["errors"].append("Diretório do índice não existe.")
        return report

    try:
        client = get_chroma_client(index_dir)
        collection = client.get_collection("vault_notes")
        report["collection_exists"] = True
        report["collection_count"] = get_collection_count(collection)
        sample = collection.get(limit=DOCTOR_SAMPLE_SIZE, include=["documents", "metadatas"])
        for doc, meta in zip(sample.get("documents", []), sample.get("metadatas", [])):
            preview = (doc or "").strip().replace("\n", " ")
            if len(preview) > 120:
                preview = preview[:120] + "..."
            report["sample"].append({
                "source_file": meta.get("source_file", "?"),
                "section_title": meta.get("section_title", "?"),
                "preview": preview,
            })
    except Exception as exc:
        report["errors"].append(str(exc))

    if report["collection_exists"] and report["collection_count"] == 0:
        report["errors"].append("Collection existe, mas está vazia.")

    if report["collection_exists"] and not report["registry_exists"]:
        report["errors"].append("file_registry.json ausente; indexação incremental está inconsistente.")

    return report


def print_index_report(report: dict):
    """Mostra relatório resumido da saúde do índice."""
    print("Diagnóstico do índice")
    print(f"  Diretório existe: {'sim' if report['index_dir_exists'] else 'não'}")
    print(f"  file_registry.json: {'sim' if report['registry_exists'] else 'não'}")
    print(f"  Collection vault_notes: {'sim' if report['collection_exists'] else 'não'}")
    print(f"  Total de chunks: {report['collection_count']}")
    if report["sample"]:
        print("  Amostra:")
        for item in report["sample"]:
            print(f"    - {item['source_file']} | {item['section_title']}")
            print(f"      {item['preview']}")
    if report["errors"]:
        print("  Problemas detectados:")
        for err in report["errors"]:
            print(f"    - {err}")


def index_vault(
    vault_dir: Path = VAULT_DIR,
    index_dir: Path = INDEX_DIR,
    force_reindex: bool = False,
) -> dict:
    """Indexa (ou atualiza) o vault no ChromaDB.

    Retorna estatísticas da indexação.
    """
    print(f"Vault: {vault_dir}")
    print(f"Índice: {index_dir}")
    print(f"Modelo: {EMBEDDING_MODEL}")
    print()

    # Carrega modelo de embeddings
    print("Carregando modelo de embeddings...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print("Modelo carregado.")
    print()

    # Abre ChromaDB
    client = get_chroma_client(index_dir)

    if force_reindex:
        # Apaga collection existente
        try:
            client.delete_collection("vault_notes")
            print("Índice anterior removido.")
        except ValueError:
            pass

    collection = get_or_create_collection(client)

    # Registro de arquivos para indexação incremental
    registry = {} if force_reindex else load_file_registry(index_dir)

    # Descobre todos os .md no vault
    md_files = sorted(vault_dir.rglob("*.md"))
    # Ignora arquivos dentro de .obsidian
    md_files = [f for f in md_files if ".obsidian" not in f.parts]

    print(f"Arquivos .md encontrados: {len(md_files)}")

    stats = {
        "files_total": len(md_files),
        "files_indexed": 0,
        "files_skipped": 0,
        "files_empty_after_cleaning": 0,
        "chunks_added": 0,
        "chunks_removed": 0,
        "chunks_generated": 0,
        "chunks_persisted_final": 0,
    }

    # Identifica arquivos que precisam ser (re)indexados
    files_to_index = []
    for f in md_files:
        rel = str(f.relative_to(vault_dir))
        mtime = f.stat().st_mtime
        if rel in registry and abs(registry[rel] - mtime) < 0.01:
            stats["files_skipped"] += 1
            continue
        files_to_index.append((f, rel, mtime))

    # Identifica arquivos removidos do vault
    current_files = {str(f.relative_to(vault_dir)) for f in md_files}
    removed_files = set(registry.keys()) - current_files
    if removed_files:
        for rel in removed_files:
            # Remove chunks do arquivo deletado
            existing = collection.get(where={"source_file": rel})
            if existing["ids"]:
                collection.delete(ids=existing["ids"])
                stats["chunks_removed"] += len(existing["ids"])
            del registry[rel]
        print(f"Arquivos removidos do vault: {len(removed_files)} "
              f"({stats['chunks_removed']} chunks removidos)")

    if not files_to_index:
        print("Nenhum arquivo novo ou modificado. Índice está atualizado.")
        save_file_registry(index_dir, registry)
        return stats

    print(f"Arquivos para indexar: {len(files_to_index)}")
    print()

    # Processa arquivos
    max_batch_size = resolve_max_batch_size(client)
    print(f"Batch size efetivo do Chroma: {max_batch_size}")
    pending_ids = []
    pending_docs = []
    pending_embeds = []
    pending_metas = []
    pending_ids_set = set()

    for i, (file_path, rel, mtime) in enumerate(files_to_index, 1):
        # Remove chunks antigos deste arquivo (re-indexação)
        existing = collection.get(where={"source_file": rel})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
            stats["chunks_removed"] += len(existing["ids"])

        chunks = chunk_file(file_path, vault_dir)
        if not chunks:
            registry[rel] = mtime
            stats["files_empty_after_cleaning"] += 1
            continue

        # Gera embeddings para os chunks deste arquivo
        stats["chunks_generated"] += len(chunks)
        texts = [c.indexed_text for c in chunks]
        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        for j, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            doc_id = f"{chunk.content_hash}_{j}"
            if doc_id in pending_ids_set:
                continue  # Evita DuplicateIDError no mesmo batch

            pending_ids_set.add(doc_id)
            pending_ids.append(doc_id)
            pending_docs.append(chunk.content)
            pending_embeds.append(emb)
            pending_metas.append({
                "source_file": chunk.source_file,
                "section_title": chunk.section_title,
                "discipline": chunk.discipline,
                "theme_path": chunk.theme_path,
            })

        # Flush em sublotes compatíveis com o backend
        if len(pending_ids) >= max_batch_size:
            stats["chunks_added"] += flush_pending_batch(
                collection=collection,
                pending_ids=pending_ids,
                pending_docs=pending_docs,
                pending_embeds=pending_embeds,
                pending_metas=pending_metas,
                max_batch_size=max_batch_size,
            )
            pending_ids_set.clear()

        registry[rel] = mtime
        stats["files_indexed"] += 1

        if i % 50 == 0 or i == len(files_to_index):
            print(f"  [{i}/{len(files_to_index)}] {rel}")

    # Flush restante
    if pending_ids:
        stats["chunks_added"] += flush_pending_batch(
            collection=collection,
            pending_ids=pending_ids,
            pending_docs=pending_docs,
            pending_embeds=pending_embeds,
            pending_metas=pending_metas,
            max_batch_size=max_batch_size,
        )

    save_file_registry(index_dir, registry)
    stats["chunks_persisted_final"] = get_collection_count(collection)

    print()
    print(f"Indexação concluída:")
    print(f"  Arquivos indexados: {stats['files_indexed']}")
    print(f"  Arquivos inalterados: {stats['files_skipped']}")
    print(f"  Arquivos sem conteúdo útil: {stats['files_empty_after_cleaning']}")
    print(f"  Chunks gerados: {stats['chunks_generated']}")
    print(f"  Chunks adicionados: {stats['chunks_added']}")
    print(f"  Chunks removidos: {stats['chunks_removed']}")
    print(f"  Total no índice: {stats['chunks_persisted_final']}")

    if stats["chunks_generated"] > 0 and stats["chunks_persisted_final"] == 0:
        raise RuntimeError(
            "Indexação terminou sem persistir chunks. O índice ficou vazio; verifique dependências e backend do ChromaDB."
        )

    return stats


def show_stats(index_dir: Path = INDEX_DIR):
    """Mostra estatísticas do índice existente."""
    if not index_dir.exists():
        print("Índice não encontrado. Execute a indexação primeiro.")
        return

    client = get_chroma_client(index_dir)
    try:
        collection = client.get_collection("vault_notes")
    except ValueError:
        print("Collection não encontrada. Execute a indexação primeiro.")
        return

    total = collection.count()
    print(f"Total de chunks no índice: {total}")

    if total == 0:
        return

    # Conta por disciplina
    registry = load_file_registry(index_dir)
    print(f"Arquivos indexados: {len(registry)}")
    print()

    # Busca todos os metadados para estatísticas
    all_data = collection.get(include=["metadatas"])
    disc_counts: dict[str, int] = {}
    for meta in all_data["metadatas"]:
        disc = meta.get("discipline", "Outros")
        disc_counts[disc] = disc_counts.get(disc, 0) + 1

    print("Chunks por disciplina:")
    for disc, count in sorted(disc_counts.items(), key=lambda x: -x[1]):
        print(f"  {disc}: {count}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Indexa vault CACD para busca semântica."
    )
    parser.add_argument(
        "--reindex", action="store_true",
        help="Força re-indexação completa (apaga índice anterior)",
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="Mostra estatísticas do índice",
    )
    parser.add_argument(
        "--doctor", action="store_true",
        help="Valida a saúde do índice e mostra uma amostra do conteúdo indexado",
    )
    parser.add_argument(
        "--vault-dir", type=Path, default=VAULT_DIR,
        help=f"Diretório do vault (padrão: {VAULT_DIR})",
    )
    parser.add_argument(
        "--index-dir", type=Path, default=INDEX_DIR,
        help=f"Diretório do índice (padrão: {INDEX_DIR})",
    )
    args = parser.parse_args()

    if args.doctor:
        print_index_report(inspect_index(args.index_dir))
        return

    if args.stats:
        show_stats(args.index_dir)
        return

    start = time.time()
    try:
        index_vault(
            vault_dir=args.vault_dir,
            index_dir=args.index_dir,
            force_reindex=args.reindex,
        )
    except RuntimeError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        sys.exit(1)
    elapsed = time.time() - start
    print(f"\nTempo total: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
