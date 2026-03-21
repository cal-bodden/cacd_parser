#!/usr/bin/env python3
"""
Vault Search — Busca semântica nas notas do vault CACD.

Dado um texto (questão, item, tema), retorna os trechos mais relevantes
das notas pessoais indexadas pelo vault_indexer.py.

Usage:
    python vault_search.py "Paz de Vestfália soberania"
    python vault_search.py "princípio da legalidade" --discipline Direito
    python vault_search.py "Guerra do Paraguai" --top-k 10
    python vault_search.py --batch provas_md/TPS_2024_manha.md -o respostas/
"""

import argparse
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from vault_indexer import INDEX_DIR, EMBEDDING_MODEL

# ─── Data Classes ────────────────────────────────────────────────────────────


@dataclass
class VaultResult:
    content: str            # texto do chunk
    source_file: str        # caminho relativo no vault
    section_title: str      # título da seção
    discipline: str         # disciplina canônica
    theme_path: str         # caminho temático
    score: float            # similaridade (0 = idêntico no ChromaDB distance)


# ─── Search Engine ───────────────────────────────────────────────────────────


class VaultSearchEngine:
    """Motor de busca semântica sobre o vault indexado."""

    def __init__(self, index_dir: Path = INDEX_DIR):
        self._index_dir = index_dir
        self._model = None
        self._client = None
        self._collection = None

    def _ensure_loaded(self):
        """Carrega modelo e índice sob demanda (lazy loading)."""
        if self._collection is not None:
            return

        if not self._index_dir.exists():
            print("Erro: índice não encontrado. Execute vault_indexer.py primeiro.",
                  file=sys.stderr)
            sys.exit(1)

        self._model = SentenceTransformer(EMBEDDING_MODEL)
        self._client = chromadb.PersistentClient(path=str(self._index_dir))

        try:
            self._collection = self._client.get_collection("vault_notes")
        except ValueError:
            print("Erro: collection 'vault_notes' não encontrada. "
                  "Execute vault_indexer.py primeiro.", file=sys.stderr)
            sys.exit(1)

    def search(
        self,
        query: str,
        discipline: str | None = None,
        top_k: int = 5,
    ) -> list[VaultResult]:
        """Busca os chunks mais relevantes para a query.

        Args:
            query: texto livre (questão, item, tema)
            discipline: filtra por disciplina canônica (opcional)
            top_k: número de resultados
        """
        self._ensure_loaded()

        embedding = self._model.encode(query).tolist()

        where_filter = None
        if discipline:
            where_filter = {"discipline": discipline}

        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        vault_results = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # ChromaDB cosine distance: 0 = idêntico, 2 = oposto
            # Convertemos para similaridade: 1 = idêntico, 0 = ortogonal
            similarity = 1 - (dist / 2)
            vault_results.append(VaultResult(
                content=doc,
                source_file=meta["source_file"],
                section_title=meta["section_title"],
                discipline=meta["discipline"],
                theme_path=meta.get("theme_path", ""),
                score=similarity,
            ))

        return vault_results

    def search_question(
        self,
        context: str,
        item_text: str,
        discipline: str | None = None,
        top_k: int = 5,
    ) -> list[VaultResult]:
        """Busca otimizada para questões de prova.

        Combina o contexto e o item para uma query mais precisa.
        """
        # Monta query: prioriza o item, mas inclui contexto para dar escopo
        # Trunca contexto para não dominar a query
        ctx_truncated = context[:500] if context else ""
        query = f"{item_text}\n\n{ctx_truncated}".strip()
        return self.search(query, discipline=discipline, top_k=top_k)


# ─── Batch Processing ───────────────────────────────────────────────────────

# Regex para parsear o markdown gerado pelo cacd_parser
_QUESTION_RE = re.compile(
    r"^## Questão (\d+)\s*[-—]\s*(\d{4})\s*[-—]\s*(\S+)\s*[-—]\s*(.+)$",
    re.MULTILINE,
)
_ITEM_RE = re.compile(r"^#### Item (\d+)\s*$", re.MULTILINE)
_GABARITO_RE = re.compile(r"^####\s*Gabarito Oficial:\s*(.+)$", re.MULTILINE)


@dataclass
class ParsedItem:
    number: int
    text: str
    gabarito: str


@dataclass
class ParsedQuestion:
    number: int
    year: int
    turno: str
    discipline: str
    context: str
    items: list[ParsedItem]


def parse_exam_markdown(md_text: str) -> list[ParsedQuestion]:
    """Parseia o markdown gerado pelo cacd_parser para extrair questões."""
    questions = []
    q_matches = list(_QUESTION_RE.finditer(md_text))

    for i, qm in enumerate(q_matches):
        q_num = int(qm.group(1))
        year = int(qm.group(2))
        turno = qm.group(3)
        discipline = qm.group(4).strip()

        # Texto desta questão até a próxima
        q_start = qm.end()
        q_end = q_matches[i + 1].start() if i + 1 < len(q_matches) else len(md_text)
        q_text = md_text[q_start:q_end]

        # Extrai contexto (texto entre o header e o primeiro item)
        item_matches = list(_ITEM_RE.finditer(q_text))
        context = q_text[: item_matches[0].start()].strip() if item_matches else ""
        # Remove header "### Contexto" se existir
        context = re.sub(r"^###\s*Contexto\s*\n", "", context).strip()

        # Extrai itens e gabaritos
        items = []
        gab_matches = list(_GABARITO_RE.finditer(q_text))
        for j, im in enumerate(item_matches):
            item_num = int(im.group(1))
            item_start = im.end()
            # Texto do item vai até o gabarito correspondente
            if j < len(gab_matches):
                item_end = gab_matches[j].start()
                gabarito = gab_matches[j].group(1).strip()
            else:
                item_end = (
                    item_matches[j + 1].start()
                    if j + 1 < len(item_matches)
                    else len(q_text)
                )
                gabarito = "?"
            item_text = q_text[item_start:item_end].strip()
            items.append(ParsedItem(number=item_num, text=item_text, gabarito=gabarito))

        questions.append(ParsedQuestion(
            number=q_num,
            year=year,
            turno=turno,
            discipline=discipline,
            context=context,
            items=items,
        ))

    return questions


def generate_vault_responses(
    questions: list[ParsedQuestion],
    engine: VaultSearchEngine,
    top_k: int = 5,
) -> str:
    """Gera markdown com notas do vault para cada questão/item."""
    lines = []

    exam_info = questions[0] if questions else None
    if exam_info:
        lines.append(
            f"# Notas do Vault — TPS {exam_info.year} {exam_info.turno}\n"
        )
    else:
        lines.append("# Notas do Vault\n")

    for q in questions:
        lines.append(f"## Questão {q.number} — {q.discipline}\n")

        for item in q.items:
            lines.append(f"### Item {item.number}")
            lines.append(f"> {item.text}\n")
            lines.append(f"**Gabarito: {item.gabarito}**\n")

            results = engine.search_question(
                context=q.context,
                item_text=item.text,
                discipline=q.discipline,
                top_k=top_k,
            )

            if results:
                lines.append("**Notas relacionadas:**\n")
                for k, r in enumerate(results, 1):
                    # Título com fonte
                    header = f"{k}. **{r.section_title}**"
                    if r.theme_path:
                        header += f" — _{r.theme_path}_"
                    header += f" (`{r.source_file}`)"
                    lines.append(header)

                    # Conteúdo como blockquote (truncado se muito grande)
                    preview = r.content
                    if len(preview) > 800:
                        preview = preview[:800] + " [...]"
                    for line in preview.split("\n"):
                        lines.append(f"> {line}")

                    lines.append(f"> *(similaridade: {r.score:.2f})*\n")
            else:
                lines.append("*Nenhuma nota encontrada no vault.*\n")

            lines.append("---\n")

    return "\n".join(lines)


def process_batch(
    input_path: Path,
    output_dir: Path,
    engine: VaultSearchEngine,
    top_k: int = 5,
):
    """Processa um arquivo de prova e gera arquivo de respostas do vault."""
    md_text = input_path.read_text(encoding="utf-8")
    questions = parse_exam_markdown(md_text)

    if not questions:
        print(f"  Nenhuma questão encontrada em {input_path.name}")
        return

    print(f"  {input_path.name}: {len(questions)} questões, "
          f"{sum(len(q.items) for q in questions)} itens")

    result_md = generate_vault_responses(questions, engine, top_k=top_k)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_name = input_path.stem + "_vault.md"
    out_path = output_dir / out_name
    out_path.write_text(result_md, encoding="utf-8")
    print(f"  → {out_path}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def format_results(results: list[VaultResult], verbose: bool = False) -> str:
    """Formata resultados para exibição no terminal."""
    if not results:
        return "Nenhum resultado encontrado."

    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"\n{'─' * 60}")
        lines.append(f"  [{i}] {r.section_title}  (similaridade: {r.score:.2f})")
        lines.append(f"  📁 {r.source_file}")
        if r.theme_path:
            lines.append(f"  🏷  {r.theme_path}")
        lines.append(f"  📚 {r.discipline}")
        lines.append(f"{'─' * 60}")

        preview = r.content
        if not verbose and len(preview) > 500:
            preview = preview[:500] + "\n  [...]"
        # Indenta o conteúdo
        for line in preview.split("\n"):
            lines.append(f"  {line}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Busca semântica nas notas do vault CACD."
    )
    parser.add_argument(
        "query", nargs="?",
        help="Texto para buscar (questão, tema, etc.)",
    )
    parser.add_argument(
        "--discipline", "-d",
        help="Filtra por disciplina (ex: 'Direito', 'História do Brasil')",
    )
    parser.add_argument(
        "--top-k", "-k", type=int, default=5,
        help="Número de resultados (padrão: 5)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Mostra conteúdo completo dos chunks",
    )
    parser.add_argument(
        "--batch", "-b", type=Path,
        help="Processa arquivo de prova (.md gerado pelo parser) em batch",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=Path("vault_responses"),
        help="Diretório de saída para modo batch (padrão: vault_responses/)",
    )
    parser.add_argument(
        "--index-dir", type=Path, default=INDEX_DIR,
        help=f"Diretório do índice (padrão: {INDEX_DIR})",
    )
    args = parser.parse_args()

    engine = VaultSearchEngine(index_dir=args.index_dir)

    # Modo batch: processa arquivo(s) de prova
    if args.batch:
        if args.batch.is_dir():
            # Processa todos os .md no diretório
            md_files = sorted(args.batch.glob("TPS_*.md"))
            if not md_files:
                print(f"Nenhum arquivo TPS_*.md em {args.batch}")
                sys.exit(1)
            print(f"Processando {len(md_files)} provas...")
            for f in md_files:
                process_batch(f, args.output, engine, top_k=args.top_k)
        elif args.batch.is_file():
            process_batch(args.batch, args.output, engine, top_k=args.top_k)
        else:
            print(f"Arquivo não encontrado: {args.batch}", file=sys.stderr)
            sys.exit(1)
        return

    # Modo interativo: busca única
    if not args.query:
        parser.print_help()
        sys.exit(1)

    results = engine.search(
        query=args.query,
        discipline=args.discipline,
        top_k=args.top_k,
    )

    print(format_results(results, verbose=args.verbose))


if __name__ == "__main__":
    main()
