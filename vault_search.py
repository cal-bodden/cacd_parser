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
import csv
import re
import sys
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from vault_indexer import INDEX_DIR, EMBEDDING_MODEL, VAULT_DIR, inspect_index

# ─── Configuração ────────────────────────────────────────────────────────────

CRUZAMENTO_DIR = VAULT_DIR / "00 - GESTÃO & METADADOS" / "04 - Provas Anteriores" / "Cruzamentos"
HIGH_CONFIDENCE_THRESHOLD = 0.45
CANDIDATE_THRESHOLD = 0.30
LOW_SIGNAL_THRESHOLD = 0.15
CONTEXT_MAX_CHARS = 260
STOP_PHRASES = [
    "assinale",
    "segundo o autor",
    "segundo a autora",
    "infere-se",
    "depreende-se",
    "entende-se",
    "evidencia-se",
    "poderia ser substituído",
    "sem prejuízo",
    "na construção argumentativa",
    "na narrativa",
]

# ─── Data Classes ────────────────────────────────────────────────────────────


@dataclass
class VaultResult:
    content: str            # texto do chunk
    source_file: str        # caminho relativo no vault
    section_title: str      # título da seção
    discipline: str         # disciplina canônica
    theme_path: str         # caminho temático
    score: float            # similaridade (0 = idêntico no ChromaDB distance)


@dataclass
class CoverageAssessment:
    status: str
    label: str
    reason: str
    best_score: float | None


@dataclass
class ItemSearchReport:
    question_number: int
    item_number: int
    discipline: str
    item_text: str
    query: str
    assessment: CoverageAssessment
    results: list[VaultResult]
    debug_summary: str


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

        if self._collection.count() == 0:
            print(
                "Erro: collection 'vault_notes' está vazia. "
                "Reindexe com `python vault_indexer.py --reindex` e valide com `--doctor`.",
                file=sys.stderr,
            )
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
            # ChromaDB cosine distance com hnsw:space=cosine: 0 = idêntico, 1 = ortogonal
            # distance = 1 - cosine_similarity, logo similaridade = 1 - distance
            similarity = 1 - dist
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
        query = build_exam_query(context=context, item_text=item_text)
        return self.search(query, discipline=discipline, top_k=top_k)


# ─── Batch Processing ───────────────────────────────────────────────────────

# Regex para parsear o markdown gerado pelo cacd_parser
_QUESTION_RE = re.compile(
    r"^## Questão (\d+)\s*[–—-]\s*TPS\s+(\d{4})\s+(\S+)\s*[–—-]\s*(.+)$",
    re.MULTILINE,
)
_ITEM_RE = re.compile(r"^### Item (\d+)\s*$", re.MULTILINE)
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


def normalize_query_text(text: str) -> str:
    """Reduz ruído de linguagem de prova para realçar o tema da consulta."""
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("“", '"').replace("”", '"').replace("’", "'")
    lowered = text.lower()
    for phrase in STOP_PHRASES:
        lowered = lowered.replace(phrase, " ")
    lowered = re.sub(r"\b(certo|errado|anulado)\b", " ", lowered)
    lowered = re.sub(r"\b(item|texto|autor|autora|parágrafo|período|segmento|termo)\b", " ", lowered)
    lowered = re.sub(r"[^0-9a-zà-ÿA-ZÀ-Ÿ\s-]", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def extract_keywords(text: str, max_terms: int = 12) -> list[str]:
    """Extrai termos úteis, preservando ordem e descartando palavras muito curtas."""
    seen = set()
    terms = []
    for token in normalize_query_text(text).split():
        if len(token) < 4:
            continue
        if token in seen:
            continue
        seen.add(token)
        terms.append(token)
        if len(terms) >= max_terms:
            break
    return terms


def build_exam_query(context: str, item_text: str) -> str:
    """Monta uma query mais limpa para itens de prova."""
    item_keywords = extract_keywords(item_text, max_terms=10)
    context_keywords = extract_keywords(context, max_terms=6)
    keyword_line = " ".join(item_keywords + [kw for kw in context_keywords if kw not in item_keywords])
    context_excerpt = re.sub(r"\s+", " ", context).strip()[:CONTEXT_MAX_CHARS]
    parts = [
        normalize_query_text(item_text),
        keyword_line,
    ]
    if context_excerpt:
        parts.append(context_excerpt)
    return "\n".join(part for part in parts if part).strip()


def assess_results(results: list[VaultResult]) -> CoverageAssessment:
    """Classifica cobertura a partir do melhor score."""
    if not results:
        return CoverageAssessment(
            status="nao_anotada",
            label="Nao anotada",
            reason="nenhum resultado retornado",
            best_score=None,
        )

    best_score = results[0].score
    if best_score >= HIGH_CONFIDENCE_THRESHOLD:
        return CoverageAssessment(
            status="anotada",
            label="Anotada",
            reason="ha correspondencia forte no vault",
            best_score=best_score,
        )
    if best_score >= CANDIDATE_THRESHOLD:
        return CoverageAssessment(
            status="candidata",
            label="Candidata",
            reason="ha nota plausivel, mas precisa revisao",
            best_score=best_score,
        )
    if best_score >= LOW_SIGNAL_THRESHOLD:
        return CoverageAssessment(
            status="fraca",
            label="Sinal fraco",
            reason="retornos existem, mas com baixa confianca",
            best_score=best_score,
        )
    return CoverageAssessment(
        status="nao_anotada",
        label="Nao anotada",
        reason="melhor score abaixo do piso minimo",
        best_score=best_score,
    )


def summarize_scores(results: list[VaultResult]) -> str:
    """Resume os scores para calibracao."""
    if not results:
        return "top scores: nenhum"
    pieces = [f"{r.score:.2f}" for r in results[:5]]
    return "top scores: " + ", ".join(pieces)


def evaluate_questions(
    questions: list[ParsedQuestion],
    engine: VaultSearchEngine,
    top_k: int,
    filter_by_discipline: bool,
) -> list[ItemSearchReport]:
    """Executa a busca do lote uma vez e reaproveita os resultados."""
    reports = []
    for q in questions:
        for item in q.items:
            discipline_filter = q.discipline if filter_by_discipline else None
            query = build_exam_query(context=q.context, item_text=item.text)
            results = engine.search(
                query=query,
                discipline=discipline_filter,
                top_k=top_k,
            )
            reports.append(ItemSearchReport(
                question_number=q.number,
                item_number=item.number,
                discipline=q.discipline,
                item_text=re.sub(r"\s+", " ", item.text).strip(),
                query=query,
                assessment=assess_results(results),
                results=results,
                debug_summary=summarize_scores(results),
            ))
    return reports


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
    filter_by_discipline: bool = True,
    debug: bool = False,
    reports: list[ItemSearchReport] | None = None,
) -> str:
    """Gera markdown de cruzamento vault × prova em formato Obsidian."""
    lines = []
    if reports is None:
        reports = evaluate_questions(
            questions=questions,
            engine=engine,
            top_k=top_k,
            filter_by_discipline=filter_by_discipline,
        )
    report_map = {(r.question_number, r.item_number): r for r in reports}

    exam_info = questions[0] if questions else None
    if exam_info:
        lines.append(
            f"# Cruzamento Vault × TPS {exam_info.year} {exam_info.turno}\n"
        )
    else:
        lines.append("# Cruzamento Vault × Prova\n")

    for q in questions:
        lines.append(f"## Questão {q.number} — {q.discipline} — TPS {q.year} {q.turno}\n")

        for item in q.items:
            report = report_map[(q.number, item.number)]
            results = report.results
            assessment = report.assessment

            lines.append(f"### Item {item.number}")
            lines.append(f"")
            lines.append(f"{item.text}")
            lines.append(f"")
            lines.append(f"**Gabarito: {item.gabarito}**\n")
            lines.append(f"**Cobertura:** {assessment.label}")
            if assessment.best_score is not None:
                lines.append(f"**Melhor score:** {assessment.best_score:.2f}")
            lines.append(f"**Diagnóstico:** {assessment.reason}\n")

            if results:
                lines.append("**Melhores correspondências:**\n")
                for k, r in enumerate(results[:top_k], 1):
                    callout_title = f"Nota {k} — {r.section_title} (sim. {r.score:.2f})"
                    lines.append(f"> [!info]- {callout_title}")
                    lines.append(f"> 📁 `{r.source_file}`")
                    if r.theme_path:
                        lines.append(f"> 🏷 {r.theme_path}")
                    lines.append(f"> 📚 {r.discipline}")
                    lines.append(f">")

                    # Conteúdo dentro do callout (truncado se muito grande)
                    preview = r.content
                    if len(preview) > 800:
                        preview = preview[:800] + " [...]"
                    for line in preview.split("\n"):
                        lines.append(f"> {line}")

                    lines.append(f"")
            else:
                lines.append("*Nenhum resultado retornado pelo índice.*\n")

            if debug:
                lines.append(f"`debug:` {report.debug_summary}")
                lines.append(f"`query:` {report.query}\n")

            lines.append("---\n")

    if reports:
        total = len(reports)
        counts = {
            "anotada": sum(1 for r in reports if r.assessment.status == "anotada"),
            "candidata": sum(1 for r in reports if r.assessment.status == "candidata"),
            "fraca": sum(1 for r in reports if r.assessment.status == "fraca"),
            "nao_anotada": sum(1 for r in reports if r.assessment.status == "nao_anotada"),
        }
        summary_lines = [
            "## Resumo de Cobertura\n",
            f"- Itens avaliados: {total}",
            f"- Anotadas: {counts['anotada']} ({counts['anotada'] / total:.0%})",
            f"- Candidatas: {counts['candidata']} ({counts['candidata'] / total:.0%})",
            f"- Sinal fraco: {counts['fraca']} ({counts['fraca'] / total:.0%})",
            f"- Não anotadas: {counts['nao_anotada']} ({counts['nao_anotada'] / total:.0%})",
            "",
            "## Tabela de Cobertura\n",
            "| Questão | Item | Disciplina | Status | Melhor score | Melhor arquivo |",
            "|---|---:|---|---|---:|---|",
        ]
        for report in reports:
            best = report.results[0] if report.results else None
            summary_lines.append(
                f"| {report.question_number} | {report.item_number} | {report.discipline} | "
                f"{report.assessment.label} | "
                f"{'' if report.assessment.best_score is None else f'{report.assessment.best_score:.2f}'} | "
                f"{'' if best is None else best.source_file} |"
            )
        lines[1:1] = summary_lines + [""]

    # Timestamp de versão
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    lines.append(f"\n---\n*Cruzamento gerado em: {now_str}*")

    return "\n".join(lines)


def build_coverage_rows(reports: list[ItemSearchReport]) -> list[dict[str, str]]:
    """Gera linhas tabulares para exportar cobertura em CSV."""
    rows = []
    for report in reports:
        best = report.results[0] if report.results else None
        rows.append({
            "questao": str(report.question_number),
            "item": str(report.item_number),
            "disciplina": report.discipline,
            "status": report.assessment.status,
            "rotulo": report.assessment.label,
            "melhor_score": "" if report.assessment.best_score is None else f"{report.assessment.best_score:.4f}",
            "melhor_arquivo": "" if best is None else best.source_file,
            "secao": "" if best is None else best.section_title,
            "query": report.query,
            "item_texto": report.item_text,
        })
    return rows


def process_batch(
    input_path: Path,
    output_dir: Path,
    engine: VaultSearchEngine,
    top_k: int = 5,
    filter_by_discipline: bool = True,
    debug: bool = False,
):
    """Processa um arquivo de prova e gera arquivo de cruzamento."""
    md_text = input_path.read_text(encoding="utf-8")
    questions = parse_exam_markdown(md_text)

    if not questions:
        print(f"  Nenhuma questão encontrada em {input_path.name}")
        return

    print(f"  {input_path.name}: {len(questions)} questões, "
          f"{sum(len(q.items) for q in questions)} itens")

    reports = evaluate_questions(
        questions=questions,
        engine=engine,
        top_k=top_k,
        filter_by_discipline=filter_by_discipline,
    )

    result_md = generate_vault_responses(
        questions,
        engine,
        top_k=top_k,
        filter_by_discipline=filter_by_discipline,
        debug=debug,
        reports=reports,
    )
    coverage_rows = build_coverage_rows(reports)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_name = input_path.stem + "_cruzamento.md"
    out_path = output_dir / out_name
    out_path.write_text(result_md, encoding="utf-8")
    print(f"  → {out_path}")
    csv_path = output_dir / f"{input_path.stem}_cobertura.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "questao",
                "item",
                "disciplina",
                "status",
                "rotulo",
                "melhor_score",
                "melhor_arquivo",
                "secao",
                "query",
                "item_texto",
            ],
        )
        writer.writeheader()
        writer.writerows(coverage_rows)
    print(f"  → {csv_path}")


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
        "--debug", action="store_true",
        help="Mostra query normalizada e resumo de scores no modo batch",
    )
    parser.add_argument(
        "--batch", "-b", type=Path,
        help="Processa arquivo de prova (.md gerado pelo parser) em batch",
    )
    parser.add_argument(
        "--all-disciplines", action="store_true",
        help="No modo batch, desliga o filtro por disciplina",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=CRUZAMENTO_DIR,
        help=f"Diretório de saída para modo batch (padrão: {CRUZAMENTO_DIR})",
    )
    parser.add_argument(
        "--index-dir", type=Path, default=INDEX_DIR,
        help=f"Diretório do índice (padrão: {INDEX_DIR})",
    )
    args = parser.parse_args()

    index_report = inspect_index(args.index_dir)
    if index_report["collection_exists"] and index_report["collection_count"] == 0:
        print(
            "Erro: índice existe, mas está vazio. Rode `python vault_indexer.py --reindex` "
            "e depois `python vault_indexer.py --doctor`.",
            file=sys.stderr,
        )
        sys.exit(1)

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
                process_batch(
                    f,
                    args.output,
                    engine,
                    top_k=args.top_k,
                    filter_by_discipline=not args.all_disciplines,
                    debug=args.debug,
                )
        elif args.batch.is_file():
            process_batch(
                args.batch,
                args.output,
                engine,
                top_k=args.top_k,
                filter_by_discipline=not args.all_disciplines,
                debug=args.debug,
            )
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
