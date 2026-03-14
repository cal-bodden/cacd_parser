#!/usr/bin/env python3
"""
CACD TPS PDF → Markdown Converter

Converts CESPE/CEBRASPE/IADES exam PDFs (TPS - Terceiro Secretário)
into structured Markdown files for LLM training datasets.

Usage:
    ~/.venvs/cacd-parser/bin/python3 cacd_parser.py
"""

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

# ─── Configuration ───────────────────────────────────────────────────────────

PROVAS_DIR = Path("/home/cal/CACD/Provas")
OUTPUT_DIR = PROVAS_DIR / "md"

# Mapping: (exam_filename, turno) → gabarito_filename
EXAM_MAP = [
    ("TPS_2017_-_Caderno_manhã.pdf",             "TPS2017_Gab.pdf",  2017, "Manhã"),
    ("TPS 2017 - Caderno tarde.pdf",             "TPS2017_Gab.pdf",  2017, "Tarde"),
    ("TPS_2018_-_Caderno_manhã.pdf",             "TPS2018_Gab.pdf",  2018, "Manhã"),
    ("TPS 2018 - Caderno tarde.pdf",             "TPS2018_Gab.pdf",  2018, "Tarde"),
    ("TPS 2019 - Caderno manhã (Tipo A).pdf",    "TPS2019_Gab.pdf",  2019, "Manhã"),
    ("TPS 2019 - Caderno tarde (Tipo A).pdf",    "TPS2019_Gab.pdf",  2019, "Tarde"),
    ("TPS 2020 - Caderno manhã (Tipo A).pdf",    "TPS2020_Gab.pdf",  2020, "Manhã"),
    ("TPS 2020 - Caderno tarde (Tipo A).pdf",    "TPS2020_Gab.pdf",  2020, "Tarde"),
    ("TPS 2022 - Caderno manhã (Tipo A).pdf",    "TPS2022_Gab.pdf",  2022, "Manhã"),
    ("TPS 2022 - Caderno tarde (Tipo A).pdf",    "TPS2022_Gab.pdf",  2022, "Tarde"),
    ("TPS 2023 - Caderno manhã (Tipo A).pdf",    "TPS2023_Gab.pdf",  2023, "Manhã"),
    ("TPS 2023 - Caderno tarde (Tipo A).pdf",    "TPS2023_Gab.pdf",  2023, "Tarde"),
    ("TPS 2024 - Caderno Manhã.pdf",             "TPS 2024_Gab.pdf", 2024, "Manhã"),
    ("TPS 2024 - Caderno Tarde.pdf",             "TPS 2024_Gab.pdf", 2024, "Tarde"),
]

# Discipline detection patterns (order matters — first match wins)
DISCIPLINE_PATTERNS = [
    (r"L[ÍI]NGUA\s+PORTUGUESA",                        "Língua Portuguesa"),
    (r"HIST[ÓO]RIA\s+(?:DO\s+)?BRASIL",                "História do Brasil"),
    (r"HIST[ÓO]RIA\s+MUNDIAL",                         "História Mundial"),
    (r"GEOGRAFIA",                                       "Geografia"),
    (r"ECONOMIA",                                        "Economia"),
    (r"DIREITO",                                         "Direito"),
    (r"POL[ÍI]TICA\s+INTERNACIONAL",                    "Política Internacional"),
    (r"RELA[ÇC][ÕO]ES\s+INTERNACIONAIS",               "Política Internacional"),
    (r"L[ÍI]NGUA\s+INGLESA|INGL[ÊE]S",                 "Língua Inglesa"),
    (r"L[ÍI]NGUA\s+FRANCESA|FRANC[ÊE]S",               "Língua Francesa"),
    (r"L[ÍI]NGUA\s+ESPANHOLA|ESPANHOL",                 "Língua Espanhola"),
    (r"NO[ÇC][ÕO]ES\s+DE\s+ECONOMIA",                  "Economia"),
    (r"NO[ÇC][ÕO]ES\s+DE\s+DIREITO",                   "Direito"),
]


# ─── Data Classes ────────────────────────────────────────────────────────────

@dataclass
class Question:
    number: int
    discipline: str
    context: str           # introductory text / excerpt
    items: list[str]       # typically 4 items
    year: int = 0
    turno: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass
class ReportEntry:
    exam_file: str
    year: int
    turno: str
    total_questions: int
    questions_without_gabarito: list[int] = field(default_factory=list)
    questions_with_warnings: list[tuple[int, str]] = field(default_factory=list)
    error: str = ""


# ─── Text Extraction ─────────────────────────────────────────────────────────

def extract_text(pdf_path: Path) -> str:
    """Extract all text from a PDF, concatenating pages."""
    doc = pymupdf.open(str(pdf_path))
    pages = []
    for page in doc:
        text = page.get_text()
        pages.append(text)
    doc.close()
    return "\n\n".join(pages)


# ─── Discipline Detection ────────────────────────────────────────────────────

# Canonical discipline names used for matching in section headers.
# Order matters: longer/more specific patterns must come first.
_DISCIPLINE_NAMES = [
    "Língua Portuguesa",
    "Língua Inglesa",
    "Língua Francesa",
    "Língua Espanhola",
    "História do Brasil",
    "História Mundial",
    "Política Internacional",
    "Relações Internacionais",  # maps to Política Internacional
    "Geografia",
    "Noções de Economia",
    "Noções de Direito e Direito Internacional Público",
    "Noções de Direito",
    "Economia",
    "Direito",
]

# Map alternate names to canonical names
_DISCIPLINE_CANONICAL = {
    "Relações Internacionais": "Política Internacional",
    "Noções de Economia": "Economia",
    "Noções de Direito e Direito Internacional Público": "Direito",
    "Noções de Direito": "Direito",
}


def build_discipline_map(text: str) -> list[tuple[int, str]]:
    """
    Build a list of (position, discipline) from *section headers only*.

    Matches three header formats found in TPS exams:
      1. Structured: `TIPO "A" MANHÃ Disciplina Itens de X a Y`
      2. Structured without TIPO: `Disciplina Itens de X a Y`
      3. Standalone discipline name appearing on its own as a section divider
         (must be preceded by a newline or start-of-text, and followed by a
          newline, optional whitespace, or end-of-text)
    """
    discipline_map: list[tuple[int, str]] = []

    # Build a regex alternation of all discipline names (case-insensitive)
    # Sort by length descending so longer names match first
    names_sorted = sorted(_DISCIPLINE_NAMES, key=len, reverse=True)
    # Escape and normalize spaces to allow flexible whitespace
    names_re_parts = []
    for name in names_sorted:
        # Convert literal spaces to \s+ for flexible matching
        escaped = re.escape(name).replace(r'\ ', r'\s+')
        names_re_parts.append(escaped)
    names_alternation = '|'.join(names_re_parts)

    # Pattern 1 & 2: "TIPO ... Disciplina Itens de X a Y" or just
    #                 "Disciplina Itens de X a Y"
    structured_pattern = re.compile(
        r'(?:TIPO\s+["\u201c][A-D]["\u201d]\s+(?:MANHÃ|TARDE)\s+)?'
        r'(' + names_alternation + r')'
        r'\s+Itens\s+de\s+\d+\s+a\s+\d+',
        re.IGNORECASE
    )

    for m in structured_pattern.finditer(text):
        disc_name = _normalize_discipline(m.group(1))
        discipline_map.append((m.start(), disc_name))

    # Pattern 3: Standalone discipline name as section divider
    # Must be at end of a line (after question text) or on its own line,
    # and followed by newline or end-of-text.
    # We use a more restrictive pattern: the discipline name must be
    # either preceded by a period/newline and followed by newline/end,
    # or appear after typical markers like "TIPO ... MANHÃ/TARDE"
    standalone_pattern = re.compile(
        r'(?:^|\n|[.!?]\s*)\s*'
        r'(' + names_alternation + r')'
        r'\s*(?:\n|$)',
        re.IGNORECASE | re.MULTILINE
    )

    for m in standalone_pattern.finditer(text):
        pos = m.start(1)  # position of the discipline name itself
        disc_name = _normalize_discipline(m.group(1))
        # Avoid duplicates — skip if we already have a structured match nearby
        if not any(abs(pos - existing_pos) < 50 for existing_pos, _ in discipline_map):
            discipline_map.append((pos, disc_name))

    discipline_map.sort(key=lambda x: x[0])
    return discipline_map


def _normalize_discipline(raw: str) -> str:
    """Normalize a matched discipline name to its canonical form."""
    # Normalize whitespace
    normalized = re.sub(r'\s+', ' ', raw.strip())
    # Title-case it for consistent matching
    # First try exact canonical mapping
    for alt, canon in _DISCIPLINE_CANONICAL.items():
        if normalized.lower() == alt.lower():
            return canon
    # Otherwise find the best matching canonical name
    for name in _DISCIPLINE_NAMES:
        if name.lower() not in _DISCIPLINE_CANONICAL:
            if normalized.lower() == name.lower():
                return name
    # Fallback: return as title case
    return normalized.title()


# ─── Exam Parsing ────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Clean extracted text: normalize whitespace, remove artifacts."""
    # Remove page headers that repeat per page
    text = re.sub(
        r"PROVA APLICADA\s*\n",
        "", text
    )
    text = re.sub(
        r"CONCURSO PÚBLICO\s*\n\s*TERCEIRO[\-‐]SECRETÁRIO DA CARREIRA DE DIPLOMATA\s*\n",
        "", text
    )
    text = re.sub(
        r'TIPO\s+"[A-D]"\s+[–—-]\s+(MANHÃ|TARDE)\s*\n',
        "", text
    )
    text = re.sub(
        r"PÁGINA\s+\d+/\d+\s*\n",
        "", text
    )
    text = re.sub(
        r"CESPE\s*\|\s*CEBRASPE\s*[–—-]\s*IRBr\s*[–—-]\s*Aplicação:\s*\d{4}\s*\n",
        "", text
    )
    text = re.sub(
        r"CEBRASPE\s*[–—-]\s*IRBr\s*[–—-]\s*Edital:\s*\d{4}\s*\n",
        "", text
    )
    text = re.sub(
        r"PROVA OBJETIVA\s*[–—-]\s*PRIMEIRA FASE\s*[–—-]\s*(MANHÃ|TARDE)\s*\n",
        "", text
    )
    # Remove "Área Livre" sections
    text = re.sub(r"\n\s*Área Livre\s*\n", "\n", text)
    # Remove standalone line numbers (e.g. "1\n", "4\n", "7\n" from text column numbering)
    # These are tricky — they appear as line numbers for the source text
    # We need to be careful not to remove item numbers
    return text


def remove_line_numbers(text: str) -> str:
    """
    Remove standalone line numbers that appear in the source text excerpts.
    These are numbers like 1, 4, 7, 10... that mark lines in the original text.
    They appear on their own line before the actual text content.
    """
    lines = text.split('\n')
    cleaned = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        # Check if this is a standalone number that's likely a line number
        # Line numbers are typically: 1, 2, 3, 4, 5, ... (sequential but can skip)
        # Item numbers (1, 2, 3, 4) also appear standalone but are preceded by
        # text like "julgue (C ou E)" and followed by the item text
        if re.match(r'^\d{1,3}$', line):
            num = int(line)
            # If next line exists and is actual text (not just another number),
            # and this number is a likely line reference number (not 1-4 item)
            # then skip it. We'll handle item numbers separately in the parser.
            # For now, just skip numbers > 4 that are standalone
            if num > 4:
                i += 1
                continue
        cleaned.append(lines[i])
        i += 1
    return '\n'.join(cleaned)


def parse_exam(full_text: str, year: int, turno: str) -> list[Question]:
    """
    Parse exam text into a list of Questions.
    Handles different formats (IADES 2022-2023, CEBRASPE 2024, CESPE 2017-2020).
    """
    text = clean_text(full_text)

    questions = []
    current_discipline = "Não identificada"

    # Split by question markers
    # Match: "QUESTÃO N" or "Questão N" (possibly with leading whitespace/newlines)
    question_pattern = re.compile(
        r'(?:^|\n)\s*(?:QUESTÃO|Questão)\s+(\d+)\s*\n',
        re.MULTILINE
    )

    matches = list(question_pattern.finditer(text))
    if not matches:
        return questions

    # Build discipline map from section headers only (not body text)
    discipline_map = build_discipline_map(text)

    for idx, match in enumerate(matches):
        q_num = int(match.group(1))
        q_start = match.end()
        q_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)

        q_text = text[q_start:q_end].strip()

        # Determine discipline: use the last header that appeared before
        # (or within) this question's text range
        for pos, disc in discipline_map:
            if pos < q_end:
                current_discipline = disc

        # Parse question text into context + items
        context, items, warnings = parse_question_body(q_text, q_num)

        q = Question(
            number=q_num,
            discipline=current_discipline,
            context=context,
            items=items,
            year=year,
            turno=turno,
            warnings=warnings,
        )
        questions.append(q)

    return questions


def parse_question_body(q_text: str, q_num: int) -> tuple[str, list[str], list[str]]:
    """
    Parse a question body into context (introductory text) and items.
    Returns (context, items, warnings).
    """
    warnings = []

    # Clean line numbers from the text excerpts
    q_text = remove_line_numbers(q_text)

    # Look for the "julgue" command that separates context from items
    julgue_pattern = re.compile(
        r'(?:julgue|Julgue)\s*\(?(?:C\s*ou\s*E|como\s+CERTO\s+ou\s+ERRADO)\)?\s*'
        r'(?:os\s+(?:itens|próximos\s+itens|seguintes\s+itens|itens\s+(?:a\s+seguir|que\s+se\s+seguem|subsequentes|abaixo)))',
        re.IGNORECASE | re.DOTALL
    )

    julgue_match = julgue_pattern.search(q_text)

    if julgue_match:
        # Everything before "julgue..." is context; after is where items begin
        # But the sentence containing "julgue" is part of the command, so we
        # need to find the sentence start
        julgue_pos = julgue_match.start()
        # Find the sentence that contains "julgue" — look for the last period/newline before it
        sentence_start = q_text.rfind('.', 0, julgue_pos)
        if sentence_start == -1:
            sentence_start = 0
        else:
            sentence_start += 1

        # Context is everything before the "julgue" sentence
        context_raw = q_text[:sentence_start].strip()
        items_text = q_text[julgue_match.end():].strip()
    else:
        # No "julgue" found — try to find items directly
        # Some questions start directly with items
        context_raw = ""
        items_text = q_text
        # Try to find where context ends and items begin
        # by looking for the first standalone "1\n" preceded by a text block
        first_item_match = re.search(r'(?:^|\n)\s*1\s*\n', items_text)
        if first_item_match and first_item_match.start() > 50:
            context_raw = items_text[:first_item_match.start()].strip()
            items_text = items_text[first_item_match.start():].strip()

    # Parse items from items_text
    # Items are numbered 1, 2, 3, 4 — each on its own line followed by item text
    items = parse_items(items_text)

    # Clean context
    context = clean_context(context_raw)

    if len(items) == 0:
        warnings.append(f"Questão {q_num}: nenhum item encontrado")
    elif len(items) < 4:
        warnings.append(f"Questão {q_num}: apenas {len(items)} itens encontrados (esperado 4)")
    elif len(items) > 4:
        warnings.append(f"Questão {q_num}: {len(items)} itens encontrados (esperado 4)")
        items = items[:4]  # Take only first 4

    return context, items, warnings


def parse_items(text: str) -> list[str]:
    """
    Parse numbered items (1, 2, 3, 4) from text.
    Items start with a number on its own line or at the start of a line.
    """
    # Clean margin line numbers but only if > 4. Line numbers 1..4 will remain.
    text = remove_line_numbers(text)

    item_pattern = re.compile(
        r'(?:^|\n)\s*([1-4])\s*\n',
        re.MULTILINE
    )

    item_matches = list(item_pattern.finditer(text))
    if not item_matches:
        return []

    # Find monotonic increasing runs to isolate the real items from margin line numbers
    runs = []
    current_run = []
    for i, match in enumerate(item_matches):
        num = int(match.group(1))
        if not current_run or num > int(current_run[-1][1].group(1)):
            current_run.append((i, match))
        else:
            runs.append(current_run)
            current_run = [(i, match)]
            
    if current_run:
        runs.append(current_run)

    # Pick the longest run, preferring the LAST one if tied
    best_run = max(runs[::-1], key=len) if runs else []

    items_by_number = {}
    for idx_in_run, (global_idx, match) in enumerate(best_run):
        item_num = int(match.group(1))
        
        start_pos = match.end()
        end_pos = item_matches[global_idx+1].start() if global_idx + 1 < len(item_matches) else len(text)
        item_text = text[start_pos:end_pos]
        
        # Stop item extraction if it hits another text block (which probably belongs to the next question)
        next_context_match = re.search(r'\n(Texto[\sA-Z0-9\-]+|GABARITOS OFICIAIS)\s*\n', item_text)
        if next_context_match:
            item_text = item_text[:next_context_match.start()]
        
        # Additional cleanup
        item_text = re.sub(r'\n+', ' ', item_text)
        item_text = re.sub(r' +', ' ', item_text)
        item_text = re.sub(r'-\s+', '', item_text, flags=re.DOTALL)
        item_text = item_text.strip()
        
        if item_text:
            items_by_number.setdefault(item_num, []).append(item_text)

    items = []
    for num in [1, 2, 3, 4]:
        if num in items_by_number:
            items.append(items_by_number[num][-1])

    return items


def clean_context(text: str) -> str:
    """Clean and normalize context text."""
    if not text:
        return ""

    # Remove "Texto I/II/III/IV/V" labels
    text = re.sub(r'^\s*Texto\s+[IVX]+\s*\n', '', text, flags=re.MULTILINE)

    # Remove source references that sometimes have a "Texto para responder..." prefix
    text = re.sub(
        r'\s*Texto\s+para\s+responder\s+[àa]s?\s+quest[õo]es?\s+\d+.*?\.\s*$',
        '', text, flags=re.DOTALL | re.MULTILINE
    )

    # Normalize whitespace
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
    text = text.strip()

    return text


# ─── Gabarito Parsing ─────────────────────────────────────────────────────────

def parse_gabarito(pdf_path: Path, turno: str, year: int) -> dict[int, list[str]]:
    """
    Parse gabarito PDF and return dict mapping question_number → [answer1, answer2, answer3, answer4].
    Answers are 'C', 'E', or 'anulado'.
    """
    doc = pymupdf.open(str(pdf_path))

    if year >= 2019 and year <= 2023:
        # IADES tabular format (has "Prova Tipo A" sections)
        full_text = ""
        for page in doc:
            full_text += page.get_text() + "\n\n"
        doc.close()
        return parse_gabarito_iades(full_text, turno)
    else:
        # CESPE/CEBRASPE format (2017-2020, 2024+):
        # Per-page parsing needed due to table layout
        result = parse_gabarito_cespe_pages(doc, turno)
        doc.close()
        return result


def parse_gabarito_iades(text: str, turno: str) -> dict[int, list[str]]:
    """
    Parse IADES-style gabarito (2022-2023).
    Format: MANHÃ/TARDE section → Prova Tipo "A" → blocks of QUESTÃO headers →
    item numbers (1,2,3,4 repeated) → answers (C/E/#).
    """
    gabarito = {}

    # Find the section for the requested turno
    turno_upper = turno.upper()
    turno_pattern = re.compile(
        r'\b' + turno_upper + r'\b',
        re.IGNORECASE
    )

    turno_match = turno_pattern.search(text)
    if not turno_match:
        return gabarito

    # Find "Prova Tipo X" after the turno marker
    # Tarde exams use Type B, C, or D
    tipo_pattern = re.compile(r'Prova\s+Tipo\s+["\u201c][A-D]["\u201d]', re.IGNORECASE)
    tipo_match = tipo_pattern.search(text, turno_match.end())
    if not tipo_match:
        return gabarito

    # Determine the end of this Tipo section (next Tipo or next Turno section)
    # E.g., if we found Tipo B, the end is Tipo C or another Turno
    tipo_char = re.search(r'["\u201c]([A-D])["\u201d]', tipo_match.group(0)).group(1).upper()
    next_tipos = [c for c in "ABCD" if c != tipo_char]
    next_tipo_pattern = r'Prova\s+Tipo\s+["\u201c][' + "".join(next_tipos) + r']["\u201d]'
    
    section_end_pattern = re.compile(
        next_tipo_pattern + r'|\b(?:TARDE|MANHÃ)\b',
        re.IGNORECASE
    )
    section_end_match = section_end_pattern.search(text, tipo_match.end())
    section_end = section_end_match.start() if section_end_match else len(text)

    section_text = text[tipo_match.end():section_end]

    # Parse blocks: each block has QUESTÃO headers, then item numbers, then answers
    q_pattern = re.compile(r'QUEST[ÃA]O\s+(\d+)', re.IGNORECASE)
    q_matches = list(q_pattern.finditer(section_text))

    if not q_matches:
        return gabarito

    # Group questions into blocks (typically 10 per block)
    blocks = []
    i = 0
    while i < len(q_matches):
        block_questions = []
        while i < len(q_matches):
            block_questions.append(int(q_matches[i].group(1)))
            if i + 1 < len(q_matches):
                gap = q_matches[i + 1].start() - q_matches[i].end()
                if gap < 50:
                    i += 1
                    continue
            break
        block_end_pos = q_matches[i].end()
        next_block_start = q_matches[i + 1].start() if i + 1 < len(q_matches) else len(section_text)

        block_text = section_text[block_end_pos:next_block_start]
        blocks.append((block_questions, block_text))
        i += 1

    for block_questions, block_text in blocks:
        n_questions = len(block_questions)
        lines = [l.strip() for l in block_text.split('\n') if l.strip()]

        answers_only = []
        for line in lines:
            if line in ('C', 'E', '#', 'X'):
                answers_only.append(line)

        expected = n_questions * 4
        if len(answers_only) >= expected:
            for qi, q_num in enumerate(block_questions):
                start_idx = qi * 4
                q_answers = []
                for ai in range(4):
                    ans = answers_only[start_idx + ai]
                    if ans in ('#', 'X'):
                        q_answers.append('anulado')
                    else:
                        q_answers.append(ans)
                gabarito[q_num] = q_answers

    return gabarito


def parse_gabarito_cespe_pages(doc, turno: str) -> dict[int, list[str]]:
    """
    Parse CESPE/CEBRASPE-style gabarito (2017-2020, 2024+).

    Strategy: Extract answers and question labels from each PDF page.
    Each gabarito page has a two-column table layout:
      - One side has "Questão N" labels
      - The other side has C/E/X answers
    Text extraction gives us all C/E/X answers together, and all question
    labels together, but in inconsistent order relative to other markers.

    We collect (answers, question_labels) per page, then build two
    cadernos (manhã and tarde) by accumulating across pages.
    """
    gabarito = {}

    # Collect answers and question numbers per page (skip justification pages)
    cadernos = []  # list of (question_nums, answers)
    current_questions = []
    current_answers = []

    for page_idx in range(len(doc)):
        page_text = doc[page_idx].get_text()
        lines = page_text.split('\n')

        # Skip justification pages (they contain "Justificativas de alteração")
        if 'Justificativas' in page_text or 'justificativas' in page_text:
            # Save any accumulated data before skipping
            if current_questions and current_answers:
                cadernos.append((list(current_questions), list(current_answers)))
                current_questions = []
                current_answers = []
            continue

        page_answers = []
        page_questions = []

        for line in lines:
            line = line.strip()
            if line in ('C', 'E', 'X', '#'):
                page_answers.append(line)
            m = re.match(r'Quest[ãa]o\s*(\d+)', line, re.IGNORECASE)
            if m:
                page_questions.append(int(m.group(1)))

        # Accumulate into current caderno
        if page_questions or page_answers:
            current_questions.extend(page_questions)
            current_answers.extend(page_answers)

        # Detect caderno boundary: if we see a new caderno identifier
        # (like "002_01" or a new "Aplicação" line), or if the question
        # numbers drop back (indicating a new section)
        # For simplicity, we check if there are two "GABARITOS OFICIAIS"
        # sections on this page, or if question numbers suggest a new caderno
        gab_count = len(re.findall(r'GABARITOS OFICIAIS', page_text))

        # If this page has both answers and questions and the next page
        # might be a different caderno, check for caderno markers
        if '_001_' in page_text and '_002_' in page_text:
            # Split caderno here — save current and start new
            # This happens when both cadernos are on the same page
            pass  # handled below

    # Save last accumulated caderno
    if current_questions and current_answers:
        cadernos.append((current_questions, current_answers))

    # If we only got one big caderno, try to split it by question number ranges
    if len(cadernos) == 1:
        all_questions, all_answers = cadernos[0]

        # Find the split point: where question numbers jump from manhã to tarde range
        # Typically manhã: 1-34, tarde: 35+
        manha_qs = []
        tarde_qs = []
        for q in all_questions:
            if q <= 34:
                manha_qs.append(q)
            else:
                tarde_qs.append(q)

        if manha_qs and tarde_qs:
            n_manha = len(manha_qs)
            n_tarde = len(tarde_qs)
            manha_answers = all_answers[:n_manha * 4]
            tarde_answers = all_answers[n_manha * 4:n_manha * 4 + n_tarde * 4]
            cadernos = [(manha_qs, manha_answers), (tarde_qs, tarde_answers)]

    # Now map answers to questions for the requested turno
    for question_nums, answers in cadernos:
        if not question_nums:
            continue

        # Determine if this caderno is manhã or tarde
        is_manha = min(question_nums) <= 34 and max(question_nums) <= 40
        is_tarde = min(question_nums) >= 34

        if turno.upper() == "MANHÃ" and not is_manha:
            continue
        if turno.upper() == "TARDE" and not is_tarde:
            continue

        # Sort questions to ensure correct order
        question_nums_sorted = sorted(question_nums)
        n_questions = len(question_nums_sorted)
        expected_answers = n_questions * 4

        if len(answers) >= expected_answers:
            for qi, q_num in enumerate(question_nums_sorted):
                start_idx = qi * 4
                q_answers = []
                for ai in range(4):
                    ans = answers[start_idx + ai]
                    if ans in ('#', 'X'):
                        q_answers.append('anulado')
                    else:
                        q_answers.append(ans)
                gabarito[q_num] = q_answers

    return gabarito


# ─── Markdown Generation ─────────────────────────────────────────────────────

def generate_markdown(questions: list[Question], gabarito: dict[int, list[str]],
                      year: int, turno: str) -> str:
    """Generate structured Markdown from parsed questions and gabarito."""
    lines = [f"# TPS {year} — {turno}\n"]

    for q in questions:
        lines.append("---")
        lines.append(f"## Questão {q.number} — TPS {year} {turno} — {q.discipline}")
        lines.append("")

        if q.context:
            lines.append(f"**Contexto:** {q.context}")
            lines.append("")

        lines.append("**Itens:**")
        for i, item in enumerate(q.items, 1):
            lines.append(f"{i}. {item}")
        lines.append("")

        # Gabarito
        if q.number in gabarito:
            gab = gabarito[q.number]
            gab_str = " · ".join(gab)
            lines.append(f"**Gabarito:** {gab_str}")
        else:
            lines.append("**Gabarito:** não localizado")

        lines.append("")

    lines.append("---")
    return "\n".join(lines)


# ─── Reporting ────────────────────────────────────────────────────────────────

def generate_report(reports: list[ReportEntry]) -> str:
    """Generate RELATORIO.md content."""
    lines = ["# Relatório de Extração — TPS CACD\n"]

    total_exams = len([r for r in reports if not r.error])
    total_questions = sum(r.total_questions for r in reports)
    total_errors = len([r for r in reports if r.error])

    lines.append(f"**Provas processadas:** {total_exams}")
    lines.append(f"**Provas com erro:** {total_errors}")
    lines.append(f"**Total de questões extraídas:** {total_questions}")
    lines.append("")

    # Questions per discipline
    discipline_counts: dict[str, int] = {}
    for r in reports:
        # We need the actual questions for this — will pass separately
        pass

    lines.append("## Provas Processadas\n")
    lines.append("| Prova | Ano | Turno | Questões | Status |")
    lines.append("|-------|-----|-------|----------|--------|")
    for r in reports:
        status = "✅ OK" if not r.error else f"❌ {r.error}"
        if r.questions_without_gabarito:
            status += f" | ⚠️ {len(r.questions_without_gabarito)} sem gabarito"
        lines.append(f"| {r.exam_file} | {r.year} | {r.turno} | {r.total_questions} | {status} |")

    lines.append("")

    # Warnings
    all_warnings = []
    for r in reports:
        for q_num, warning in r.questions_with_warnings:
            all_warnings.append(f"- **{r.exam_file}** Q{q_num}: {warning}")

    if all_warnings:
        lines.append("## Alertas e Problemas\n")
        lines.extend(all_warnings)
        lines.append("")

    # Questions without gabarito
    all_missing_gab = []
    for r in reports:
        for q_num in r.questions_without_gabarito:
            all_missing_gab.append(f"- **{r.exam_file}** Questão {q_num}")

    if all_missing_gab:
        lines.append("## Questões sem Gabarito\n")
        lines.extend(all_missing_gab)
        lines.append("")

    return "\n".join(lines)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    reports = []
    all_discipline_counts: dict[str, int] = {}

    for exam_file, gab_file, year, turno in EXAM_MAP:
        exam_path = PROVAS_DIR / exam_file
        gab_path = PROVAS_DIR / gab_file

        print(f"\n{'='*60}")
        print(f"Processando: {exam_file}")
        print(f"  Gabarito: {gab_file}")
        print(f"  Ano: {year}, Turno: {turno}")

        report = ReportEntry(
            exam_file=exam_file,
            year=year,
            turno=turno,
            total_questions=0,
        )

        if not exam_path.exists():
            report.error = f"Arquivo não encontrado: {exam_file}"
            reports.append(report)
            print(f"  ❌ {report.error}")
            continue

        try:
            # Extract text
            full_text = extract_text(exam_path)
            print(f"  Texto extraído: {len(full_text)} caracteres")

            # Parse exam
            questions = parse_exam(full_text, year, turno)
            report.total_questions = len(questions)
            print(f"  Questões encontradas: {len(questions)}")

            # Count disciplines
            for q in questions:
                all_discipline_counts[q.discipline] = all_discipline_counts.get(q.discipline, 0) + 1

            # Collect warnings
            for q in questions:
                for w in q.warnings:
                    report.questions_with_warnings.append((q.number, w))

            # Parse gabarito
            gabarito = {}
            if gab_path.exists():
                gabarito = parse_gabarito(gab_path, turno, year)
                print(f"  Gabarito: {len(gabarito)} questões com resposta")
            else:
                report.error = f"Gabarito não encontrado: {gab_file}"
                print(f"  ⚠️ Gabarito não encontrado")

            # Check for missing gabaritos
            for q in questions:
                if q.number not in gabarito:
                    report.questions_without_gabarito.append(q.number)

            # Generate markdown
            md_content = generate_markdown(questions, gabarito, year, turno)

            # Save
            turno_clean = turno.lower().replace("ã", "a")
            out_filename = f"TPS_{year}_{turno_clean}.md"
            out_path = OUTPUT_DIR / out_filename
            out_path.write_text(md_content, encoding="utf-8")
            print(f"  ✅ Salvo: {out_path}")

        except Exception as e:
            report.error = str(e)
            print(f"  ❌ Erro: {e}")
            import traceback
            traceback.print_exc()

        reports.append(report)

    # Generate report
    report_content = generate_report(reports)

    # Add discipline counts to report
    disc_lines = ["\n## Questões por Disciplina\n"]
    disc_lines.append("| Disciplina | Quantidade |")
    disc_lines.append("|------------|------------|")
    for disc, count in sorted(all_discipline_counts.items(), key=lambda x: -x[1]):
        disc_lines.append(f"| {disc} | {count} |")
    disc_lines.append("")

    report_content = report_content.replace(
        "## Provas Processadas",
        "\n".join(disc_lines) + "\n## Provas Processadas"
    )

    report_path = OUTPUT_DIR / "RELATORIO.md"
    report_path.write_text(report_content, encoding="utf-8")
    print(f"\n{'='*60}")
    print(f"📊 Relatório salvo: {report_path}")
    print(f"📁 Arquivos gerados em: {OUTPUT_DIR}")
    print(f"📝 Total de provas: {len([r for r in reports if not r.error])}")
    print(f"📝 Total de questões: {sum(r.total_questions for r in reports)}")


if __name__ == "__main__":
    main()
