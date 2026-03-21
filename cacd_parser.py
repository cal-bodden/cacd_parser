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
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

# ─── Configuration ───────────────────────────────────────────────────────────

PROVAS_DIR = Path("/home/cal/CACD/Provas")
OUTPUT_DIR = PROVAS_DIR / "md"

def discover_exams(provas_dir: Path) -> list[tuple[str, str | None, int, str]]:
    """Discover PDF exams and gabaritos automatically using regex."""
    provas = []
    gabaritos = []

    prova_pattern = re.compile(r"TPS.*?(\d{4}).*?caderno.*?(manh[ãa]|tarde)", re.IGNORECASE)
    gab_pattern = re.compile(r"TPS.*?(\d{4}).*?gab", re.IGNORECASE)

    for f in provas_dir.glob("*.pdf"):
        name = f.name
        
        # Check if it's a prova
        p_match = prova_pattern.search(name)
        if p_match:
            year = int(p_match.group(1))
            turno = p_match.group(2).capitalize()
            if turno.lower() == "manha":
                turno = "Manhã"
            provas.append((year, turno, name))
            continue
            
        # Check if it's a gabarito
        g_match = gab_pattern.search(name)
        if g_match:
            year = int(g_match.group(1))
            gabaritos.append((year, name))

    # Group gabaritos by year
    gab_by_year = {}
    for y, g_name in gabaritos:
        gab_by_year.setdefault(y, []).append(g_name)

    # Sort gabaritos to prefer gab2/definitivo
    for y in gab_by_year:
        gab_by_year[y].sort(key=lambda x: "2" in x or "definitivo" in x.lower(), reverse=True)

    results = []
    for y, t, p_name in sorted(provas):
        g_name = gab_by_year.get(y, [None])[0]
        results.append((p_name, g_name, y, t))

    return results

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

    last_item_end = 0

    for idx, match in enumerate(matches):
        q_num = int(match.group(1))

        # The block starts right after the last item of the previous question
        block_start = last_item_end
        # The block ends exactly where the NEXT question begins (or EOF).
        block_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)

        block_text = text[block_start:block_end]

        # Determine discipline using the question marker position
        for pos, disc in discipline_map:
            if pos < match.start():
                current_discipline = disc

        # Parse question text into context + items
        context, items, warnings, local_end = parse_question_body(block_text, q_num)

        # Update absolute position where the next question's text should begin
        last_item_end = block_start + local_end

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


def parse_question_body(block_text: str, q_num: int) -> tuple[str, list[str], list[str], int]:
    """
    Parse a question body into context (introductory text) and items.
    Returns (context, items, warnings, consumed_length).
    """
    warnings = []

    # Clean line numbers from the text excerpts
    block_text = remove_line_numbers(block_text)

    # Find where the QUESTÃO N marker begins within this block
    q_marker = re.search(r'(?:^|\n)\s*(?:QUESTÃO|Questão)\s+' + str(q_num) + r'\s*\n', block_text, re.MULTILINE)
    
    if not q_marker:
        # Fallback if somehow not found, consume entire block and fail gracefully
        return "", [], [f"Questão {q_num}: marcador não encontrado no bloco"], len(block_text)

    q_start = q_marker.start()
    q_end = q_marker.end()

    # The context reading text is everything before the QUESTÃO N marker
    pre_q_text = block_text[:q_start].strip()
    post_q_text = block_text[q_end:]

    # Look for the "julgue" command that separates context from items inside the post_q_text
    julgue_pattern = re.compile(
        r'(?:julgue|Julgue)\s*\(?(?:C\s*ou\s*E|como\s+CERTO\s+ou\s+ERRADO)\)?\s*'
        r'(?:os\s+(?:itens|próximos\s+itens|seguintes\s+itens|itens\s+(?:a\s+seguir|que\s+se\s+seguem|subsequentes|abaixo)))',
        re.IGNORECASE | re.DOTALL
    )

    julgue_match = julgue_pattern.search(post_q_text)

    if julgue_match:
        sentence_start = post_q_text.rfind('.', 0, julgue_match.start())
        sentence_start = 0 if sentence_start == -1 else sentence_start + 1

        extra_context = post_q_text[:sentence_start].strip()
        context_raw = (pre_q_text + "\n\n" + extra_context).strip()
        
        items_text = post_q_text[julgue_match.end():]
        items_start_offset = julgue_match.end()
    else:
        # No "julgue" found — try to find items directly
        first_item_match = re.search(r'(?:^|\n)\s*1\s*\n', post_q_text)
        # Or inline item 1 (e.g. "1 [Text]")
        if not first_item_match:
            first_item_match = re.search(r'(?:^|\n)\s*1\s+(?=[A-ZÀ-ÖØ-Ý])', post_q_text)
            
        if first_item_match and first_item_match.start() > 10:
            extra_context = post_q_text[:first_item_match.start()].strip()
            context_raw = (pre_q_text + "\n\n" + extra_context).strip()
            items_text = post_q_text[first_item_match.start():]
            items_start_offset = first_item_match.start()
        else:
            context_raw = (pre_q_text + "\n\n" + post_q_text).strip()
            items_text = post_q_text
            items_start_offset = 0

    # Parse items from items_text
    items, items_consumed = parse_items(items_text)

    # Clean context
    context = clean_context(context_raw)

    if len(items) == 0:
        warnings.append(f"Questão {q_num}: nenhum item encontrado")
    elif len(items) < 4:
        warnings.append(f"Questão {q_num}: apenas {len(items)} itens encontrados (esperado 4)")
    elif len(items) > 4:
        warnings.append(f"Questão {q_num}: {len(items)} itens encontrados (esperado 4)")
        items = items[:4]  # Take only first 4

    # The total length consumed within block_text is:
    # the end of the marker + the start of the items + the length of the items
    total_consumed = q_end + items_start_offset + items_consumed

    return context, items, warnings, total_consumed


def parse_items(text: str) -> tuple[list[str], int]:
    """
    Parse numbered items (1, 2, 3, 4) from text.
    Supports two formats:
      - Standalone number on its own line: "1\nItem text..."
      - Inline number at start of line: "1 Item text..." (2024+ format)
      
    Returns a tuple of (parsed_items, consumed_length_in_text)
    """
    # Clean margin line numbers but only if > 4. Line numbers 1..4 will remain.
    text = remove_line_numbers(text)

    # Try standalone format first (number on its own line)
    standalone_pattern = re.compile(
        r'(?:^|\n)\s*([1-4])\s*\n',
        re.MULTILINE
    )
    item_matches = list(standalone_pattern.finditer(text))

    # If no standalone matches, try inline format (number at start of line followed by text)
    inline_mode = False
    if not item_matches:
        inline_pattern = re.compile(
            r'(?:^|\n)\s*([1-4])\s+(?=[A-ZÀ-ÖØ-Ý])',
            re.MULTILINE
        )
        item_matches = list(inline_pattern.finditer(text))
        inline_mode = True

    if not item_matches:
        return [], len(text)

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
    last_item_end_pos = 0
    
    for idx_in_run, (global_idx, match) in enumerate(best_run):
        item_num = int(match.group(1))

        # For inline mode, item text starts right after the match (number + space)
        # For standalone mode, item text starts after the newline following the number
        start_pos = match.end()
        end_pos = item_matches[global_idx+1].start() if global_idx + 1 < len(item_matches) else len(text)
        item_text = text[start_pos:end_pos]

        # Stop item extraction if it hits another text block (reading text for next section)
        next_context_match = re.search(
            r'\n(?:Texto[\sA-Z0-9\-]+|GABARITOS OFICIAIS|!FimDoTexto!)\b', 
            item_text, re.IGNORECASE
        )
        # If there's an author attribution like "Internet: <...>" it usually marks the end
        if not next_context_match:
            source_attribution = re.search(r'\n.*?(?:Internet:|Disponível\s+em:|\(adaptado\)|\(adapted\))\s*.*?(?:\n|$)', item_text, re.IGNORECASE | re.DOTALL)
            if source_attribution:
                next_context_match = source_attribution

        if next_context_match:
            item_text = item_text[:next_context_match.start()]
            end_pos = start_pos + next_context_match.end()

        # Update last consumed position based on where this item's text physically ended
        # We need the physical position in the original text, which is maxed out
        last_item_end_pos = max(last_item_end_pos, end_pos)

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

    # If parsing somehow failed to advance, consume the whole block as fallback
    if last_item_end_pos == 0:
        last_item_end_pos = len(text)

    return items, last_item_end_pos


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

def _render_question_block(q: Question, gabarito: dict[int, list[str]]) -> list[str]:
    """Render a single question as a list of Markdown lines."""
    lines = []
    lines.append("---")
    lines.append(f"## Questão {q.number} — TPS {q.year} {q.turno} — {q.discipline}")
    lines.append("")

    if q.context:
        lines.append(f"**Contexto:** {q.context}")
        lines.append("")

    for i, item in enumerate(q.items, 1):
        lines.append(f"### Item {i}")
        lines.append(item)

        # Gabarito for this specific item
        if q.number in gabarito and i <= len(gabarito[q.number]):
            ans = gabarito[q.number][i - 1]
            if ans == 'C':
                lines.append("#### Gabarito Oficial: Certo (C)")
            elif ans == 'E':
                lines.append("#### Gabarito Oficial: Errado (E)")
            else:
                lines.append(f"#### Gabarito Oficial: {ans}")
        else:
            lines.append("#### Gabarito Oficial: não localizado")

        lines.append("")

    return lines


def generate_markdown(questions: list[Question], gabarito: dict[int, list[str]],
                      year: int, turno: str) -> str:
    """Generate structured Markdown from parsed questions and gabarito."""
    lines = [f"# TPS {year} — {turno}\n"]

    for q in questions:
        lines.extend(_render_question_block(q, gabarito))

    lines.append("---")
    return "\n".join(lines)


def generate_by_discipline(
    all_questions: list[Question],
    all_gabaritos: dict[tuple[int, str], dict[int, list[str]]],
    output_dir: Path,
) -> None:
    """
    Generate one Markdown file per discipline, with questions grouped by year.

    Parameters
    ----------
    all_questions : list[Question]
        All questions collected across every exam processed.
    all_gabaritos : dict[(year, turno), dict[q_num, answers]]
        Gabarito data indexed by (year, turno) — the same keys used during
        individual exam processing.
    output_dir : Path
        Root output directory.  Cadernos are saved to
        ``output_dir / "cadernos" / "<Disciplina>.md"``.
    """
    cadernos_dir = output_dir / "cadernos"
    cadernos_dir.mkdir(parents=True, exist_ok=True)

    # Group questions: discipline → year → list[Question]
    from collections import defaultdict
    by_discipline = defaultdict(lambda: defaultdict(list))  # discipline → year → list[Question]
    for q in all_questions:
        by_discipline[q.discipline][q.year].append(q)

    for discipline, by_year in sorted(by_discipline.items()):
        lines: list[str] = [f"# Caderno — {discipline}\n"]

        for year in sorted(by_year):
            year_questions = sorted(by_year[year], key=lambda q: q.number)

            # Collect unique turnos for this year (there may be Manhã and Tarde)
            turnos_in_year = sorted({q.turno for q in year_questions})
            turno_label = " / ".join(turnos_in_year)

            lines.append(f"## TPS {year} — {turno_label}\n")

            for q in year_questions:
                gab_key = (q.year, q.turno)
                gabarito = all_gabaritos.get(gab_key, {})
                lines.extend(_render_question_block(q, gabarito))

        lines.append("---")

        # Sanitize filename: replace characters invalid in filenames
        safe_name = re.sub(r'[\\/:*?"<>|]', '_', discipline)
        out_path = cadernos_dir / f"{safe_name}.md"
        out_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"  📚 Caderno salvo: {out_path}")


# ─── Reporting ────────────────────────────────────────────────────────────────

def generate_report(reports: list[ReportEntry]) -> str:
    """Generate RELATORIO.md content."""
    lines = ["# Relatório de Extração — TPS CACD\n"]

    now_str = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    lines.append(f"**Gerado em:** {now_str}\n")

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

    # Accumulators for the discipline-based caderno generation
    all_questions: list[Question] = []
    all_gabaritos: dict[tuple[int, str], dict[int, list[str]]] = {}

    exam_list = discover_exams(PROVAS_DIR)
    print(f"Encontradas {len(exam_list)} provas para processar no diretório {PROVAS_DIR}.")

    for exam_file, gab_file, year, turno in exam_list:
        exam_path = PROVAS_DIR / exam_file
        gab_path = PROVAS_DIR / gab_file if gab_file else None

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
            if gab_path and gab_path.exists():
                gabarito = parse_gabarito(gab_path, turno, year)
                print(f"  Gabarito: {len(gabarito)} questões com resposta")
            else:
                report.error = f"Gabarito não encontrado: {gab_file}" if gab_file else "Nenhum gabarito correspondente encontrado"
                print(f"  ⚠️ {report.error}")

            # Check for missing gabaritos
            for q in questions:
                if q.number not in gabarito:
                    report.questions_without_gabarito.append(q.number)

            # Generate per-exam markdown (existing behaviour)
            md_content = generate_markdown(questions, gabarito, year, turno)

            # Save per-exam file
            turno_clean = turno.lower().replace("ã", "a")
            out_filename = f"TPS_{year}_{turno_clean}.md"
            out_path = OUTPUT_DIR / out_filename
            out_path.write_text(md_content, encoding="utf-8")
            print(f"  ✅ Salvo: {out_path}")

            # Accumulate for discipline-based cadernos
            all_questions.extend(questions)
            all_gabaritos[(year, turno)] = gabarito

        except Exception as e:
            report.error = str(e)
            print(f"  ❌ Erro: {e}")
            import traceback
            traceback.print_exc()

        reports.append(report)

    # ── Generate cadernos por matéria ─────────────────────────────────────────
    if all_questions:
        print(f"\n{'='*60}")
        print("Gerando cadernos por matéria...")
        generate_by_discipline(all_questions, all_gabaritos, OUTPUT_DIR)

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
    print(f"📁 Cadernos por matéria em: {OUTPUT_DIR / 'cadernos'}")
    print(f"📝 Total de provas: {len([r for r in reports if not r.error])}")
    print(f"📝 Total de questões: {sum(r.total_questions for r in reports)}")


if __name__ == "__main__":
    main()
