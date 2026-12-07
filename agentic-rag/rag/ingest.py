"""
rag/ingest.py  -  Owner: M4

PDF / TXT file -> clean text -> list[Chunk].
Cleaning and chunking rules come from notebooks/m4_chunking_exploration.ipynb.
"""

import re
import unicodedata
import logging
from pathlib import Path
from typing import List, Optional, Tuple

from pypdf import PdfReader

from core.contracts import Chunk

logging.getLogger("pypdf").setLevel(logging.ERROR)

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
SUPPORTED_SUFFIXES = (".pdf", ".txt")

# Pages that pypdf could not read and PyMuPDF read instead: (file, page, error)
pages_read_with_fallback = []


# ---------------------------------------------------------------------------
# 1. Raw extraction
# ---------------------------------------------------------------------------
def read_page_with_pymupdf(document_path, page_index):
    import pymupdf   # PyMuPDF, used only when pypdf can't read a page

    with pymupdf.open(document_path) as pdf_file:
        return pdf_file[page_index].get_text() or ""


def extract_raw_pages(document_path):
    """Return a list of (page_number, raw_text). TXT files have page_number None."""
    document_path = Path(document_path)
    if document_path.suffix.lower() == ".txt":
        file_text = document_path.read_text(encoding="utf-8", errors="replace")
        return [(None, file_text)]

    reader = PdfReader(document_path)
    raw_pages = []
    for page_index, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text() or ""
        except Exception as error:
            page_text = read_page_with_pymupdf(document_path, page_index)
            pages_read_with_fallback.append((document_path.name, page_index + 1, type(error).__name__))
        raw_pages.append((page_index + 1, page_text))
    return raw_pages


# ---------------------------------------------------------------------------
# 2. Cleaning
# ---------------------------------------------------------------------------
def normalize_characters(text):
    """Ligatures, odd spaces, soft hyphens, tab-separated words (Catan), dot leaders."""
    text = re.sub(r"\s*\n\t\n\s*", " ", text)
    text = text.replace("\t\n", " ")
    text = text.replace("™", "").replace("®", "")
    text = text.replace("\u200aY", "")
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("/uni00A0", " ")
    text = text.replace("\u00ad", "")
    text = text.replace("\t", " ")
    text = text.replace("\u2022", "•")
    text = re.sub(r"([A-Za-z]{3,})\1{2,}", r"\1", text)
    text = re.sub(r"\.{4,}", " - ", text)
    return text


# Broken font: "tt" becomes a digit and "ti" becomes a dot ("Ki5en", "Instruc.ons")
BROKEN_TT_PATTERN = re.compile(r"(?<=[A-Za-z])[4-7](?=[a-z])")
BROKEN_TI_PATTERN = re.compile(r"(?<=[a-z])\.(?=on)")


def fix_broken_glyphs(text):
    text = BROKEN_TT_PATTERN.sub("tt", text)
    text = BROKEN_TI_PATTERN.sub("ti", text)
    return text


DOCUMENT_SPECIFIC_FIXES = {
    "monopoly-deal.pdf": [(r"\bA(\d+)M?\b", r"M\1")],
    "exploding-kittens.pdf": [(r"\b1less\b", "1 less")],
}


def apply_document_fixes(document_name, text):
    for pattern, replacement in DOCUMENT_SPECIFIC_FIXES.get(document_name, []):
        text = re.sub(pattern, replacement, text)
    return text


PRINT_ARTIFACT_PATTERNS = [
    r"\.indd\b",
    r"\b\d+(\.\d+)?\s*[x×]\s*\d+(\.\d+)?\s*(mm|cm|\"|”|in)",
    r"\b4C2S\b|\bfold(ed)?\b.*\b(to|x)\b|accordion fold",
    r"Part No\.?",
    r"\bTels?\.?\s*[:(+\d]|\bFax\b|\(one\) both sides",
    r"service\.mattel\.com|consumercare|www\.|https?://",
    r"©|\(c\)\s*\d{4}|All rights reserved|trademarks? of",
    r"Manufactured by|Imported by|Distributed by|Diimport|Mattel (East Asia|Europa|Canada|Australia)",
    r"PROOF OF PURCHASE|Please retain|Keep these instructions|Colou?rs? and contents may vary",
    r"\d+(\.\d+)?\s*[”\x22]\s*[WH]\b",
    r"\S+@\S+\.\w+",
    r"Sdn\.? Bhd|Kuala Lumpur|Malaysia|Harbour City|El Segundo|Skokie|Mattel,? Inc|Hasbro,? Inc|Ltd\.",
    r"(\.\s?){5,}",
    r"\bpage \d+\s*$",
]

SPEC_SHEET_LABELS = re.compile(
    r"^(INSTRUCTION|SHEET SPECS|Toy|Toy No|Part No|Trim Size|Folded Size|Type of Fold|# ?colors|"
    r"Colors|Paper Stock|Paper Weight|FR Date|Folding|Diagram|Black|White Offset|\d+ lb)\b",
    re.IGNORECASE)
PRINT_ARTIFACT_REGEX = re.compile("|".join(PRINT_ARTIFACT_PATTERNS), re.IGNORECASE)
SCORING_LINE_PATTERN = re.compile(
    r"^[A-Za-z0-9 ()\-]+\s*\.{5,}\s*(Face Value|\d+\s*Points?)\s*$", re.IGNORECASE)


def is_print_artifact(line):
    stripped_line = line.strip()
    if not stripped_line:
        return False
    if SCORING_LINE_PATTERN.match(stripped_line):
        return False
    if PRINT_ARTIFACT_REGEX.search(stripped_line):
        return True
    if len(stripped_line.split()) <= 4 and SPEC_SHEET_LABELS.match(stripped_line):
        return True
    if re.fullmatch(r"[\d\s.,/:-]+", stripped_line):
        return True
    looks_like_code = re.fullmatch(r"[A-Z0-9]{4,}(-[A-Z0-9]+)*", stripped_line)
    if looks_like_code and any(character.isdigit() for character in stripped_line):
        return True
    return False


def remove_print_artifacts(lines):
    kept_lines = []
    for line in lines:
        if not is_print_artifact(line):
            kept_lines.append(line)
    return kept_lines


def count_lines(raw_pages):
    """How often each line appears in the document (identical pages counted once)."""
    line_counts = {}
    seen_page_texts = set()
    for page_number, page_text in raw_pages:
        normalized_text = normalize_characters(page_text)
        if normalized_text in seen_page_texts:
            continue
        seen_page_texts.add(normalized_text)
        for line in normalized_text.split("\n"):
            key = line.strip().lower()
            line_counts[key] = line_counts.get(key, 0) + 1
    return line_counts


def remove_repeated_lines(lines, line_counts, max_repeats=3):
    """Drop short lines repeated many times (card faces, running headers)."""
    kept_lines = []
    for line in lines:
        key = line.strip().lower()
        is_short = len(key) < 60
        is_single_word = len(key.split()) <= 1 and key.isalpha() and key.islower()
        if is_short and not is_single_word and line_counts.get(key, 0) > max_repeats:
            continue
        kept_lines.append(line)
    return kept_lines


SENTENCE_END = (".", "!", "?", ":", ";")


def looks_like_heading(line):
    words = line.split()
    return 0 < len(words) <= 6 and line.upper() == line and any(ch.isalpha() for ch in line)


def looks_like_list_item(line):
    return bool(re.match(r"^(•|-|–|\d+[.)]|[a-z][.)])\s", line))


def merge_lines_into_paragraphs(lines):
    """Join lines that were split by the PDF layout back into paragraphs."""
    paragraphs = []
    current_paragraph = ""

    for raw_line in lines:
        line = " ".join(raw_line.split())
        if not line:
            if current_paragraph:
                paragraphs.append(current_paragraph)
                current_paragraph = ""
            continue

        starts_new_block = looks_like_heading(line) or looks_like_list_item(line)
        if starts_new_block and current_paragraph:
            paragraphs.append(current_paragraph)
            current_paragraph = ""

        if current_paragraph.endswith("-") and line[:1].islower():
            current_paragraph = current_paragraph[:-1] + line
        elif current_paragraph:
            current_paragraph = current_paragraph + " " + line
        else:
            current_paragraph = line

        ends_block = line.endswith(SENTENCE_END) or looks_like_heading(line)
        if ends_block:
            paragraphs.append(current_paragraph)
            current_paragraph = ""

    if current_paragraph:
        paragraphs.append(current_paragraph)
    return paragraphs


MIN_PARAGRAPH_LETTERS = 3


def has_enough_letters(paragraph):
    letter_count = sum(1 for character in paragraph if character.isalpha())
    return letter_count >= MIN_PARAGRAPH_LETTERS


def clean_page_text(page_text, line_counts, document_name):
    text = normalize_characters(page_text)
    text = apply_document_fixes(document_name, text)
    text = fix_broken_glyphs(text)
    lines = text.split("\n")
    lines = remove_print_artifacts(lines)
    lines = remove_repeated_lines(lines, line_counts)
    paragraphs = merge_lines_into_paragraphs(lines)

    kept_paragraphs = []
    for paragraph in paragraphs:
        if has_enough_letters(paragraph):
            kept_paragraphs.append(paragraph)
    return "\n\n".join(kept_paragraphs)


def clean_document(document_name, raw_pages):
    """Clean every page and drop pages that repeat an earlier page exactly."""
    line_counts = count_lines(raw_pages)
    clean_pages = []
    seen_page_texts = set()

    for page_number, page_text in raw_pages:
        cleaned_text = clean_page_text(page_text, line_counts, document_name)
        if not cleaned_text or cleaned_text in seen_page_texts:
            continue
        seen_page_texts.add(cleaned_text)
        clean_pages.append((page_number, cleaned_text))
    return clean_pages


# ---------------------------------------------------------------------------
# 3. Chunking (never crosses a page, so every chunk has an exact page number)
# ---------------------------------------------------------------------------
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9•(\"“])")


def split_into_sentences(paragraph):
    sentences = []
    for sentence in SENTENCE_SPLIT_PATTERN.split(paragraph):
        sentence = sentence.strip()
        if sentence:
            sentences.append(sentence)
    return sentences


def split_long_piece(piece, chunk_size):
    """Last resort for one sentence longer than chunk_size: cut on spaces."""
    parts = []
    current_part = ""
    for word in piece.split():
        word = word[:chunk_size]
        if current_part and len(current_part) + 1 + len(word) > chunk_size:
            parts.append(current_part)
            current_part = word
        else:
            current_part = (current_part + " " + word).strip()
    if current_part:
        parts.append(current_part)
    return parts


def page_to_pieces(page_text, chunk_size):
    """Paragraphs that fit, or sentences of paragraphs that are too long."""
    pieces = []
    for paragraph in page_text.split("\n\n"):
        if len(paragraph) <= chunk_size:
            pieces.append(paragraph)
            continue
        for sentence in split_into_sentences(paragraph):
            if len(sentence) <= chunk_size:
                pieces.append(sentence)
            else:
                pieces.extend(split_long_piece(sentence, chunk_size))
    return pieces


def overlap_tail(chunk_text, overlap_size):
    """Last whole sentences of a chunk, up to overlap_size characters."""
    tail = ""
    for sentence in reversed(split_into_sentences(chunk_text)):
        if len(tail) + len(sentence) + 1 > overlap_size:
            break
        tail = (sentence + " " + tail).strip()
    return tail


def chunk_page(page_text, chunk_size, chunk_overlap):
    pieces = page_to_pieces(page_text, chunk_size)
    chunks = []
    current_chunk = ""

    for piece in pieces:
        candidate = (current_chunk + "\n" + piece).strip()
        if len(candidate) <= chunk_size:
            current_chunk = candidate
            continue
        chunks.append(current_chunk)
        tail = overlap_tail(current_chunk, chunk_overlap)
        with_overlap = (tail + "\n" + piece).strip()
        if tail and len(with_overlap) <= chunk_size:
            current_chunk = with_overlap
        else:
            current_chunk = piece

    if current_chunk:
        chunks.append(current_chunk)
    return chunks


# ---------------------------------------------------------------------------
# 4. Public API
# ---------------------------------------------------------------------------
def document_id_from_name(document_name):
    stem = Path(document_name).stem.lower()
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")


def count_pdf_pages(document_path):
    return len(PdfReader(document_path).pages)


def ingest_file(
    document_path,
    chunk_size=DEFAULT_CHUNK_SIZE,
    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
) -> Tuple[List[Chunk], Optional[int]]:
    """Read one PDF/TXT file and return (chunks, number_of_pages).

    number_of_pages is None for TXT. Raises ValueError with a short message
    for unsupported, unreadable or empty files (shown on the Knowledge Base screen).
    """
    document_path = Path(document_path)
    suffix = document_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"unsupported file type: {suffix or 'no extension'}")

    try:
        raw_pages = extract_raw_pages(document_path)
    except Exception as error:
        raise ValueError(f"could not read file ({type(error).__name__})")

    document_name = document_path.name
    clean_pages = clean_document(document_name, raw_pages)
    if not clean_pages:
        raise ValueError("no readable text in file")

    document_id = document_id_from_name(document_name)
    chunks = []
    chunk_index = 0
    for page_number, page_text in clean_pages:
        for chunk_text in chunk_page(page_text, chunk_size, chunk_overlap):
            chunk = Chunk(
                chunk_id=f"{document_id}_c{chunk_index:04d}",
                doc_id=document_id,
                doc_name=document_name,
                text=chunk_text,
                page=page_number,
                chunk_index=chunk_index,
            )
            chunks.append(chunk)
            chunk_index += 1

    number_of_pages = len(raw_pages) if suffix == ".pdf" else None
    return chunks, number_of_pages