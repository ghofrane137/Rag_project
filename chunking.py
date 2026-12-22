"""
chunking.py

Document loading and heading-aware chunking.

Strategy (structure first, size second):
    1. Split every Markdown document by headings, so one section = one idea.
       The heading path (e.g. "Inscription > Dérogation") is stored as the
       "section" metadata, which allows citations such as
       "02_inscriptions.md, section: Dérogation".
    2. Inside a section, pack paragraphs / lists / tables together without
       cutting them, up to max_chars.
    3. Only a block that is still longer than max_chars is cut further
       (by lines for lists and tables, by sentences for paragraphs), with a
       small overlap.

This module has no heavy dependency (no NLTK, no embeddings), so it can be
run and tested quickly:
    python chunking.py
"""

import csv
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "corpus"

DEFAULT_MAX_CHARS = 800
DEFAULT_OVERLAP_CHARS = 150

# A text sitting directly under the document title (no sub-heading) and shorter
# than this is skipped: it is usually a line like "Version 2.1 - 1er septembre".
# Such chunks carry no rule, but they match many questions weakly (noise).
# The version and date already come from metadata.csv.
MIN_INTRO_CHARS = 60

HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+(?=[A-ZÀ-ÖØ-Þ0-9«(\[])")


# ============================================================
# 1. DOCUMENT LOADING
# ============================================================


def read_text(path):
    """Read a text file while handling UTF-8 and UTF-16 encodings."""

    raw = path.read_bytes()

    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")

    return raw.decode("utf-8-sig")


def load_documents(corpus_dir=CORPUS_DIR):
    """
    Load the documents listed in metadata.csv.

    Returns a list of {"page_content": str, "metadata": dict}.
    Every column of metadata.csv is kept in the metadata.
    """

    meta_path = Path(corpus_dir) / "metadata.csv"
    documents = []

    with open(meta_path, "r", encoding="utf-8-sig", newline="") as file:

        reader = csv.DictReader(file)

        for row in reader:

            metadata = {
                key.strip(): (value or "").strip()
                for key, value in row.items()
                if key is not None
            }

            document_path = Path(corpus_dir) / metadata["fichier"]

            if not document_path.exists():
                print(f"WARNING: file not found, skipped: {document_path}")
                continue

            documents.append(
                {"page_content": read_text(document_path), "metadata": metadata}
            )

    return documents


# ============================================================
# 2. SPLIT A DOCUMENT INTO SECTIONS (by Markdown headings)
# ============================================================


def split_into_sections(text, intro_label="Introduction"):
    """
    Split a Markdown text into sections.

    Returns a list of {"section": "Title > Subtitle", "body": "..."}.
    Sections without any body text are skipped (their title is still kept
    in the heading path of their children).
    """

    sections = []
    stack = []  # heading path: list of (level, title)
    lines = []
    label = intro_label
    in_code_block = False

    def add_section(section_label, body_lines):
        body = "\n".join(body_lines).strip()
        if body:
            sections.append({"section": section_label, "body": body})

    for line in text.splitlines():

        if line.strip().startswith("```"):
            in_code_block = not in_code_block

        match = None if in_code_block else HEADING_RE.match(line)

        if match:
            add_section(label, lines)
            lines = []

            level = len(match.group(1))
            title = match.group(2).strip()

            while stack and stack[-1][0] >= level:
                stack.pop()

            stack.append((level, title))
            label = " > ".join(t for _, t in stack)

        else:
            lines.append(line)

    add_section(label, lines)

    return sections


# ============================================================
# 3. SPLIT A SECTION INTO CHUNKS (by size)
# ============================================================


def hard_split(text, max_chars):
    """Split a text at word boundaries (last resort for very long units)."""

    pieces = []
    current = ""

    for word in text.split():

        candidate = f"{current} {word}".strip()

        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            pieces.append(current)

        while len(word) > max_chars:
            pieces.append(word[:max_chars])
            word = word[max_chars:]

        current = word

    if current:
        pieces.append(current)

    return pieces


def split_long_block(block, max_chars, overlap_units=1):
    """
    Split one block that is longer than max_chars.

    Lists and tables are cut by lines, paragraphs by sentences.
    The last `overlap_units` lines/sentences are repeated in the next chunk.
    """

    if "\n" in block:
        units, joiner = block.split("\n"), "\n"
    else:
        units, joiner = SENTENCE_RE.split(block), " "

    expanded = []

    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        if len(unit) > max_chars:
            expanded.extend(hard_split(unit, max_chars))
        else:
            expanded.append(unit)

    chunks = []
    current = []

    for unit in expanded:

        candidate = joiner.join(current + [unit])

        if current and len(candidate) > max_chars:

            chunks.append(joiner.join(current))

            carry = current[-overlap_units:] if overlap_units else []

            # Drop the overlap if it would make the next chunk too long.
            if carry and len(joiner.join(carry + [unit])) > max_chars:
                carry = []

            current = carry + [unit]

        else:
            current.append(unit)

    if current:
        chunks.append(joiner.join(current))

    return chunks


def chunk_section(
    body, max_chars=DEFAULT_MAX_CHARS, overlap_chars=DEFAULT_OVERLAP_CHARS
):
    """
    Turn the body of one section into one or several chunks.

    Paragraphs, lists and tables are never cut unless a single block is
    longer than max_chars.
    """

    blocks = [b.strip() for b in re.split(r"\n\s*\n", body) if b.strip()]

    chunks = []
    current = []

    for block in blocks:

        if len(block) > max_chars:

            if current:
                chunks.append("\n\n".join(current))
                current = []

            chunks.extend(split_long_block(block, max_chars))
            continue

        if current and len("\n\n".join(current + [block])) > max_chars:

            chunks.append("\n\n".join(current))

            # Small overlap: repeat the previous block if it is short.
            last = current[-1]
            fits = len(last) + 2 + len(block) <= max_chars

            carry = [last] if (len(last) <= overlap_chars and fits) else []
            current = carry + [block]

        else:
            current.append(block)

    if current:
        chunks.append("\n\n".join(current))

    return chunks


# ============================================================
# 4. FULL PIPELINE: DOCUMENTS -> CHUNKS WITH METADATA
# ============================================================


def split_documents(
    documents, max_chars=DEFAULT_MAX_CHARS, overlap_chars=DEFAULT_OVERLAP_CHARS
):
    """
    Split documents into chunks.

    Every chunk keeps all metadata of its document and gets:
        - "section": heading path of the section it comes from
        - "chunk_index": position of the chunk in the document
    """

    chunks = []

    for doc in documents:

        index = 0

        for section in split_into_sections(doc["page_content"]):

            is_intro = " > " not in section["section"]

            for text in chunk_section(section["body"], max_chars, overlap_chars):

                if is_intro and len(text) < MIN_INTRO_CHARS:
                    continue

                chunk_metadata = dict(doc["metadata"])
                chunk_metadata["section"] = section["section"]
                chunk_metadata["chunk_index"] = index

                chunks.append({"page_content": text, "metadata": chunk_metadata})

                index += 1

    return chunks


# ============================================================
# QUICK INSPECTION
# ============================================================

if __name__ == "__main__":

    docs = load_documents()
    chunks = split_documents(docs)

    lengths = [len(c["page_content"]) for c in chunks]

    print("Documents:", len(docs))
    print("Chunks:", len(chunks))

    if lengths:
        print(
            f"Length min/mean/max: {min(lengths)} / "
            f"{sum(lengths) // len(lengths)} / {max(lengths)}"
        )

    for chunk in chunks[:8]:
        meta = chunk["metadata"]
        print(
            "\n---",
            meta.get("fichier"),
            "|",
            meta["section"],
            "|",
            len(chunk["page_content"]),
        )
        print(chunk["page_content"])
