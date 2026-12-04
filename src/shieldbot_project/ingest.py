"""ShieldBot ingestion: load markdown docs, parse YAML front matter, and chunk by
heading while keeping tables whole (R1, R2). Also holds the R3/R4 metadata filter.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

MAX_CHARS = 3000          # a section bigger than this is split on block boundaries
SHORT_PREAMBLE_WORDS = 40  # text under H1 (before first H2) shorter than this merges into the next section

TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEP = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
FILE_REF = re.compile(r"`([\w\-]+\.md)`")
SECTION_REF = re.compile(r"([A-Z][A-Za-z ]+?)\s+[—-]\s+(Section\s+\d+)")


# --------------------------------------------------------------------------- R1
@dataclass
class Document:
    path: Path
    meta: dict
    body: str


def parse_front_matter(text: str) -> tuple[dict, str]:
    """Split a '---' YAML block from the markdown body. Dates become ISO strings."""
    if not text.startswith("---"):
        return {}, text
    _, fm, body = text.split("---", 2)
    meta = yaml.safe_load(fm) or {}
    meta = {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in meta.items()}
    return meta, body.lstrip("\n")


def load_documents(kb_dir: str | Path) -> list[Document]:
    docs = []
    for p in sorted(Path(kb_dir).rglob("*.md")):
        meta, body = parse_front_matter(p.read_text(encoding="utf-8"))
        if "doc_id" not in meta:      # e.g. the KB README has no front matter
            continue
        meta["source_file"] = p.name
        meta["folder"] = p.parent.name
        docs.append(Document(p, meta, body))
    return docs


# --------------------------------------------------------------------------- R2
@dataclass
class Chunk:
    chunk_id: str
    text: str                 # what the LLM sees (section heading + body)
    embed_text: str           # what we embed / BM25-index (adds doc title + product context)
    metadata: dict = field(default_factory=dict)


def _split_sections(body: str) -> list[dict]:
    """Walk the markdown; start a new section at every heading of level >= 2.
    Text under the H1 (before any H2) is the 'preamble' section."""
    sections, stack = [], {}
    cur = {"path": [], "lines": [], "level": 1}
    for line in body.splitlines():
        m = HEADING.match(line)
        if m and len(m.group(1)) >= 2:
            sections.append(cur)
            level = len(m.group(1))
            stack = {k: v for k, v in stack.items() if k < level}
            stack[level] = m.group(2)
            h1 = [stack0] if (stack0 := stack.get(1)) else []
            cur = {"path": h1 + [stack[k] for k in sorted(stack) if k >= 2],
                   "lines": [], "level": level}
        elif m and len(m.group(1)) == 1:
            stack = {1: m.group(2)}
            cur["path"] = [m.group(2)]
        else:
            cur["lines"].append(line)
    sections.append(cur)
    return [s for s in sections if "".join(s["lines"]).strip()]


def _blocks(lines: list[str]) -> list[str]:
    """Group lines into blocks (paragraph / list / whole table). A table is ONE block."""
    blocks, buf, in_table = [], [], False
    for line in lines + [""]:
        is_tbl = bool(TABLE_LINE.match(line))
        if is_tbl != in_table and buf:
            blocks.append("\n".join(buf).strip("\n"))
            buf = []
        in_table = is_tbl
        if line.strip() == "" and not is_tbl:
            if buf:
                blocks.append("\n".join(buf).strip("\n"))
                buf = []
        else:
            buf.append(line)
    return [b for b in blocks if b.strip()]


def _split_oversize(header: str, lines: list[str]) -> list[str]:
    """Only used if a section exceeds MAX_CHARS. Never cuts inside a table; if one
    table is itself too big it is cut by rows with its header rows repeated."""
    out, cur = [], header
    for b in _blocks(lines):
        if len(cur) + len(b) > MAX_CHARS and cur.strip() != header.strip():
            out.append(cur)
            cur = header
        cur += "\n\n" + b
    out.append(cur)
    return out


def _cross_refs(text: str) -> str:
    refs = set(FILE_REF.findall(text))
    refs |= {f"{a.strip()} — {b}" for a, b in SECTION_REF.findall(text)}
    return ", ".join(sorted(refs))


def chunk_document(doc: Document) -> list[Chunk]:
    m, title = doc.meta, doc.meta.get("title", doc.path.stem)
    sections = _split_sections(doc.body)

    # merge a short, table-free preamble (e.g. the "> This edition replaces..." note) into the next section
    merged = []
    for i, s in enumerate(sections):
        text = "\n".join(s["lines"])
        if (s["level"] == 1 and i + 1 < len(sections)
                and len(text.split()) < SHORT_PREAMBLE_WORDS and not any(TABLE_LINE.match(l) for l in s["lines"])):
            sections[i + 1]["lines"] = s["lines"] + [""] + sections[i + 1]["lines"]
            continue
        merged.append(s)

    chunks = []
    for s in merged:
        section_title = " > ".join(s["path"][1:]) if len(s["path"]) > 1 else (s["path"][0] if s["path"] else title)
        header = f"[{title}] {section_title}"
        for part_no, text in enumerate(_split_oversize(header, s["lines"])):
            md = {k: v for k, v in m.items() if v is not None}
            md.update(
                section_title=section_title,
                heading_path=" > ".join(s["path"]),
                has_table=any(TABLE_LINE.match(l) for l in text.splitlines()),
                cross_refs=_cross_refs(text),
                part=part_no,
            )
            embed = (f"Document: {title}\nProduct: {m.get('product')} | Type: {m.get('doc_type')} | "
                     f"Version: {m.get('version')}\nSection: {section_title}\n\n{text}")
            chunks.append(Chunk(f"{m['doc_id']}#{len(chunks):02d}", text, embed, md))
    return chunks


def build_chunks(kb_dir: str | Path) -> list[Chunk]:
    return [c for d in load_documents(kb_dir) for c in chunk_document(d)]


# ------------------------------------------------------------------ R3 + R4 filter
def is_allowed(meta: dict, mode: str = "customer", include_superseded: bool = False) -> bool:
    """Hard metadata filter applied BEFORE retrieval results reach the LLM."""
    if meta.get("status") != "active" and not include_superseded:
        return False
    if mode != "staff" and meta.get("audience") != "public":
        return False
    return True
