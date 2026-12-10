"""Turns parsed articles into retrieval chunks, and lists every unit path each chunk holds.

- One chunk per article when it fits MAX_CHARS (about 800 tokens).
- Longer articles are split by ust./§; consecutive small units are packed together.
- A unit that is still too long (e.g. a list of 50 definitions) is split into
  groups of points, each repeating the unit's lead-in sentence, so a point
  never appears without the sentence that introduces it.

Every chunk text starts with its "Art. N." line. `paths` lists the addressable
units inside a chunk ("art. 113", "art. 113 ust. 2 pkt 1 lit. a", ...) for the
unit index used by `navigator show` and pinned retrieval.
"""

import re
from dataclasses import dataclass, field

from navigator.ingest.parser import Article, Block, Unit

MAX_CHARS = 3200  # ~800 tokens of Polish text

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


@dataclass
class Chunk:
    unit_path: str  # what the chunk covers, e.g. "art. 113 ust. 1–4" or "art. 2 pkt 1–14"
    heading_path: tuple[str, ...]
    page: int
    text: str
    paths: list[str] = field(default_factory=list)


def normalize_unit_path(path: str) -> str:
    """'Art. 300¹ §1' -> 'art. 300^1 § 1'; 'art 96 ust 1' -> 'art. 96 ust. 1'."""
    path = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "^" + m.group(1).translate(_SUPERSCRIPTS), path)
    path = re.sub(r"\s*\^\s*", "^", path)
    path = re.sub(r"§\s*", "§ ", path)
    path = re.sub(
        r"\b(art|ust|pkt|lit)\b\.?",
        lambda m: {"art": "art.", "ust": "ust.", "pkt": "pkt", "lit": "lit."}[m.group(1).lower()],
        path,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", path).strip()


def _unit_path(article: Article, unit: Unit) -> str:
    base = f"art. {article.label}"
    return base if unit.label is None else f"{base} {unit.marker} {unit.label}"


def _block_paths(article: Article, unit: Unit, blocks: list[Block], current_pkt: str | None = None) -> list[str]:
    base = _unit_path(article, unit)
    paths: list[str] = []
    for block in blocks:
        if block.kind == "pkt":
            current_pkt = block.label
            paths.append(f"{base} pkt {block.label}")
        elif block.kind == "lit":
            paths.append(f"{base} pkt {current_pkt} lit. {block.label}" if current_pkt else f"{base} lit. {block.label}")
    return paths


def _span(prefix: str, labels: list[str]) -> str:
    return f"{prefix} {labels[0]}" if len(labels) == 1 else f"{prefix} {labels[0]}–{labels[-1]}"


@dataclass
class _Segment:
    text: str
    paths: list[str]
    unit: Unit | None  # set for whole units, which may be packed together
    path: str  # used when the segment stands alone


def _split_unit(article: Article, unit: Unit) -> list[_Segment]:
    """Split one long unit into groups of points that each repeat the lead-in."""
    first_pkt = next((i for i, b in enumerate(unit.blocks) if b.kind == "pkt"), None)
    if first_pkt is None:
        text = "\n".join(b.text for b in unit.blocks)
        paths = ([_unit_path(article, unit)] if unit.label else []) + _block_paths(article, unit, unit.blocks)
        return [_Segment(text, paths, None, _unit_path(article, unit))]

    lead = "\n".join(b.text for b in unit.blocks[:first_pkt])
    items: list[list[Block]] = []
    for block in unit.blocks[first_pkt:]:
        if block.kind == "pkt" or not items:
            items.append([block])
        else:
            items[-1].append(block)  # lit, tiret or closing text belongs to the point before it

    groups: list[list[list[Block]]] = [[]]
    budget = MAX_CHARS - len(lead)
    for item in items:
        size = sum(len(b.text) + 1 for b in item)
        used = sum(len(b.text) + 1 for it in groups[-1] for b in it)
        if groups[-1] and used + size > budget:
            groups.append([])
        groups[-1].append(item)

    segments = []
    base = _unit_path(article, unit)
    for n, group in enumerate(groups):
        blocks = [b for item in group for b in item]
        labels = [item[0].label for item in group if item[0].kind == "pkt" and item[0].label]
        paths = ([base] if unit.label and n == 0 else []) + _block_paths(article, unit, blocks)
        text = "\n".join([lead, *(b.text for b in blocks)]) if lead else "\n".join(b.text for b in blocks)
        segments.append(_Segment(text, paths, None, _span(f"{base} pkt", labels) if labels else base))
    return segments


def chunk_article(article: Article) -> list[Chunk]:
    header = f"Art. {article.label}."
    art_path = f"art. {article.label}"
    body = article.body()

    def unit_paths(unit: Unit) -> list[str]:
        return ([_unit_path(article, unit)] if unit.label else []) + _block_paths(article, unit, unit.blocks)

    if len(body) <= MAX_CHARS:
        paths = [art_path] + [p for u in article.units for p in unit_paths(u)]
        return [Chunk(art_path, article.heading_path, article.page, f"{header}\n{body}", paths)]

    segments: list[_Segment] = []
    for unit in article.units:
        text = "\n".join(b.text for b in unit.blocks)
        if len(text) <= MAX_CHARS:
            segments.append(_Segment(text, unit_paths(unit), unit, _unit_path(article, unit)))
        else:
            segments.extend(_split_unit(article, unit))

    chunks: list[Chunk] = []
    packed: list[_Segment] = []

    def flush() -> None:
        if not packed:
            return
        units = [s.unit for s in packed if s.unit is not None and s.unit.label]
        if len(packed) == 1 or not units:
            path = packed[0].path
        else:
            path = _span(f"{art_path} {units[0].marker}", [u.label for u in units if u.label])
        text = "\n".join(s.text for s in packed)
        paths = [p for s in packed for p in s.paths]
        chunks.append(Chunk(path, article.heading_path, article.page, f"{header}\n{text}", paths))
        packed.clear()

    for seg in segments:
        if seg.unit is None:
            flush()
            packed.append(seg)
            flush()
            continue
        if packed and sum(len(s.text) + 1 for s in packed) + len(seg.text) > MAX_CHARS:
            flush()
        packed.append(seg)
    flush()

    chunks[0].paths.insert(0, art_path)
    return chunks
