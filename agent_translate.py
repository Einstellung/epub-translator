#!/usr/bin/env python3
"""Prepare, check and assemble Chinese EPUB translations written as JSONL."""

from __future__ import annotations

import argparse
import json
import posixpath
import re
import shutil
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from xml.parsers import expat

from lxml import etree

import fix_layout
from glossary import _opf_path
from polish_cjk import BLOCK_TAGS
from translate_book import DEFAULTS, MaskMappings, apply_masks, drop_identical_copies, restore_masks

_CHUNK_WORDS = 2000
_EXCLUDE = ("references",)
_DOC_SUFFIXES = (".xhtml", ".html", ".htm")
_XHTML_NS = "http://www.w3.org/1999/xhtml"
_XML_NS = "http://www.w3.org/XML/1998/namespace"
_SKIP = frozenset("nav pre table script style math svg".split())
_SEMANTIC = {tag: tag for tag in (
    "a abbr b bdi bdo br cite code data del dfn ins kbd mark q ruby rp rt s samp "
    "small sub sup time u var wbr"
).split()}
_SEMANTIC.update({"em": "i", "i": "i", "strong": "b"})
_FONT_TAGS = {
    "ltx_font_bold": "b", "ltx_font_italic": "i", "ltx_font_slanted": "i",
    "ltx_font_typewriter": "code", "ltx_font_medium": "span", "ltx_font_upright": "span",
}
_VOID = {"br", "wbr"}
_SENTINEL = re.compile(r"(?:MATH|CODE|IMG)PLACEHOLDER[0-9]+X")
_RESTORABLE_SENTINEL = re.compile(r"(?:MATH|CODE|IMG)PLACEHOLDER\s*\d+\s*X", re.I)
_ENGLISH_WORD = r"[A-Za-z]+(?:[’'-][A-Za-z]+)*"
_ENGLISH = re.compile(_ENGLISH_WORD)
_LONG_ENGLISH = re.compile(rf"{_ENGLISH_WORD}(?:[\s,;:]+{_ENGLISH_WORD}){{7}}")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f\U00030000-\U0003347f]")
_OPEN_TAG = re.compile(rb"<[^\s/>]+")
_ATTR = re.compile(rb"""\s+([^\s=/>]+)\s*=\s*("[^"]*"|'[^']*')""")


@dataclass
class Block:
    id: int
    node_index: int
    inline: list[dict]
    tag: str
    html: str
    text: str
    words: int
    source_chars: int


@dataclass
class Chapter:
    idref: str
    document: str
    title: str
    context: str
    blocks: list[Block]


@dataclass
class ElementSpan:
    start: int
    content_start: int
    content_end: int
    end: int


@dataclass
class CheckResult:
    translations: dict[int, ET.Element] = field(default_factory=dict)
    missing: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _parse_document(data: bytes) -> etree._Element:
    parser = etree.XMLParser(resolve_entities=False, no_network=True, collect_ids=False)
    return etree.fromstring(data, parser)


def _local(node: etree._Element) -> str:
    if not isinstance(node.tag, str):
        return ""
    name = etree.QName(node)
    return name.localname if name.namespace in (None, _XHTML_NS) else ""


def _opening_end(data: bytes, offset: int) -> int:
    cursor = _OPEN_TAG.match(data, offset).end()
    while (attribute := _ATTR.match(data, cursor)) is not None:
        cursor = attribute.end()
    return data.index(b">", cursor) + 1


def _source_spans(data: bytes, root: etree._Element, targets) -> dict:
    """Locate the selected DOM elements in the original UTF-8 XHTML."""
    nodes = (node for node in root.iter() if isinstance(node.tag, str))
    positions = {index: node for index, node in enumerate(nodes) if node in targets}
    parser = expat.ParserCreate()
    parser.DefaultHandler = lambda _: None  # Match lxml's unresolved entity handling.
    stack = []
    spans = {}
    index = 0

    def enter(name, attrs):
        nonlocal index
        stack.append((positions.get(index), parser.CurrentByteIndex))
        index += 1

    def leave(name):
        node, start = stack.pop()
        if node is None:
            return
        content_start = _opening_end(data, start)
        if data[content_start - 2:content_start] == b"/>":
            spans[node] = ElementSpan(start, content_start, content_start, content_start)
        else:
            content_end = parser.CurrentByteIndex
            end = data.index(b">", content_end) + 1
            spans[node] = ElementSpan(start, content_start, content_end, end)

    parser.StartElementHandler = enter
    parser.EndElementHandler = leave
    parser.Parse(data, True)
    return spans


def _spine_documents(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    opf_path = _opf_path(archive)
    opf = ET.fromstring(archive.read(opf_path))
    items = {elem.attrib["id"]: elem for elem in opf.findall("./{*}manifest/{*}item")}
    documents = []
    seen = set()
    for itemref in opf.findall("./{*}spine/{*}itemref"):
        idref = itemref.attrib["idref"]
        item = items[idref]
        if "nav" in item.get("properties", "").split():
            continue
        href = unquote(urlsplit(item.attrib["href"]).path)
        path = posixpath.normpath(posixpath.join(posixpath.dirname(opf_path), href))
        if item.get("media-type") == "application/xhtml+xml" or path.lower().endswith(_DOC_SUFFIXES):
            if path not in seen:
                documents.append((idref, path))
                seen.add(path)
    return documents


def _pseudo_tag(node: etree._Element) -> str | None:
    tag = _local(node)
    if tag == "span":
        classes = node.get("class", "").split()
        return next((_FONT_TAGS[cls] for cls in classes if cls in _FONT_TAGS),
                    "span" if node.get("style") else None)
    return _SEMANTIC.get(tag)


def compact_inner(node: etree._Element) -> tuple[str, dict]:
    """Flatten presentation wrappers and record templates for semantic tags."""
    semantic_nodes = defaultdict(list)

    def collect(parent):
        for child in parent:
            tag = _pseudo_tag(child)
            if tag:
                semantic_nodes[tag].append(child)
            if _local(child) and _local(child) not in _SKIP:
                collect(child)

    collect(node)
    descriptors = {}
    templates = defaultdict(deque)
    for tag, nodes in semantic_nodes.items():
        styles = {
            (item.tag, tuple(sorted((k, v) for k, v in item.attrib.items()
                                    if k not in ("id", f"{{{_XML_NS}}}id"))))
            for item in nodes
        }
        for index, item in enumerate(nodes, 1):
            # Index every link, and distinguish same-tag runs with different styling.
            number = str(index) if tag == "a" or len(styles) > 1 else None
            descriptors[item] = (tag, number)
            templates[tag, number].append(item)

    def render(parent):
        pieces = [escape(parent.text or "", quote=False)]
        for child in parent:
            local = _local(child)
            if local and local not in _SKIP:
                template = descriptors.get(child)
                contents = render(child)
                if template:
                    tag, number = template
                    attrs = f' n="{number}"' if number is not None else ""
                    contents = f"<{tag}{attrs}/>" if tag in _VOID else f"<{tag}{attrs}>{contents}</{tag}>"
                pieces.append(contents)
            pieces.append(escape(child.tail or "", quote=False))
        return "".join(pieces)

    return re.sub(r"\s+", " ", render(node)).strip(), templates


def _fragment(html: str) -> ET.Element:
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True, insert_pis=True))
    return ET.fromstring(f"<block>{html}</block>", parser=parser)


def _plain(fragment: ET.Element) -> str:
    return "".join(fragment.itertext())


def _sentinels(fragment: ET.Element) -> Counter:
    # A sentinel split across tags cannot be restored by the maskers.
    # Count tolerant variants too, but compare the actual string exactly.
    return Counter(token for text in fragment.itertext()
                   for token in _RESTORABLE_SENTINEL.findall(text))


def _word_count(text: str) -> int:
    return len(_ENGLISH.findall(_SENTINEL.sub(" ", text)))


def _candidates(node: etree._Element) -> list[etree._Element]:
    """Get leaf blocks in DOM order for the same-tag append-block shape.

    epub_translator appends a sibling for a leaf, and falls back to append-text
    for mixed containers with separately translated child blocks. Here only the
    child blocks of mixed containers become rows. Masked and navigation subtrees
    stay outside the translation job.
    """
    if not _local(node) or _local(node) in _SKIP:
        return []
    children = [block for child in node for block in _candidates(child)]
    if children:
        return children
    if _local(node) in BLOCK_TAGS and _local(node) not in ("body", "html"):
        return [node]
    return []


def _chapter_context(body: etree._Element) -> str:
    parts = []

    def walk(node):
        tag = _local(node)
        if not tag or tag in _SKIP:
            return
        if tag in BLOCK_TAGS or tag == "br":
            parts.append("\n")
        parts.append(node.text or "")
        for child in node:
            walk(child)
            parts.append(child.tail or "")
        if tag in BLOCK_TAGS:
            parts.append("\n")

    walk(body)
    lines = (" ".join(line.split()) for line in "".join(parts).splitlines())
    return "\n\n".join(line for line in lines if line)


def extract_chapters(source: Path, exclude: tuple[str, ...]) -> list[Chapter]:
    chapters = []
    next_id = 1
    with zipfile.ZipFile(source) as archive:
        for idref, name in _spine_documents(archive):
            if idref in exclude:
                continue
            data = archive.read(name)
            root = _parse_document(data)
            body = root.find("./{*}body")
            if body is None:
                continue
            positions = {node: index for index, node in enumerate(root.iter())}
            candidates = _candidates(body)
            spans = _source_spans(data, root, set(candidates))
            blocks = []
            for node in candidates:
                html, templates = compact_inner(node)
                plain = _plain(_fragment(html))
                words = _word_count(plain)
                if words:
                    span = spans[node]
                    source_chars = len(data[span.content_start:span.content_end].decode("utf-8"))
                    inline = [{"tag": tag, "n": number, "nodes": [positions[item] for item in nodes]}
                              for (tag, number), nodes in templates.items()]
                    blocks.append(Block(next_id, positions[node], inline, _local(node),
                                        html, plain, words, source_chars))
                    next_id += 1

            heading = next((b.text for b in blocks if b.tag in {"h1", "h2", "h3"}), None)
            title = root.findtext("./{*}head/{*}title") or idref
            chapters.append(Chapter(idref, name, heading or title.strip(), _chapter_context(body),
                                    blocks))
    return chapters


def _section_units(blocks: list[Block], target: int) -> list[list[Block]]:
    sections: list[list[Block]] = []
    for block in blocks:
        if not sections or block.tag in ("h2", "h3"):
            sections.append([])
        sections[-1].append(block)

    limit = target * 8 // 5
    units = []
    for section in sections:
        if sum(b.words for b in section) <= limit:
            units.append(section)
            continue
        part = []
        words = 0
        for block in section:
            added = words + block.words
            if part and (added > limit or abs(added - target) > abs(words - target)):
                units.append(part)
                part = []
                words = 0
            part.append(block)
            words += block.words
        if part:
            units.append(part)
    return units


def chunk_blocks(blocks: list[Block], target: int) -> list[list[Block]]:
    """Group section-sized units within one spine document near the word target."""
    units = _section_units(blocks, target)
    counts = [sum(b.words for b in unit) for unit in units]
    limit = target * 8 // 5
    # Minimize squared distance from the target across this chapter. This keeps
    # a small last section with its neighbors when the available boundaries allow.
    costs = [0] * (len(units) + 1)
    stops = [0] * len(units)
    for start in reversed(range(len(units))):
        total = counts[start]
        stop = start + 1
        best = (total - target) ** 2 + costs[stop]
        for end in range(stop, len(units)):
            total += counts[end]
            if total > limit:
                break
            cost = (total - target) ** 2 + costs[end + 1]
            if cost <= best:
                best, stop = cost, end + 1
        costs[start], stops[start] = best, stop

    chunks = []
    start = 0
    while start < len(units):
        stop = stops[start]
        chunks.append([block for unit in units[start:stop] for block in unit])
        start = stop
    return chunks


def _json_write(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(source: Path, run_dir: Path, exclude: tuple[str, ...] = _EXCLUDE,
            chunk_words: int = _CHUNK_WORDS) -> dict:
    if chunk_words < 1:
        raise ValueError("chunk words must be positive")
    source = source.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if source == (run_dir / "masked.epub").resolve():
        raise ValueError("source EPUB must be outside the prepared artifacts")
    previous = _read_manifest(run_dir) if (run_dir / "manifest.json").is_file() else None

    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=run_dir) as temp:
        stage = Path(temp)
        masked, mappings = apply_masks(source, stage, "source", DEFAULTS)
        chapters = extract_chapters(masked, exclude)
        shutil.copyfile(masked, stage / "masked.epub")
        _json_write(stage / "mappings.json", asdict(mappings))
        locations = {}
        chunk_dir = stage / "chunks"
        chunk_dir.mkdir()
        manifest = {
            "source": str(source), "chunk_words": chunk_words, "exclude": list(exclude),
            "spine_documents": len(chapters), "chunks": [],
            "blocks": 0, "words": 0, "source_block_chars": 0, "compact_chars": 0,
        }
        for chapter in chapters:
            section_title = chapter.title
            for blocks in chunk_blocks(chapter.blocks, chunk_words):
                number = f"{len(manifest['chunks']) + 1:02}"
                words = sum(b.words for b in blocks)
                if blocks[0].tag in ("h2", "h3"):
                    section_title = blocks[0].text
                manifest["chunks"].append({
                    "number": number, "chapter": chapter.idref, "title": section_title,
                    "chapter_title": chapter.title,
                    "document": chapter.document, "start_id": blocks[0].id,
                    "end_id": blocks[-1].id, "blocks": len(blocks), "words": words,
                })
                with (chunk_dir / f"{number}.jsonl").open("w", encoding="utf-8") as out:
                    for block in blocks:
                        if block.tag in ("h2", "h3"):
                            section_title = block.text
                        out.write(json.dumps({"id": str(block.id), "html": block.html},
                                             ensure_ascii=False) + "\n")
                        locations[block.id] = {"node": block.node_index, "inline": block.inline}
                (chunk_dir / f"{number}.context.txt").write_text(
                    chapter.context + "\n", encoding="utf-8")
                manifest["blocks"] += len(blocks)
                manifest["words"] += words
                manifest["source_block_chars"] += sum(b.source_chars for b in blocks)
                manifest["compact_chars"] += sum(len(b.html) for b in blocks)
        _json_write(stage / "locations.json", locations)
        _json_write(stage / "manifest.json", manifest)

        (run_dir / "chunks").mkdir(exist_ok=True)
        (run_dir / "out").mkdir(exist_ok=True)
        for artifact in chunk_dir.iterdir():
            artifact.replace(run_dir / "chunks" / artifact.name)
        for name in ("masked.epub", "mappings.json", "locations.json", "manifest.json"):
            (stage / name).replace(run_dir / name)
        if previous:
            current = {chunk["number"] for chunk in manifest["chunks"]}
            stale = {chunk["number"] for chunk in previous["chunks"]} - current
            for number in stale:
                if not re.fullmatch(r"[0-9]+", number):
                    continue
                for suffix in (".jsonl", ".context.txt"):
                    (run_dir / "chunks" / (number + suffix)).unlink(missing_ok=True)

    print(f"prepare: {manifest['spine_documents']} spine documents, {manifest['blocks']} blocks, "
          f"{manifest['words']} words, {len(manifest['chunks'])} chunks")
    print(f"characters: {manifest['source_block_chars']} in source inner HTML, "
          f"{manifest['compact_chars']} in compact HTML")
    for chunk in manifest["chunks"]:
        print(f"  {chunk['number']}  {chunk['words']} words  {chunk['title']}")
    return manifest


def _read_rows(path: Path, key: str, errors: list[str]) -> dict[int, str]:
    out = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if (not isinstance(row, dict) or set(row) != {"id", key}
                        or not isinstance(row["id"], str) or not isinstance(row[key], str)):
                    raise ValueError(f'expected {{"id": string, "{key}": string}}')
                row_id = int(row["id"])
                if str(row_id) != row["id"]:
                    raise ValueError(f"invalid ID {row['id']!r}")
                if row_id in out:
                    raise ValueError(f"duplicate ID {row_id}")
                out[row_id] = row[key]
            except ValueError as exc:
                errors.append(f"{path}:{number}: {exc}")
    return out


def _tags(fragment: ET.Element) -> Counter:
    return Counter((child.tag, tuple(sorted(child.attrib.items())))
                   for child in list(fragment.iter())[1:])


def _difference(before: Counter, after: Counter) -> str:
    return f"missing {list((before - after).elements())}, extra {list((after - before).elements())}"


def _check_row(row_id: int, original: str, translated: str, result: CheckResult) -> None:
    try:
        before, after = _fragment(original), _fragment(translated)
    except ET.ParseError as exc:
        result.errors.append(f"ID {row_id}: invalid XML fragment ({exc})")
        return
    start = len(result.errors)
    source = _SENTINEL.sub(" ", _plain(before)).strip()
    translated_text = _plain(after)
    target = _SENTINEL.sub(" ", translated_text).strip()
    source_tokens, target_tokens = _sentinels(before), _sentinels(after)
    if source_tokens != target_tokens:
        result.errors.append(f"ID {row_id}: placeholder multiset differs, "
                             f"{_difference(source_tokens, target_tokens)}")
    source_tags, target_tags = _tags(before), _tags(after)
    if source_tags != target_tags:
        result.errors.append(f"ID {row_id}: pseudo-tag multiset differs, "
                             f"{_difference(source_tags, target_tags)}")
    if any(node.tag in _VOID and (len(node) or node.text) for node in after.iter()):
        result.errors.append(f"ID {row_id}: void pseudo-tag contains text or tags")
    source_has_english = bool(_word_count(source))
    if not translated_text.strip() or (source_has_english and not target):
        result.errors.append(f"ID {row_id}: blank translation")
    elif source_has_english and not _HAN.search(target):
        result.errors.append(f"ID {row_id}: translation has no Han characters")
    if target == source:
        result.warnings.append(f"ID {row_id}: unchanged text")
    if _LONG_ENGLISH.search(target):
        result.warnings.append(f"ID {row_id}: long English passage")
    source_length, target_length = (len(re.sub(r"\s+", "", text)) for text in (source, target))
    if source_length and not 0.25 <= target_length / source_length <= 2.0:
        result.warnings.append(f"ID {row_id}: unusual length ratio ({target_length / source_length:.2f})")
    if len(result.errors) == start:
        result.translations[row_id] = after


def _check_chunk(run_dir: Path, chunk: dict, result: CheckResult, *, allow_missing: bool) -> None:
    filename = chunk["number"] + ".jsonl"
    source_path = run_dir / "chunks" / filename
    target_path = run_dir / "out" / filename
    source = _read_rows(source_path, "html", result.errors)
    expected = set(range(chunk["start_id"], chunk["end_id"] + 1))
    if set(source) != expected:
        result.errors.append(f"{source_path}: source IDs differ from the manifest")
    target = _read_rows(target_path, "zh", result.errors) if target_path.exists() else {}
    extra = sorted(target.keys() - expected)
    missing = sorted(expected - target.keys())
    result.missing.extend(missing)
    if extra:
        result.errors.append(f"{filename}: unexpected IDs {extra}")
    if missing and not allow_missing:
        result.errors.append(f"{filename}: missing IDs {missing}")
    for row_id in sorted(source.keys() & target.keys() & expected):
        _check_row(row_id, source[row_id], target[row_id], result)


def _read_manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


def _check(run_dir: Path, manifest: dict, number: str | None, *, allow_missing: bool) -> CheckResult:
    result = CheckResult()
    chunks = manifest["chunks"]
    if number is not None:
        chunks = [chunk for chunk in chunks if chunk["number"] == number]
        if not chunks:
            raise ValueError(f"unknown chunk {number}")
    else:
        expected = {chunk["number"] + ".jsonl" for chunk in chunks}
        extra = sorted(p.name for p in (run_dir / "out").glob("*.jsonl") if p.name not in expected)
        if extra:
            result.errors.append(f"unexpected translation files {extra}")

    for chunk in chunks:
        _check_chunk(run_dir, chunk, result, allow_missing=allow_missing)
    return result


def _report(result: CheckResult) -> None:
    for warning in result.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    for error in result.errors:
        print(f"ERROR: {error}", file=sys.stderr)


def check(run_dir: Path, number: str | None = None) -> CheckResult:
    result = _check(run_dir, _read_manifest(run_dir), number, allow_missing=False)
    _report(result)
    print(f"check: {len(result.translations)} valid blocks, "
          f"{len(result.errors)} errors, {len(result.warnings)} warnings")
    return result


def _translated_inner(source: etree._Element, translated: ET.Element, templates: dict) -> bytes:
    clone = etree.Element(source.tag, attrib=source.attrib, nsmap=source.nsmap)

    def fill(target, content):
        target.text = content.text
        for child in content:
            original = templates[child.tag, child.get("n")].popleft()
            new = etree.SubElement(target, original.tag, attrib=original.attrib, nsmap=original.nsmap)
            fill(new, child)
            new.tail = child.tail

    fill(clone, translated)
    data = etree.tostring(clone, encoding="UTF-8", with_tail=False)
    return data[_opening_end(data, 0):data.rfind(b"</")]


def _edit_bytes(data: bytes, edits: list[tuple[int, int, bytes]]) -> bytes:
    parts = []
    cursor = 0
    for start, end, replacement in sorted(edits):
        parts.extend((data[cursor:start], replacement))
        cursor = end
    parts.append(data[cursor:])
    return b"".join(parts)


def append_blocks(data: bytes, root: etree._Element, blocks: dict) -> bytes:
    """Insert same-tag siblings ahead of the originals' tails, preserving source bytes."""
    spans = _source_spans(data, root, blocks)
    edits = []
    for node, (translation, templates) in blocks.items():
        span = spans[node]
        opening = data[span.start:span.content_start]
        closing = data[span.content_end:span.end]
        inner = _translated_inner(node, translation, templates)
        edits.append((span.end, span.end, opening + inner + closing))
    return _edit_bytes(data, edits)


def _deduplicate_ids(data: bytes) -> bytes:
    """Suffix repeated IDs after mask restoration, preserving original markup."""
    parser = expat.ParserCreate(namespace_separator=" ")
    ids = []

    def visit(name, attrs):
        for key, spelling in (("id", b"id"), (f"{_XML_NS} id", b"xml:id")):
            if key in attrs:
                ids.append((parser.CurrentByteIndex, spelling, attrs[key]))

    parser.StartElementHandler = visit
    parser.Parse(data, True)
    reserved = {value for _, _, value in ids}
    seen = set()
    edits = []
    suffixes = Counter()
    for offset, spelling, value in ids:
        if value not in seen:
            seen.add(value)
            continue
        while True:
            suffixes[value] += 1
            count = suffixes[value]
            replacement = f"{value}__translated" + (f"_{count}" if count > 1 else "")
            if replacement not in reserved:
                break
        reserved.add(replacement)
        # Find the attribute in this opening tag, even when it contains quoted >.
        attr_start = _OPEN_TAG.match(data, offset).end()
        while (match := _ATTR.match(data, attr_start)) is not None:
            if match[1] == spelling:
                edits.append((match.start(2) + 1, match.end(2) - 1, escape(replacement).encode()))
                break
            attr_start = match.end()

    return _edit_bytes(data, edits)


def _rewrite_epub(source: Path, output: Path, edit) -> None:
    with zipfile.ZipFile(source) as archive, zipfile.ZipFile(output, "w") as dest:
        entries = sorted(archive.infolist(), key=lambda entry: entry.filename != "mimetype")
        for info in entries:
            name = info.filename
            data = edit(name, archive.read(info))
            compression = zipfile.ZIP_STORED if name == "mimetype" else zipfile.ZIP_DEFLATED
            dest.writestr(info, data, compress_type=compression)


def _validate_epub(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(_DOC_SUFFIXES):
                continue
            try:
                root = ET.fromstring(archive.read(name))
            except ET.ParseError as exc:
                raise ValueError(f"{name}: invalid XHTML ({exc})") from exc
            ids = Counter(value for node in root.iter()
                          for key in ("id", f"{{{_XML_NS}}}id")
                          if (value := node.get(key)) is not None)
            duplicates = sorted(value for value, count in ids.items() if count > 1)
            if duplicates:
                raise ValueError(f"{name}: duplicate IDs {duplicates}")


def assemble(run_dir: Path, output: Path) -> CheckResult:
    manifest = _read_manifest(run_dir)
    result = _check(run_dir, manifest, None, allow_missing=True)
    _report(result)
    if result.errors:
        raise ValueError(f"cannot assemble with {len(result.errors)} validation errors")

    source = Path(manifest["source"])
    masked = run_dir / "masked.epub"
    if output.resolve() in {source.resolve(), masked.resolve()}:
        raise ValueError("output must differ from the source and masked EPUBs")
    stored = json.loads((run_dir / "mappings.json").read_text(encoding="utf-8"))
    mappings = MaskMappings(**{key: {int(i): v for i, v in value.items()}
                               for key, value in stored.items()})
    locations = json.loads((run_dir / "locations.json").read_text(encoding="utf-8"))
    documents = defaultdict(list)
    for chunk in manifest["chunks"]:
        for row_id in range(chunk["start_id"], chunk["end_id"] + 1):
            if row_id in result.translations:
                documents[chunk["document"]].append(row_id)

    def insert(name: str, data: bytes) -> bytes:
        if name not in documents:
            return data
        root = _parse_document(data)
        nodes = list(root.iter())
        blocks = {}
        for row_id in documents[name]:
            location = locations[str(row_id)]
            templates = {(item["tag"], item["n"]): deque(nodes[i] for i in item["nodes"])
                         for item in location["inline"]}
            blocks[nodes[location["node"]]] = (result.translations[row_id], templates)
        return append_blocks(data, root, blocks)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".assemble-", dir=output.parent) as temp:
        stage = Path(temp)
        raw = stage / "append-block.epub"
        restored = stage / "restored.epub"
        unique = stage / "unique.epub"
        finished = stage / "layout.epub"
        _rewrite_epub(masked, raw, insert)
        # Every accepted row has the exact image sentinels. The heuristic audit
        # can mistake an untranslated block's original CJK sibling for its clone.
        restore_masks(raw, restored, stage, "book", mappings, audit_images=False)
        dropped = drop_identical_copies(restored, source)
        _rewrite_epub(restored, unique,
                      lambda name, data: _deduplicate_ids(data)
                      if name.lower().endswith(_DOC_SUFFIXES) else data)
        layout = fix_layout.fix_epub(unique, finished)
        _validate_epub(finished)
        finished.replace(output)

    print(f"identical copies: dropped {dropped} untranslated duplicate block(s)")
    print(f"layout: lang set on {layout['lang set']} block(s), "
          f"{layout['list items merged']} list item(s) and {layout['notes merged']} note(s) merged")
    print(f"assemble: {len(result.translations)} translated blocks, "
          f"{len(result.missing)} missing, output {output}")
    if result.missing:
        print("missing IDs: " + ", ".join(map(str, result.missing)))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="extract source chunks and chapter context")
    prep.add_argument("epub", type=Path)
    prep.add_argument("run_dir", type=Path)
    prep.add_argument("--exclude", nargs="*", default=_EXCLUDE, metavar="ID")
    prep.add_argument("--chunk-words", type=int, default=_CHUNK_WORDS)
    verify = commands.add_parser("check", help="validate translated JSONL")
    verify.add_argument("run_dir", type=Path)
    selection = verify.add_mutually_exclusive_group(required=True)
    selection.add_argument("number", nargs="?", metavar="NN")
    selection.add_argument("--all", action="store_true")
    build = commands.add_parser("assemble", help="build the bilingual EPUB")
    build.add_argument("run_dir", type=Path)
    build.add_argument("output", type=Path, metavar="OUTPUT_EPUB")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepare(args.epub, args.run_dir, tuple(args.exclude), args.chunk_words)
        elif args.command == "check":
            return int(bool(check(args.run_dir, args.number).errors))
        else:
            assemble(args.run_dir, args.output)
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile, ET.ParseError,
            etree.XMLSyntaxError, expat.ExpatError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
