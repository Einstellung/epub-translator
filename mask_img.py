r"""Keep inline images in the translation with a MASK -> TRANSLATE -> RESTORE wrapper.

Why this exists
---------------
Publisher EPUBs often typeset inline math as tiny images: "the likelihood is
parameterised by <img src="02168.jpeg"/>, where <img src="00552.jpeg"/> is ...".
`epub_translator` keeps the source block verbatim in `append-block` mode, but
when it rebuilds the TRANSLATED copy it only carries text plus the inline tags
it maps segment by segment (`span`, `a`, `em`, ...); a text-less `<img>` has no
segment, so it is silently dropped. In *Fundamentals of Active Inference* that
lost 949 inline formula images from the Chinese half of the book ("似然的分类分布
由参数化", "节点、、、和仅在……").

The fix is the `mask_math` / `mask_code` one: every INLINE `<img>` is swapped for
an inert text sentinel `IMGPLACEHOLDER00001X` before translation. The sentinel is
text, so it travels with the sentence through the LLM and lands at the right
spot of the translated copy; afterwards every occurrence is replaced by the
ORIGINAL `<img>` markup, all attributes byte-for-byte.

Which images are masked
-----------------------
Only images whose BLOCK (nearest ancestor that is not one of the translator's
inline tags, i.e. the unit `epub_translator` translates) carries text with at
least one letter in it besides the image. A display formula / figure
(`<figure><img/></figure>`, `<div><img/> (2.3)</div>`) is left alone: a block
holding only a sentinel would be translated and appended, i.e. the figure would
be DUPLICATED, and a text-less block is passed through untouched anyway.

Failure handling (the LLM can drop, repeat or move a sentinel)
--------------------------------------------------------------
At mask time every masked image is recorded with the block it belongs to (its
"group"). At restore time, before any image goes back, each group is audited in
the parsed document:

  * the ORIGINAL block B is where the group's sentinels first occur (append-block
    keeps the source block verbatim and puts the translation after it);
  * the TRANSLATED block T is B's next sibling when it has the same tag, holds
    CJK text and is not itself an original block;
  * in T each sentinel of the group must occur exactly once. Extra copies are
    removed; a missing one is re-inserted next to its neighbour sentinel (after
    the previous one of the group, else before the next one, else at the end of
    T) so the formula is not lost; a copy that strayed into some other block is
    removed.
  * if no T is found (block left untranslated, or a layout the audit does not
    understand) nothing is edited — the group is only counted/reported.

Edits are applied on the parsed tree and the document is re-serialised ONLY when
an edit was needed (the translator has already re-serialised every document, and
tables are still empty placeholders at this point, so nothing byte-sensitive is
touched). Then every sentinel is replaced by its image in one string pass, and
anything left over is counted as residue.

Stacking
--------
`translate_book.py` masks math -> code -> table -> img and restores in reverse
(img first). Masking images LAST means images inside tables are already hidden
in a `<table data-tablemask>` placeholder and are never seen here; restoring
them FIRST means no table/code/math markup is back yet when this module edits
and re-serialises a document.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree
from lxml import html as lxml_html

from mask_common import content_files, repackage, tag_end

try:  # stay in lock-step with the translator's notion of "inline"
    from epub_translator.xml.inline import _HTML_INLINE_TAGS as _INLINE_TAGS
except Exception:  # pragma: no cover - library layout changed
    _INLINE_TAGS = frozenset(
        "a abbr b bdi bdo br cite code data dfn em i kbd mark q rp rt ruby s samp "
        "small span strong sub sup time u var wbr img svg canvas audio video map "
        "area input button select textarea label output progress meter iframe "
        "embed object script del ins slot".split()
    )

_TOKEN_PREFIX = "IMGPLACEHOLDER"
_TOKEN_SUFFIX = "X"


def _token(index: int) -> str:
    return f"{_TOKEN_PREFIX}{index:05d}{_TOKEN_SUFFIX}"


# Tolerant matcher on the way back: case change / stray spaces around the number.
_TOKEN_RE = re.compile(rf"{_TOKEN_PREFIX}\s*0*(\d+)\s*{_TOKEN_SUFFIX}", re.I)

_IMG_OPEN_RE = re.compile(r"<img\b", re.I)
_IMG_CLOSE_RE = re.compile(r"\s*</img\s*>", re.I)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_CJK_RE = re.compile(r"[㐀-鿿豈-﫿]")


# ── helpers ────────────────────────────────────────────────────────────────


def _local(el) -> str | None:
    if not isinstance(el.tag, str):
        return None  # comment / processing instruction
    return etree.QName(el).localname.lower()


def _is_block(el) -> bool:
    name = _local(el)
    if name is None:
        return False
    if name in _INLINE_TAGS:
        return False
    if name == "math" and (el.get("display") or "").lower() != "block":
        return False
    return True


def _block_of(el):
    """Nearest ancestor-or-self of `el` that is a block (what the translator
    treats as one unit)."""
    cur = el
    while cur is not None and not _is_block(cur):
        cur = cur.getparent()
    return cur


def _own_text(block) -> str:
    """Text of `block` itself: nested BLOCK descendants are their own unit and
    are skipped, but their tails belong to `block`."""
    parts = [block.text or ""]

    def walk(el):
        for child in el:
            if _local(child) is None:
                parts.append(child.tail or "")
                continue
            if not _is_block(child):
                parts.append(child.text or "")
                walk(child)
            parts.append(child.tail or "")

    walk(block)
    return "".join(parts)


def _has_letters(text: str) -> bool:
    return any(ch.isalpha() for ch in text)


def _parse(text: str):
    """Parse an XHTML document; fall back to the forgiving HTML parser.
    Returns (root, is_xml)."""
    try:
        parser = etree.XMLParser(resolve_entities=False, huge_tree=True)
        return etree.fromstring(text.encode("utf-8"), parser), True
    except etree.XMLSyntaxError:
        return lxml_html.fromstring(text), False


def _img_spans(html: str) -> list[tuple[int, int]]:
    """(start, end) of every <img> tag outside comments, in document order.
    An explicit `</img>` right after the tag is part of the element."""
    comments = [m.span() for m in _COMMENT_RE.finditer(html)]
    spans = []
    for m in _IMG_OPEN_RE.finditer(html):
        if any(a <= m.start() < b for a, b in comments):
            continue
        gt = tag_end(html, m.start())
        if gt < 0:
            continue
        end = gt + 1
        if html[gt - 1] != "/":
            close = _IMG_CLOSE_RE.match(html, end)
            if close:
                end = close.end()
        spans.append((m.start(), end))
    return spans


# ── mask ───────────────────────────────────────────────────────────────────


def _mask_html(html: str, mapping: dict[int, str], groups: dict[int, int],
               counter: int, group_counter: int) -> tuple[str, int, int, list[str]]:
    """Mask the inline <img> elements of one document.
    Returns (new_html, counter, group_counter, warnings)."""
    spans = _img_spans(html)
    if not spans:
        return html, counter, group_counter, []
    root, _ = _parse(html)
    imgs = [el for el in root.iter() if _local(el) == "img"]
    if len(imgs) != len(spans):
        return html, counter, group_counter, [
            f"{len(spans)} <img> tags in the text but {len(imgs)} in the parse tree; "
            "document left unmasked"
        ]

    # Keyed by the element itself, NOT id(): lxml hands out short-lived proxy
    # objects, and the id() of a collected proxy is reused by the next one, which
    # silently merged unrelated paragraphs into one group. Holding the element as
    # a key also keeps its proxy alive, so identity stays stable.
    block_group: dict = {}
    out: list[str] = []
    pos = 0
    for (start, end), img in zip(spans, imgs):
        block = _block_of(img.getparent()) if img.getparent() is not None else None
        if block is None or not _has_letters(_own_text(block)):
            continue  # display image / figure: leave it to the translator
        if block not in block_group:
            group_counter += 1
            block_group[block] = group_counter
        counter += 1
        mapping[counter] = html[start:end]
        groups[counter] = block_group[block]
        out.append(html[pos:start])
        out.append(_token(counter))
        pos = end
    out.append(html[pos:])
    return "".join(out), counter, group_counter, []


def mask_epub(source: Path, dest: Path) -> tuple[dict[int, str], dict[int, int]]:
    """Replace every inline <img> in `source` with a text sentinel.

    Returns (mapping index -> original <img> markup, groups index -> block id).
    Writes the masked EPUB to `dest`.
    """
    source, dest = source.resolve(), dest.resolve()
    work = dest.parent / f".{dest.stem}.imgmask"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    with zipfile.ZipFile(source) as zf:
        zf.extractall(work)

    mapping: dict[int, str] = {}
    groups: dict[int, int] = {}
    counter = group_counter = 0
    for html_path in content_files(work):
        html = html_path.read_bytes().decode("utf-8")
        if "<img" not in html.lower():
            continue
        new_html, counter, group_counter, warnings = _mask_html(
            html, mapping, groups, counter, group_counter)
        for w in warnings:
            print(f"  img mask: {html_path.relative_to(work)}: {w}")
        if new_html != html:
            html_path.write_bytes(new_html.encode("utf-8"))

    repackage(work, dest)
    shutil.rmtree(work, ignore_errors=True)
    return mapping, groups


# ── audit / repair ────────────────────────────────────────────────────────


@dataclass
class _Occ:
    idx: int
    holder: object  # element whose .text / .tail holds the token
    attr: str       # "text" | "tail"
    block: object


def _scan(root) -> list[_Occ]:
    """Every sentinel occurrence in document order."""
    occs: list[_Occ] = []

    def grab(holder, attr, owner):
        s = getattr(holder, attr)
        if not s or _TOKEN_PREFIX not in s.upper():
            return
        for m in _TOKEN_RE.finditer(s):
            occs.append(_Occ(int(m.group(1)), holder, attr, _block_of(owner)))

    def walk(el):
        if _local(el) is not None:
            grab(el, "text", el)
        for child in el:
            walk(child)
            grab(child, "tail", el)

    walk(root)
    return occs


def _remove_token(holder, attr: str, idx: int, which: int) -> None:
    """Remove the `which`-th occurrence (0-based) of sentinel `idx` from
    holder.attr."""
    s = getattr(holder, attr)
    seen = 0
    for m in _TOKEN_RE.finditer(s):
        if int(m.group(1)) != idx:
            continue
        if seen == which:
            setattr(holder, attr, s[: m.start()] + s[m.end():])
            return
        seen += 1


def _insert_after_token(holder, attr: str, idx: int, new_idx: int) -> None:
    s = getattr(holder, attr)
    for m in _TOKEN_RE.finditer(s):
        if int(m.group(1)) == idx:
            setattr(holder, attr, s[: m.end()] + " " + _token(new_idx) + s[m.end():])
            return


def _insert_before_token(holder, attr: str, idx: int, new_idx: int) -> None:
    s = getattr(holder, attr)
    for m in _TOKEN_RE.finditer(s):
        if int(m.group(1)) == idx:
            setattr(holder, attr, s[: m.start()] + _token(new_idx) + " " + s[m.start():])
            return


def _append_to_block(block, new_idx: int) -> None:
    tok = " " + _token(new_idx)
    if len(block):
        last = block[-1]
        last.tail = (last.tail or "") + tok
    else:
        block.text = (block.text or "") + tok


def _block_occs(block, idx: int) -> list[_Occ]:
    return [o for o in _scan(block) if o.idx == idx and o.block is block]


@dataclass
class RestoreReport:
    masked: int = 0             # images masked (len(mapping))
    restored: int = 0           # sentinel occurrences turned back into <img>
    groups_translated: int = 0  # groups with a recognised translated block
    groups_untranslated: int = 0
    missing_reinserted: int = 0  # dropped by the LLM, put back
    extra_removed: int = 0       # duplicated by the LLM inside the translation
    stray_removed: int = 0       # landed in a block that is not B or T
    residue: int = 0             # sentinels left in the book after restore
    never_restored: int = 0      # masked images with zero occurrences
    problems: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [
            f"img: restored {self.restored} occurrence(s) of {self.masked} inline image(s); "
            f"{self.groups_translated} translated block(s), "
            f"{self.groups_untranslated} without a recognised translation",
            f"  LLM repairs: {self.missing_reinserted} dropped sentinel(s) re-inserted, "
            f"{self.extra_removed} duplicate(s) removed, {self.stray_removed} stray(s) removed",
        ]
        if self.never_restored:
            out.append(f"  WARNING: {self.never_restored} inline image(s) never came back")
        if self.residue:
            out.append(f"  WARNING: {self.residue} IMGPLACEHOLDER sentinel(s) left in the book")
        out += [f"  {p}" for p in self.problems[:40]]
        if len(self.problems) > 40:
            out.append(f"  ... {len(self.problems) - 40} more")
        return out


def _translation_of(block, originals: set):
    nxt = block.getnext()
    while nxt is not None and _local(nxt) is None:  # skip comments
        nxt = nxt.getnext()
    if nxt is None or _local(nxt) != _local(block) or nxt in originals:
        return None
    text = "".join(nxt.itertext())
    if not _CJK_RE.search(text):
        return None
    return nxt


def repair_tree(root, groups: dict[int, int], report: RestoreReport, where: str = "") -> bool:
    """Audit every masked group in the parsed document `root` and fix what the
    LLM did to its sentinels in the translated copy. Returns True if edited."""
    occs = _scan(root)
    if not occs:
        return False
    first: dict[int, _Occ] = {}
    for o in occs:
        first.setdefault(o.idx, o)
    by_group: dict[int, list[int]] = {}
    for idx in first:
        g = groups.get(idx)
        if g is not None:
            by_group.setdefault(g, []).append(idx)
    originals = {first[i].block for i in first if i in groups}  # elements, not id()

    edited = False
    for g, present in by_group.items():
        members = sorted(i for i, gg in groups.items() if gg == g)
        B = first[min(present, key=lambda i: occs.index(first[i]))].block
        T = _translation_of(B, originals) if B is not None else None
        if T is None:
            report.groups_untranslated += 1
            extra = [o for o in occs if o.idx in members and o is not first[o.idx]
                     and o.block is not B]
            if extra:
                report.problems.append(
                    f"{where}: block with images {members} has no recognised translation "
                    f"but {len(extra)} sentinel copy(ies) elsewhere; left as is")
            continue
        report.groups_translated += 1

        # strays: copies outside B and T, and extra copies inside B
        for idx in members:
            mine = [o for o in _scan(root) if o.idx == idx]
            in_b = [o for o in mine if o.block is B]
            stray = [o for o in mine if o.block is not B and o.block is not T]
            for o in reversed(stray + in_b[1:]):
                n = [x for x in _scan(root) if x.idx == idx and x.holder is o.holder
                     and x.attr == o.attr]
                _remove_token(o.holder, o.attr, idx, len(n) - 1)
                report.stray_removed += 1
                edited = True

        # duplicates inside T
        for idx in members:
            in_t = _block_occs(T, idx)
            for o in reversed(in_t[1:]):
                n = [x for x in _scan(T) if x.idx == idx and x.holder is o.holder
                     and x.attr == o.attr]
                _remove_token(o.holder, o.attr, idx, len(n) - 1)
                report.extra_removed += 1
                edited = True

        # missing inside T: re-insert next to a neighbour of the same block
        for pos, idx in enumerate(members):
            if _block_occs(T, idx):
                continue
            prev = next((members[j] for j in range(pos - 1, -1, -1)
                         if _block_occs(T, members[j])), None)
            nxt = next((members[j] for j in range(pos + 1, len(members))
                        if _block_occs(T, members[j])), None)
            if prev is not None:
                o = _block_occs(T, prev)[0]
                _insert_after_token(o.holder, o.attr, prev, idx)
            elif nxt is not None:
                o = _block_occs(T, nxt)[0]
                _insert_before_token(o.holder, o.attr, nxt, idx)
            else:
                _append_to_block(T, idx)
            report.missing_reinserted += 1
            report.problems.append(f"{where}: image {idx} dropped by the LLM, re-inserted")
            edited = True
    return edited


# ── restore ───────────────────────────────────────────────────────────────


def restore_text(text: str, mapping: dict[int, str]) -> tuple[str, int]:
    """Replace every sentinel in `text` with its original <img> markup.
    Returns (restored_text, occurrences_restored)."""
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        original = mapping.get(int(m.group(1)))
        if original is None:
            return m.group(0)
        count += 1
        return original

    return _TOKEN_RE.sub(repl, text), count


def _serialize(root, original: str) -> str:
    """Serialise `root`, keeping the original XML declaration / DOCTYPE text."""
    body = etree.tostring(root, encoding="unicode")
    m = re.search(r"<(?![?!])", original)
    prolog = original[: m.start()] if m else ""
    return prolog + body + ("\n" if original.endswith("\n") else "")


def restore_document(html: str, mapping: dict[int, str], groups: dict[int, int],
                     report: RestoreReport, where: str = "") -> str:
    """Audit + repair + restore one document."""
    if _TOKEN_PREFIX not in html.upper():
        return html
    try:
        root = etree.fromstring(html.encode("utf-8"),
                                etree.XMLParser(resolve_entities=False, huge_tree=True))
    except etree.XMLSyntaxError as e:
        report.problems.append(f"{where}: not well-formed XML ({e}); restored without audit")
        root = None
    if root is not None and repair_tree(root, groups, report, where):
        html = _serialize(root, html)
    html, n = restore_text(html, mapping)
    report.restored += n
    left = len(_TOKEN_RE.findall(html))
    if left:
        report.residue += left
        report.problems.append(f"{where}: {left} unknown sentinel(s) left")
    return html


def restore_epub(target: Path, out: Path, mapping: dict[int, str],
                 groups: dict[int, int]) -> RestoreReport:
    """Audit, repair and restore all image sentinels in `target`; write `out`."""
    target, out = target.resolve(), out.resolve()
    work = out.parent / f".{out.stem}.imgrestore"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    with zipfile.ZipFile(target) as zf:
        zf.extractall(work)

    report = RestoreReport(masked=len(mapping))
    seen: set[int] = set()
    for html_path in content_files(work):
        html = html_path.read_bytes().decode("utf-8")
        if _TOKEN_PREFIX not in html.upper():
            continue
        seen.update(int(m.group(1)) for m in _TOKEN_RE.finditer(html))
        new_html = restore_document(html, mapping, groups, report,
                                    str(html_path.relative_to(work)))
        if new_html != html:
            html_path.write_bytes(new_html.encode("utf-8"))
    report.never_restored = len(set(mapping) - seen)

    repackage(work, out)
    shutil.rmtree(work, ignore_errors=True)
    return report
