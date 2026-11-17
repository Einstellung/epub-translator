"""Tests for mask_img: inline formula images must survive translation.

The shapes below are the ones *Fundamentals of Active Inference* (Calibre-split
publisher EPUB) actually has: inline math typeset as `<img class="class_sa">`
inside running text, display equations as an `<img>` alone in a `<figure>`, and
an `append-block` translation that is the source `<p>` followed by a translated
sibling `<p>`.
"""

import re
import zipfile

import mask_img as M
import mask_table

HEAD = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title></head><body>'
)
TAIL = "</body></html>\n"

IMG1 = '<img src="../images/02168.jpeg" alt="" class="class_sa"/>'
IMG2 = '<img src="../images/00552.jpeg" alt="" class="class_sa1"/>'
FIG = '<img src="../images/00693.jpeg" alt="" class="class_s1kf" />'


def doc(body: str) -> str:
    return HEAD + body + TAIL


def mask(html: str):
    mapping, groups = {}, {}
    out, _, _, warnings = M._mask_html(html, mapping, groups, 0, 0)
    assert warnings == []
    return out, mapping, groups


def tokens(html: str) -> list[int]:
    return [int(m.group(1)) for m in M._TOKEN_RE.finditer(html)]


# ── masking: which images ────────────────────────────────────────────────


def test_inline_images_become_sentinels_display_images_do_not():
    html = doc(
        f"<p>the dotted lines represent {IMG1}), where {IMG2}, a selection</p>"
        f'<figure id="aHT4">{FIG}</figure>'
        f"<div>{FIG} (2.3)</div>"
    )
    out, mapping, groups = mask(html)
    assert mapping == {1: IMG1, 2: IMG2}  # original markup, every attribute
    assert groups == {1: 1, 2: 1}  # same paragraph -> same group
    assert "IMGPLACEHOLDER00001X), where IMGPLACEHOLDER00002X," in out
    assert out.count(FIG) == 2  # figure and numbered display equation untouched


def test_text_inside_inline_tags_counts_but_nested_blocks_do_not():
    html = doc(
        f'<p><span class="class_shhb">y</span>{IMG1}</p>'  # text only in a span
        f"<div><p>a whole paragraph</p>{IMG2}</div>"  # div's OWN text is empty
    )
    out, mapping, _ = mask(html)
    assert mapping == {1: IMG1}
    assert IMG2 in out


def test_paragraphs_get_separate_groups_and_commented_img_is_ignored():
    html = doc(f"<p>a {IMG1}</p><!-- <img src='x'/> --><p>b {IMG2}</p>")
    out, mapping, groups = mask(html)
    assert groups == {1: 1, 2: 2}
    assert "<!-- <img src='x'/> -->" in out


def test_explicit_close_tag_is_part_of_the_element():
    img = '<img src="a.png" alt=""></img>'
    out, mapping, _ = mask(doc(f"<p>x {img} y</p>"))
    assert mapping == {1: img}
    assert "</img>" not in out


# ── restore: the happy path and the LLM's mistakes ─────────────────────────


def translated(body_en: str, body_zh: str) -> str:
    """What append-block produces: source <p> then its translated sibling."""
    return doc(f'<p class="c">{body_en}</p><p class="c">{body_zh}</p>')


EN = "where IMGPLACEHOLDER00001X, a selection of IMGPLACEHOLDER00002X values"
MAPPING = {1: IMG1, 2: IMG2}
GROUPS = {1: 1, 2: 1}


def run(html: str):
    report = M.RestoreReport(masked=len(MAPPING))
    out = M.restore_document(html, MAPPING, GROUPS, report, "t")
    return out, report


def zh_img_count(out: str) -> list[int]:
    paras = re.findall(r"<p[^>]*>(.*?)</p>", out, re.S)
    return [p.count("<img") for p in paras]


def test_round_trip_restores_both_copies():
    out, r = run(translated(EN, "其中 IMGPLACEHOLDER00001X，IMGPLACEHOLDER00002X 的一些取值"))
    assert zh_img_count(out) == [2, 2]
    assert out.count(IMG1) == 2 and out.count(IMG2) == 2
    assert r.restored == 4 and r.residue == 0
    assert (r.missing_reinserted, r.extra_removed, r.stray_removed) == (0, 0, 0)
    assert r.groups_translated == 1


def test_tolerant_matching_of_lightly_mangled_sentinels():
    out, r = run(translated(EN, "其中 imgplaceholder 00001 x，IMGPLACEHOLDER2X 的取值"))
    assert zh_img_count(out) == [2, 2]
    assert "PLACEHOLDER" not in out.upper()


def test_dropped_sentinel_is_reinserted_after_its_neighbour():
    out, r = run(translated(EN, "其中 IMGPLACEHOLDER00001X，的一些取值"))
    assert zh_img_count(out) == [2, 2]
    zh = re.findall(r"<p[^>]*>(.*?)</p>", out, re.S)[1]
    assert zh.index(IMG1) < zh.index(IMG2)  # order kept
    assert r.missing_reinserted == 1 and r.problems


def test_first_sentinel_dropped_goes_before_the_next():
    out, _ = run(translated(EN, "其中，IMGPLACEHOLDER00002X 的一些取值"))
    zh = re.findall(r"<p[^>]*>(.*?)</p>", out, re.S)[1]
    assert zh.index(IMG1) < zh.index(IMG2)


def test_all_dropped_are_appended_to_the_translation():
    out, r = run(translated(EN, "其中，的一些取值"))
    assert zh_img_count(out) == [2, 2]
    assert r.missing_reinserted == 2


def test_duplicated_sentinel_is_removed():
    out, r = run(translated(
        EN, "其中 IMGPLACEHOLDER00001X IMGPLACEHOLDER00001X，IMGPLACEHOLDER00002X 的取值"))
    assert zh_img_count(out) == [2, 2]
    assert r.extra_removed == 1


def test_sentinel_that_strays_into_another_translation_is_moved_back():
    # group 1 = first paragraph (img 1), group 2 = second paragraph (img 2);
    # the LLM, translating both in one request, put img 1 into paragraph 2.
    html = doc(
        '<p class="c">alpha IMGPLACEHOLDER00001X here</p><p class="c">甲在这里</p>'
        '<p class="c">beta IMGPLACEHOLDER00002X there</p>'
        '<p class="c">乙 IMGPLACEHOLDER00002X IMGPLACEHOLDER00001X 在那里</p>'
    )
    report = M.RestoreReport()
    out = M.restore_document(html, MAPPING, {1: 1, 2: 2}, report, "t")
    assert zh_img_count(out) == [1, 1, 1, 1]
    paras = re.findall(r"<p[^>]*>(.*?)</p>", out, re.S)
    assert IMG1 in paras[1] and IMG1 not in paras[3]
    assert report.stray_removed == 1 and report.missing_reinserted == 1


def test_untranslated_block_is_left_alone():
    html = doc('<p class="c">untranslated IMGPLACEHOLDER00001X</p><p>next paragraph</p>')
    report = M.RestoreReport()
    out = M.restore_document(html, {1: IMG1}, {1: 1}, report, "t")
    assert out.count(IMG1) == 1
    assert report.groups_untranslated == 1 and report.missing_reinserted == 0


def test_no_edit_keeps_document_bytes_outside_sentinels():
    html = translated(EN, "其中 IMGPLACEHOLDER00001X，IMGPLACEHOLDER00002X 的取值")
    out, _ = run(html)
    assert out == html.replace("IMGPLACEHOLDER00001X", IMG1).replace("IMGPLACEHOLDER00002X", IMG2)


# ── EPUB level, stacked with mask_table ────────────────────────────────────


TABLE = (
    '<table class="t"><tr><td>A ' + IMG1 + ' cell</td><td>2</td></tr></table>'
)


def make_epub(path, body):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("OEBPS/ch.xhtml", doc(body))


def read(path):
    with zipfile.ZipFile(path) as z:
        return z.read("OEBPS/ch.xhtml").decode()


def fake_translate(src, dst):
    """Mimic append-block: after every <p> with letters, add a 'translated'
    sibling that keeps the sentinels (and swaps the words for CJK)."""
    html = read(src)

    def add(m):
        inner = m.group(2)
        zh = re.sub(r"\b(?!IMGPLACEHOLDER)[A-Za-z]+\b", "译", inner)
        return m.group(0) + f"<p{m.group(1)}>{zh}</p>"

    html = re.sub(r"<p([^>]*)>(.*?)</p>", add, html, flags=re.S)
    with zipfile.ZipFile(dst, "w") as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("OEBPS/ch.xhtml", html)


def test_epub_round_trip_with_tables(tmp_path):
    body = f'<p class="c">where {IMG1}, and {IMG2} is</p><figure>{FIG}</figure>{TABLE}'
    src = tmp_path / "src.epub"
    make_epub(src, body)

    t_map, n_tables = mask_table.mask_epub(src, tmp_path / "t.epub")
    i_map, i_groups = M.mask_epub(tmp_path / "t.epub", tmp_path / "i.epub")
    assert n_tables == 1
    assert i_map == {1: IMG1, 2: IMG2}  # the img in the table cell is not seen

    fake_translate(tmp_path / "i.epub", tmp_path / "tr.epub")
    report = M.restore_epub(tmp_path / "tr.epub", tmp_path / "r1.epub", i_map, i_groups)
    mask_table.restore_epub(tmp_path / "r1.epub", tmp_path / "out.epub", t_map)
    out = read(tmp_path / "out.epub")

    assert report.restored == 4 and report.never_restored == 0 and report.residue == 0
    assert zh_img_count(out)[:2] == [2, 2]
    assert out.count(TABLE) == 1  # table byte-identical, exactly once
    assert out.count(FIG) == 1  # display figure not duplicated
    assert "PLACEHOLDER" not in out.upper()


def test_every_paragraph_gets_its_own_group():
    # Regression: groups were keyed by id() of transient lxml proxies, ids got
    # reused and unrelated paragraphs were merged into one group.
    body = "".join(f"<p>para {i} has {IMG1} and {IMG2}</p>" for i in range(60))
    _, mapping, groups = mask(doc(body))
    assert len(mapping) == 120
    assert len(set(groups.values())) == 60
    assert all(groups[2 * i + 1] == groups[2 * i + 2] == i + 1 for i in range(60))


def test_many_paragraphs_round_trip_without_repairs():
    n = 60
    html = doc("".join(
        f'<p class="c">para {i} IMGPLACEHOLDER{2*i+1:05d}X and IMGPLACEHOLDER{2*i+2:05d}X</p>'
        f'<p class="c">段落 IMGPLACEHOLDER{2*i+1:05d}X 和 IMGPLACEHOLDER{2*i+2:05d}X</p>'
        for i in range(n)))
    mapping = {k: f'<img src="{k}.png"/>' for k in range(1, 2 * n + 1)}
    groups = {k: (k + 1) // 2 for k in mapping}
    report = M.RestoreReport()
    out = M.restore_document(html, mapping, groups, report, "t")
    assert (report.missing_reinserted, report.extra_removed, report.stray_removed) == (0, 0, 0)
    assert report.groups_translated == n
    assert all(c == 2 for c in zh_img_count(out))
