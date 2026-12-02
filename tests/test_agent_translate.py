import json
import zipfile
from xml.etree import ElementTree as ET

import pytest

import agent_translate as agent

XHTML = "http://www.w3.org/1999/xhtml"
MATHML = "http://www.w3.org/1998/Math/MathML"
XML = "http://www.w3.org/XML/1998/namespace"


def math(value, element_id):
    return f'<math xmlns="{MATHML}" id="{element_id}"><mi>{value}</mi></math>'


CHAPTER = f"""
<h2 id="chapter">A Short Chapter</h2>
<h3 id="section">An Opening Section</h3>
<p id="intro" class="lead">Original <span id="strip" class="ltx_text">plain</span>
<em id="stress">emphasis</em> <strong>bold</strong> <sup>2</sup> <sub>0</sub>
<a id="first" href="#chapter">first link</a> and <a href="#section">another link</a>.
<span class="ltx_text ltx_font_bold">A LaTeXML <span class="ltx_text ltx_font_medium">reset</span></span>
The symbol {math("x", "inline-math")} goes with <code id="inline-code">x[0]</code>
and the image <img id="inline-img" src="asset.svg" alt="a tiny figure"/> here.<br/>Next line.</p>
<div>Container text is outside the job.<p>A child paragraph is inside the job.</p></div>
<div class="ltx_box" id="box"><p><strong>Box heading</strong></p>
<p>The explanatory box body contains prose.</p></div>
<ol><li id="list">An item with prose.</li><li id="mixed">The mixed item's own text.
<ul><li>A nested item with prose.</li></ul></li></ol>
<figure><img src="asset.svg" alt="display figure"/><figcaption>Visible figure caption.</figcaption></figure>
<p class="caption">Table description outside the table.</p>
<table id="table"><caption>Native table caption stays in table.</caption><tbody><tr><td>
<pre id="listing">table listing {math("z", "table-math")}</pre><img src="asset.svg" alt="in table"/>
</td></tr></tbody></table>
<pre id="pre">Standalone listing {math("y", "pre-math")}</pre>
<p id="empty">{math("w", "alone-math")}</p><p id="digits">42 •</p><p>中文原文</p>
"""


def make_book(path, chapters=None):
    if chapters is None:
        chapters = [("main", CHAPTER), ("next", "<h2>Second Chapter</h2><p>After the first.</p>"),
                    ("references", "<h2>Bibliography</h2><p>Omitted reference text.</p>")]
    items = "".join(f'<item id="{key}" href="text/{key}.xhtml" media-type="application/xhtml+xml"/>'
                    for key, _ in chapters)
    order = "".join(f'<itemref idref="{key}"/>' for key, _ in chapters)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        archive.writestr("META-INF/container.xml", """<container><rootfiles>
            <rootfile full-path="EPUB/package.opf"/></rootfiles></container>""")
        archive.writestr("EPUB/package.opf", f"""<package><manifest>{items}
            <item id="nav" href="nav.xhtml" properties="nav" media-type="application/xhtml+xml"/>
            </manifest><spine>{order}</spine></package>""")
        archive.writestr("EPUB/nav.xhtml",
                         f'<html xmlns="{XHTML}"><body><p>Navigation only.</p></body></html>')
        for key, body in chapters:
            archive.writestr(f"EPUB/text/{key}.xhtml",
                             f'<html xmlns="{XHTML}" xml:lang="en"><head><title>{key}</title></head>'
                             f"<body>{body}</body></html>")


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


@pytest.fixture
def run(tmp_path):
    source, run_dir = tmp_path / "source.epub", tmp_path / "run"
    make_book(source)
    return source, run_dir, agent.prepare(source, run_dir)


def test_prepare_spine_leaf_blocks_compact_markup_and_context(run):
    _, run_dir, manifest = run
    rows = load_rows(run_dir / "chunks/01.jsonl")
    html = "\n".join(row["html"] for row in rows)
    intro = next(row for row in rows if row["html"].startswith("Original "))
    assert all(isinstance(row["id"], str) for row in rows)
    assert set(int(row["id"]) for row in rows) == set(range(1, len(rows) + 1))
    assert "Original plain <i>emphasis</i>" in intro["html"]
    assert "<b" in intro["html"] and "<sup>2</sup> <sub>0</sub>" in intro["html"]
    assert '<a n="1">first link</a> and <a n="2">another link</a>' in intro["html"]
    assert "<span>reset</span>" in intro["html"] and "ltx_" not in intro["html"]
    assert "<br/>Next line." in intro["html"]
    assert set(agent._SENTINEL.findall(intro["html"])) == {
        "MATHPLACEHOLDER0001X", "CODEPLACEHOLDER00001X", "IMGPLACEHOLDER00001X",
    }
    for phrase in ("child paragraph", "Box heading", "box body", "nested item",
                   "figure caption", "Table description"):
        assert phrase in html
    for phrase in ("Container text", "mixed item's", "Standalone listing", "Native table caption",
                   "42", "中文原文", "Omitted reference", "Navigation only"):
        assert phrase not in html
    assert [chunk["chapter"] for chunk in manifest["chunks"]] == ["main", "next"]
    assert manifest["chunks"][0]["title"] == "A Short Chapter"
    assert manifest["chunks"][1]["start_id"] == len(rows) + 1
    context = (run_dir / "chunks/01.context.txt").read_text()
    assert "A Short Chapter" in context and "Container text is outside the job." in context
    assert "Second Chapter" not in context and "<a" not in context
    locations = json.loads((run_dir / "locations.json").read_text())
    assert {r["n"] for r in locations[intro["id"]]["inline"] if r["tag"] == "a"} == {"1", "2"}


def test_prepare_chunk_boundaries_context_titles_and_rerun(tmp_path, capsys):
    source, run_dir = tmp_path / "source.epub", tmp_path / "run"
    make_book(source, [
        ("main", "<h2>Chapter title</h2><h3>Smaller section</h3><p>one two three four</p>"
                 "<h3>Oversized section</h3>" + "<p>one two three four five six</p>" * 8),
        ("next", "<h2>Next chapter</h2><p>Some content.</p>"),
        ("references", "<h2>Keep via explicit empty exclusions</h2>"),
    ])
    manifest = agent.prepare(source, run_dir, chunk_words=10)
    chunks = manifest["chunks"]
    assert len(chunks) > 3
    assert chunks[0]["end_id"] == 3
    assert all(0 < chunk["words"] <= 16 for chunk in chunks)
    assert "01  8 words  Chapter title" in capsys.readouterr().out
    main = [chunk for chunk in chunks if chunk["chapter"] == "main"]
    assert all(chunk["title"] == "Oversized section" for chunk in main[1:])
    contexts = [(run_dir / "chunks" / (chunk["number"] + ".context.txt")).read_text()
                for chunk in main]
    assert len(set(contexts)) == 1
    assert "Smaller section" in contexts[0] and "Next chapter" not in contexts[0]
    write_rows(run_dir / "out/05.jsonl", [{"id": "5", "zh": "保留"}])
    (run_dir / "chunks/notes.txt").write_text("keep")
    resized = agent.prepare(source, run_dir, exclude=(), chunk_words=100)
    assert [chunk["chapter"] for chunk in resized["chunks"]] == ["main", "next", "references"]
    assert not (run_dir / "chunks/05.jsonl").exists()
    assert not (run_dir / "chunks/05.context.txt").exists()
    assert (run_dir / "chunks/notes.txt").read_text() == "keep"
    assert (run_dir / "out/05.jsonl").is_file()


@pytest.fixture
def validation_run(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "chunks").mkdir(parents=True)
    (run_dir / "out").mkdir()
    (run_dir / "manifest.json").write_text(json.dumps({
        "chunks": [{"number": "01", "start_id": 1, "end_id": 2}],
    }))
    write_rows(run_dir / "chunks/01.jsonl", [
        {"id": "1", "html": 'A link <a n="1">to formulas</a> MATHPLACEHOLDER0001X.'},
        {"id": "2", "html": "42"},
    ])
    return run_dir


GOOD = '中<a n="1">公式</a>MATHPLACEHOLDER0001X。'


@pytest.mark.parametrize(("rows", "diagnostic"), [
    ([{"id": "1", "zh": GOOD}], "missing IDs [2]"),
    ([{"id": "1", "zh": GOOD}, {"id": "2", "zh": "42"}, {"id": "3", "zh": "额外"}],
     "unexpected IDs [3]"),
    ([{"id": "1", "zh": GOOD}, {"id": "2", "zh": "42"}, {"id": "2", "zh": "42"}],
     "duplicate ID 2"),
    ([{"id": 1, "zh": GOOD}, {"id": "2", "zh": "42"}], "expected"),
    ([{"id": "1", "html": GOOD}, {"id": "2", "zh": "42"}], "expected"),
])
def test_check_rejects_id_and_row_errors(validation_run, rows, diagnostic):
    write_rows(validation_run / "out/01.jsonl", rows)
    result = agent.check(validation_run, "01")
    assert any(diagnostic in error for error in result.errors)


@pytest.mark.parametrize(("target", "diagnostic"), [
    ('中<a n="1">公式</a>。', "missing ['MATHPLACEHOLDER0001X']"),
    (GOOD + " MATHPLACEHOLDER0001X", "extra ['MATHPLACEHOLDER0001X']"),
    (GOOD + " mathplaceholder 0001 x", "extra ['mathplaceholder 0001 x']"),
    (GOOD.replace("0001X", "0001 x"), "placeholder multiset differs"),
    (GOOD.replace("MATHPLACEHOLDER0001X", "CODEPLACEHOLDER00001X"), "placeholder multiset differs"),
    (GOOD.replace('<a n="1">公式</a>', "公式"), "pseudo-tag multiset differs"),
    (GOOD.replace('n="1"', 'n="3"'), "('n', '3')"),
    (GOOD + "<b>加粗</b>", "pseudo-tag multiset differs"),
    (GOOD + "<!--注释-->", "pseudo-tag multiset differs"),
    (GOOD.replace("</a>", ""), "invalid XML fragment"),
    (GOOD + "&nbsp;", "invalid XML fragment"),
    ("", "blank translation"),
    ('English <a n="1">formula</a> MATHPLACEHOLDER0001X.', "no Han characters"),
    ('カナではなく <a n="1">かな</a> MATHPLACEHOLDER0001X.', "no Han characters"),
])
def test_check_rejects_fragment_errors(validation_run, target, diagnostic):
    write_rows(validation_run / "out/01.jsonl", [{"id": "1", "zh": target}, {"id": "2", "zh": "42"}])
    result = agent.check(validation_run)
    assert any(diagnostic in error for error in result.errors)


def test_check_warnings_and_non_english_exception(validation_run):
    write_rows(validation_run / "out/01.jsonl", [
        {"id": "1", "zh": GOOD + " This sentence contains at least eight English words in a row."},
        {"id": "2", "zh": "42"},
    ])
    result = agent.check(validation_run)
    assert not result.errors
    assert any("unchanged" in warning for warning in result.warnings)
    assert any("long English passage" in warning for warning in result.warnings)
    assert any("unusual length ratio" in warning for warning in result.warnings)
    assert agent.main(["check", str(validation_run), "--all"]) == 0
    write_rows(validation_run / "out/01.jsonl", [
        {"id": "1", "zh": GOOD}, {"id": "2", "zh": " "},
    ])
    assert agent.main(["check", str(validation_run), "01"]) == 1


def test_append_block_moves_tail_and_restores_reordered_inline_links():
    data = (b'<div><p  class = "source">One <em>this</em> <a href="#x">link</a> '
            b'<a href="#y">other</a>.</p> tail <p>Following block</p></div>')
    root = agent._parse_document(data)
    source = root[0]
    _, templates = agent.compact_inner(source)
    translated = agent._fragment('一个<a n="2">链接</a>和<a n="1"><i>另一个</i></a>。')
    updated = agent.append_blocks(data, root, {source: (translated, templates)})
    assert updated.count(b'<p  class = "source">') == 2
    root = agent._parse_document(updated)
    assert [node.tag for node in root] == ["p", "p", "p"]
    assert root[1].attrib == source.attrib
    assert root[0].tail is None and root[1].tail == " tail "
    assert [node.get("href") for node in root[1]] == ["#y", "#x"]
    assert root[1][1][0].tag == "em"


def test_assemble_preserves_untranslated_byte_identical_source_repeats(tmp_path):
    source, run_dir = tmp_path / "source.epub", tmp_path / "run"
    repeated = '<p  class = "x">Same prose.</p>' * 2
    make_book(source, [("main", repeated + "<p>Other paragraph.</p>")])
    manifest = agent.prepare(source, run_dir)
    assert manifest["source_block_chars"] == len("Same prose.Same prose.Other paragraph.")
    write_rows(run_dir / "out/01.jsonl", [{"id": "3", "zh": "另一段。"}])
    output = tmp_path / "finished.epub"
    result = agent.assemble(run_dir, output)
    assert result.missing == [1, 2]
    with zipfile.ZipFile(output) as archive:
        assert repeated.encode() in archive.read("EPUB/text/main.xhtml")


def test_assemble_partially_translated_epub_restores_masks_layout_and_ids(run, tmp_path, capsys):
    source, run_dir, manifest = run
    rows = load_rows(run_dir / "chunks/01.jsonl")
    intro = next(row for row in rows if row["html"].startswith("Original "))
    item = next(row for row in rows if row["html"].startswith("An item "))
    zh = intro["html"].replace("Original plain", "原来的文字").replace("Next line.", "下一行。")
    write_rows(run_dir / "out/01.jsonl", [{"id": intro["id"], "zh": zh},
                                         {"id": item["id"], "zh": "这是一个项目。"}])
    output = tmp_path / "finished.epub"
    result = agent.assemble(run_dir, output)
    assert set(result.translations) == {int(intro["id"]), int(item["id"])}
    assert len(result.missing) == manifest["blocks"] - 2
    lines = capsys.readouterr().out.splitlines()
    assert f"missing IDs: {', '.join(map(str, result.missing))}" in lines
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(output) as archive:
        assert archive.namelist()[0] == "mimetype"
        assert archive.getinfo("mimetype").compress_type == zipfile.ZIP_STORED
        for name in ("EPUB/package.opf", "EPUB/text/references.xhtml", "EPUB/text/next.xhtml"):
            assert archive.read(name) == original.read(name)
        data = archive.read("EPUB/text/main.xhtml")
        assert b"PLACEHOLDER" not in data and b"data-codemask" not in data and b"data-tablemask" not in data
        for name in archive.namelist():
            if name.endswith(".xhtml"):
                root = ET.fromstring(archive.read(name))
                ids = [node.get("id") for node in root.iter() if "id" in node.attrib]
                assert len(ids) == len(set(ids))

    root = ET.fromstring(data)
    body = root.find(f"{{{XHTML}}}body")
    assert body[2].get("id") == "intro" and body[2].get("lang") is None
    clone = body[3]
    assert clone.get("id") == "intro__translated"
    assert clone.get("lang") == "zh" and clone.get(f"{{{XML}}}lang") == "zh"
    assert clone.find(f".//{{{XHTML}}}em").get("id") == "stress__translated"
    assert clone.find(f".//{{{XHTML}}}a").get("href") == "#chapter"
    assert body[2].find(f".//{{{XHTML}}}span").get("id") == "strip"
    for tag, namespace, element_id in (("math", MATHML, "inline-math"),
                                       ("code", XHTML, "inline-code"), ("img", XHTML, "inline-img")):
        original_node = body[2].find(f".//{{{namespace}}}{tag}")
        translated_node = clone.find(f".//{{{namespace}}}{tag}")
        assert original_node.get("id") == element_id
        assert translated_node.get("id") == element_id + "__translated"
    assert len(body.findall(f".//{{{MATHML}}}math")) == 5
    assert len(body.findall(f".//{{{XHTML}}}table")) == 1
    assert len(body.findall(f".//{{{XHTML}}}pre")) == 2
    lists = body.findall(f".//{{{XHTML}}}ol/{{{XHTML}}}li")
    assert len(lists) == 2 and lists[0].find(f"{{{XHTML}}}div").text == "这是一个项目。"


def test_assemble_does_not_publish_when_translation_or_xhtml_is_invalid(run, tmp_path):
    _, run_dir, _ = run
    output = tmp_path / "existing.epub"
    output.write_bytes(b"prior output")
    write_rows(run_dir / "out/01.jsonl", [{"id": "1", "zh": "<b>坏掉的 XML"}])
    assert agent.main(["assemble", str(run_dir), str(output)]) == 1
    assert output.read_bytes() == b"prior output"

    bad = tmp_path / "broken.epub"
    make_book(bad, [("references", "<p>Bad XML")])
    broken_run = tmp_path / "broken-run"
    agent.prepare(bad, broken_run)
    assert agent.main(["assemble", str(broken_run), str(output)]) == 1
    assert output.read_bytes() == b"prior output"


def test_deduplicate_ids_reserves_existing_suffixes_and_preserves_open_tag_bytes():
    document = b"""<body><p id='old'><em xml:id='inner' attr='one > two'/></p>
<p id='old__translated'/><p id='old'><em attr='one > two' xml:id='inner'/></p></body>"""
    updated = agent._deduplicate_ids(document)
    expected = document.rsplit(b"id='old'", 1)[0] + b"id='old__translated_2'" + document.rsplit(
        b"id='old'", 1)[1].replace(b"xml:id='inner'", b"xml:id='inner__translated'")
    assert updated == expected
