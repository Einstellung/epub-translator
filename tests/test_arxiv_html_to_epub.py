"""Offline EPUB conversion tests with local prepared LaTeXML and real Pandoc."""

import importlib
import posixpath
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from urllib.parse import urlsplit

import pytest


FIXTURES = Path(__file__).parent / "fixtures"
NS = {
    "dc": "http://purl.org/dc/elements/1.1/",
    "math": "http://www.w3.org/1998/Math/MathML",
    "opf": "http://www.idpf.org/2007/opf",
    "x": "http://www.w3.org/1999/xhtml",
}
TITLE = "A Short Book: *Basis & Coordinates*"
AUTHORS = ["First Author", "Second Author"]


@pytest.fixture
def converter(monkeypatch):
    try:
        return importlib.import_module("arxiv_html_to_epub")
    except ModuleNotFoundError as exc:
        if exc.name != "arxiv_html_prep":
            raise

    # Publisher-side tests can run before the prep module is merged.
    shim = ModuleType("arxiv_html_prep")
    shim.PrepResult = SimpleNamespace
    shim.prepare = None
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, shim.__name__, shim)
        return importlib.import_module("arxiv_html_to_epub")


@pytest.fixture
def fake_prepare(converter, monkeypatch):
    def patch(math_out):
        def prepare(source, work_dir):
            assert source == "2605.29713v2"
            paper = work_dir / "paper.html"
            shutil.copyfile(FIXTURES / "arxiv_epub_book.html", paper)
            shutil.copy(FIXTURES / "arxiv_epub_figure.svg", work_dir)
            return converter.PrepResult(
                html_path=paper,
                title=TITLE,
                authors=AUTHORS,
                stats={
                    "math_in": 4, "math_out": math_out, "boxes_unwrapped": 1,
                    "diagrams_rendered": 0, "svgs_dropped": 0, "figures_localized": 1,
                },
            )
        monkeypatch.setattr(converter, "prepare", prepare)
    return patch


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="Pandoc required to write EPUB3")
def test_cli_splits_sections_and_preserves_content(
    converter, fake_prepare, tmp_path, monkeypatch, capsys,
):
    fake_prepare(math_out=4)
    work_dir = tmp_path / "work"
    monkeypatch.chdir(tmp_path)
    converter.main(["2605.29713v2", "--work-dir", str(work_dir), "--keep-work"])
    run_dir, = work_dir.iterdir()
    assert (run_dir / "paper.html").is_file()

    with zipfile.ZipFile(tmp_path / "input/2605.29713v2.epub") as archive:
        first = archive.infolist()[0]
        assert first.filename == "mimetype"
        assert first.compress_type == zipfile.ZIP_STORED
        assert archive.read("mimetype") == b"application/epub+zip"
        documents = {
            name: ET.fromstring(archive.read(name))
            for name in archive.namelist()
            if name.endswith((".xhtml", ".opf", ".ncx", ".xml"))
        }
        names = set(archive.namelist())

    opf_name, = (name for name in documents if name.endswith(".opf"))
    opf = documents[opf_name]
    assert opf.attrib["version"] == "3.0"
    assert opf.findtext("opf:metadata/dc:title", namespaces=NS) == TITLE
    assert [e.text for e in opf.findall("opf:metadata/dc:creator", NS)] == AUTHORS
    opf_dir = posixpath.dirname(opf_name)
    manifest = {e.attrib["id"]: e for e in opf.findall("opf:manifest/opf:item", NS)}
    spine_ids = [e.attrib["idref"] for e in opf.findall("opf:spine/opf:itemref", NS)]
    spine = [documents[posixpath.join(opf_dir, manifest[idref].attrib["href"])] for idref in spine_ids]
    spine_headings = [" ".join("".join(chapter.find(".//x:h2", NS).itertext()).split())
                      for chapter in spine[1:]]
    assert spine_headings == [
        "Preface", "Chapter 1: A basis B", "Chapter 2: An aligned equation",
        "Bibliography", "Appendix A: Padding",
    ]
    assert spine[0].findtext(".//x:h1", namespaces=NS) == "A Short Book"
    assert spine[2].findtext(".//x:h3", namespaces=NS) == "A coordinate system"
    assert spine[2].find(".//x:div[@class='ltx_box']/x:p/x:strong", NS).text == "Basis vectors"
    equation = spine[3].find(".//x:table[@id='Ch2.E1']", NS)
    assert "ltx_equation" in equation.get("class", "").split()
    number = equation.find(".//x:td[@class='ltx_eqn_eqno']", NS)
    assert "".join(number.itertext()).strip() == "(2.1)"
    assert spine_ids[4] == "references"
    assert spine[4].find(".//*[@id='ref-1']") is not None
    media, = (e for e in manifest.values() if e.attrib["media-type"].startswith("image/"))
    assert posixpath.join(opf_dir, media.attrib["href"]) in names

    formulas = {e.get("id"): e for doc in documents.values() for e in doc.findall(".//math:math", NS)}
    assert set(formulas) == {"basis-symbol", "variable", "Ch2.E1.m1", "A1.E1.m1"}
    table = formulas["Ch2.E1.m1"].find(".//math:mtable", NS)
    assert table.attrib == {"columnalign": "right left", "rowspacing": "2ex"}
    assert len(table.findall("math:mtr", NS)) == 2
    assert table.find(".//math:mmultiscripts/math:mprescripts", NS) is not None
    assert formulas["A1.E1.m1"].find(".//math:mpadded", NS).attrib["width"] == "+1em"
    assert formulas["A1.E1.m1"].findtext(".//math:annotation-xml/x:span", namespaces=NS) == "Accessible label"
    assert not any(doc.findall(".//math:annotation", NS) for doc in documents.values())
    for idref, chapter in zip(spine_ids, spine, strict=True):
        has_math = chapter.find(".//math:math", NS) is not None
        assert ("mathml" in manifest[idref].get("properties", "").split()) == has_math

    for name, doc in documents.items():
        for anchor in doc.findall(".//x:a", NS):
            link = urlsplit(anchor.attrib["href"])
            if link.scheme or link.netloc or not link.fragment:
                continue
            target = posixpath.normpath(posixpath.join(posixpath.dirname(name), link.path)) if link.path else name
            assert documents[target].find(f".//*[@id='{link.fragment}']") is not None, (name, anchor.attrib)

    out = capsys.readouterr().out
    assert "6 spine documents" in out
    assert "MathML 4 prepared / 4 EPUB" in out
    assert "1 images, 1 text boxes, 4 annotations removed" in out


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="Pandoc required to write EPUB3")
def test_math_count_mismatch_exits_without_replacing_output(
    converter, fake_prepare, tmp_path,
):
    fake_prepare(math_out=5)
    output = tmp_path / "existing.epub"
    output.write_bytes(b"earlier output")
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    existing_file = work_dir / "user-file"
    existing_file.touch()

    with pytest.raises(SystemExit, match=r"MathML count mismatch \(prepared: 5, EPUB: 4\)"):
        converter.main(["2605.29713v2", "-o", str(output), "--work-dir", str(work_dir)])
    assert output.read_bytes() == b"earlier output"
    assert list(work_dir.iterdir()) == [existing_file]


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("2605.29713", "2605.29713"),
        ("2605.29713v2", "2605.29713v2"),
        ("https://arxiv.org/abs/2605.29713", "2605.29713"),
        ("https://arxiv.org/html/2605.29713v2", "2605.29713v2"),
        ("https://arxiv.org/pdf/hep-th/9901001v1.pdf", "hep-th-9901001v1"),
        ("source/paper.v2.html", "paper.v2"),
    ],
)
def test_default_output_name(converter, source, name):
    assert converter._default_output(source) == Path("input") / f"{name}.epub"
