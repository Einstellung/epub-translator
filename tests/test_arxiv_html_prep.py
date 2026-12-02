import logging
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

from lxml import html
import pytest

import arxiv_html_prep as prep


_FIXTURE = Path(__file__).with_name("fixtures") / "arxiv-html-prep.html"
_SAMPLE_ID = "2605.29713v2"


def test_prepare_fixture(tmp_path, monkeypatch, caplog):
    captures = []

    def capture(diagrams, work_dir):
        captures.append([(prep._diagram_html(svg), filename) for svg, filename in diagrams])
        for _, filename in diagrams:
            (work_dir / filename).write_bytes(b"test capture")

    monkeypatch.setattr(prep, "_capture_diagrams", capture)
    with caplog.at_level(logging.DEBUG, logger=prep.__name__):
        result = prep.prepare(str(_FIXTURE), tmp_path)

    assert result.html_path == tmp_path / "paper.html"
    assert result.title == "The Generative Book"
    assert result.authors == ["Ada Example", "Émile Example"]
    assert result.stats == {
        "math_in": 5,
        "math_out": 3,
        "math_in_boxes": 2,
        "math_in_diagrams": 1,
        "math_in_shell": 1,
        "boxes_unwrapped": 1,
        "diagrams_rendered": 2,
        "svgs_dropped": 2,
        "figures_localized": 2,
    }
    assert result.stats["math_out"] == (
        result.stats["math_in"] - result.stats["math_in_diagrams"] - result.stats["math_in_shell"]
    )
    assert "Could not localize image missing.png" in caplog.text
    assert "foreignObjects=2 math=2 action=box" in caplog.text
    assert "foreignObjects=6 math=1 action=diagram" in caplog.text

    markup = result.html_path.read_text(encoding="utf-8")
    assert markup.startswith("<!DOCTYPE html>")
    assert "<m:math" not in markup
    assert "<h:" not in markup
    assert "Instructions for reporting errors" not in markup
    document = html.fromstring(markup)
    assert document.xpath("/html/head/meta/@charset") == ["utf-8"]
    assert [child.tag for child in document.find("body")] == ["article"]
    assert document.xpath("//h1/text()") == ["The Gen", " Book"]
    assert document.xpath("//h2/text()") == ["Chapter 1", "References"]
    assert document.xpath("//h3/text()") == ["Introduction"]
    assert document.xpath("//section[@class='ltx_bibliography']/@id") == ["bibliography"]
    assert not document.xpath("//svg | //nav | //header | //footer | //object")
    assert "Text after the icon." in document.text_content()

    box = document.xpath("//div[@class='ltx_box']")[0]
    assert box.get("id") == "prose-box"
    # The tcolorbox's pinned colours are dropped; other declarations stay.
    assert not box.xpath(".//*[@mathcolor or @mathbackground]")
    assert not [s for s in box.xpath(".//@style") if "color" in s]
    assert box.xpath(".//p[@id='box-paragraph']/@style") == ["width:50%;"]
    assert box.getparent().tag == "div"
    assert not box.xpath("./p[@class='ltx_box_title']//p | ./p[@class='ltx_box_title']//div")
    assert box.xpath("./p[@class='ltx_box_title']/strong//em/text()") == ["Why"]
    assert box.xpath("./p[@class='ltx_box_title']/strong//math/@id") == ["title-formula"]
    assert box.xpath("./p[@id='box-paragraph']/a/@href") == ["#bibliography"]
    assert box.xpath("./ul/li/text()") == ["One item", "Another item"]
    assert box.xpath("./p/span[@id='box-latexml-paragraph']/text()") == ["An equation follows."]
    assert box.xpath("./div/span[@class='ltx_equation']/math/@id") == ["box-formula"]
    assert box.xpath("./span[@id='box-body']")

    assert document.xpath("//math/@id") == ["regular-formula", "title-formula", "box-formula"]
    assert document.xpath("//math/semantics/annotation/text()") == [r"\frac{x}{2}", "x^2"]
    assert document.xpath("//annotation-xml/span/text()") == ["A half of x"]
    assert document.xpath("//math[@id='regular-formula']/semantics/mfrac/mi/text()") == ["x"]

    [(first_capture, first_name), (_, second_name)], = captures
    assert "<foreignObject" in first_capture
    assert '<math id="diagram-formula">' in first_capture
    assert "viewBox=" in first_capture
    assert document.xpath("//figure[@id='concept-map']/img/@src") == [first_name]
    assert document.xpath("//figure[@id='concept-map']/img/@alt") == ["Concept map"]
    assert document.xpath("//figure[@id='concept-map']/figcaption/text()") == ["A diagram caption."]
    assert document.xpath("//figure[@id='two-label-figure']/img/@src") == [second_name]
    assert all((tmp_path / name).is_file() for name in (first_name, second_name))

    figures = document.xpath("//figure[@id='external-figure']/img")
    assert figures[0].get("alt") == "External diagram"
    assert figures[0].get("src") == figures[1].get("src")
    assert (tmp_path / figures[0].get("src")).read_bytes() == _FIXTURE.with_name("arxiv-html-figure.svg").read_bytes()
    assert document.xpath("//figure[@id='external-figure']/span/text()") == ["Unavailable image"]
    assert figures[2].get("src").startswith("data:image/gif;")
    assert figures[2].get("srcset") is None


@pytest.mark.parametrize("source", [
    _SAMPLE_ID,
    f"https://arxiv.org/abs/{_SAMPLE_ID}",
    f"https://arxiv.org/html/{_SAMPLE_ID}",
    f"https://arxiv.org/pdf/{_SAMPLE_ID}.pdf",
])
def test_remote_html_and_figure_downloads_are_cached(tmp_path, monkeypatch, source):
    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            if len(requests) == 1:
                return f"""
                <!doctype html>
                <html><body><article class="ltx_document">
                  <h1 class="ltx_title_document">Remote example</h1>
                  <p><img src="{_SAMPLE_ID}/a.svg" alt="Remote image"></p>
                  <p><img src="https://outside.example/test.png" alt="External host"></p>
                </article></body></html>
                """.encode()
            return b"<svg/>"

    def open_request(request, *, timeout):
        requests.append(request.full_url)
        return Response()

    monkeypatch.setattr(prep._HTTP, "open", open_request)
    result = prep.prepare(source, tmp_path)
    repeated = prep.prepare(_SAMPLE_ID, tmp_path)

    assert result.stats == repeated.stats
    assert result.authors == []
    assert result.stats["figures_localized"] == 1
    assert requests == [
        f"https://arxiv.org/html/{_SAMPLE_ID}",
        f"https://arxiv.org/html/{_SAMPLE_ID}/a.svg",
    ]
    assert (tmp_path / ".arxiv-cache" / f"{_SAMPLE_ID}.html").is_file()
    assert html.parse(result.html_path).xpath("//span/text()") == ["External host"]
    redirect = prep._ArxivRedirectHandler()
    with pytest.raises(ValueError, match="Only arxiv.org"):
        redirect.redirect_request(Request(requests[0]), None, 302, "Found", {}, "https://outside.example/test")


def test_download_error_names_canonical_html_url(tmp_path, monkeypatch):
    def open_request(request, *, timeout):
        raise HTTPError(request.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(prep._HTTP, "open", open_request)
    with pytest.raises(RuntimeError, match=r"Could not download arXiv HTML from https://arxiv.org/html/2605\.29713"):
        prep.prepare("2605.29713", tmp_path)


@pytest.mark.skipif(os.environ.get("ARXIV_NETWORK_TESTS") != "1", reason="arXiv sample test requires network")
def test_arxiv_sample(tmp_path):
    result = prep.prepare(_SAMPLE_ID, tmp_path)
    assert result.title == "The Little Book of Generative AI Foundations: An Intuitive Mathematical Primer"
    assert result.authors == ["Tianhua Chen"]
    assert result.stats == {
        "math_in": 2310,
        "math_out": 2189,
        "math_in_boxes": 230,
        "math_in_diagrams": 113,
        "math_in_shell": 8,
        "boxes_unwrapped": 28,
        "diagrams_rendered": 14,
        "svgs_dropped": 11,
        "figures_localized": 44,
    }
    document = html.parse(result.html_path)
    assert len(document.xpath("//math")) == result.stats["math_out"]
    assert not document.xpath("//svg | //object")
    for src in document.xpath("//img/@src"):
        assert (tmp_path / src).is_file()
    for src in document.xpath("//img[@class='ltx_diagram']/@src"):
        assert (tmp_path / src).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
