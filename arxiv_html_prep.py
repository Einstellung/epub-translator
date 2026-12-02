"""Prepare LaTeXML arXiv HTML and its images for Pandoc's EPUB conversion.

Why this exists
---------------
Pandoc drops all 53 inline SVGs in arXiv:2605.29713v2, taking 343 MathML
formulas and the text in LaTeXML's tcolorboxes with them. LaTeXML places
ordinary XHTML inside SVG foreignObjects for both prose boxes and diagrams,
so treating all SVGs as images would also hide substantial translatable prose.

Exactly two foreignObjects identify a box when they contain a title and a
block-structured body. LaTeXML minipages on both sides, a list/table/display
equation, or substantial prose distinguish this from a pair of short labels.
We lift original content, links, and MathML (including TeX annotations) into
ordinary HTML blocks. The separately positioned foreignObjects in a TikZ
diagram are part of its layout and stay together. Standalone text-free
decorations with explicit icon classes or dimensions up to 48 CSS pixels are
dropped, while other SVGs are rendered.
The site navigation, report controls, and footer outside the article are
excluded with the rest of the website shell.

Diagram rendering
-----------------
On POSIX, one headless Chrome or Chromium process renders all diagrams for a
paper via a private DevTools pipe. Each diagram is laid out as inline SVG in
an HTML page so its foreignObjects use the browser's XHTML and native MathML
layout. A local stylesheet handles LaTeXML positioning, and measured labels
inform font fitting and screenshot bounds. Screenshots use two physical
pixels per CSS pixel. The browser uses installed fonts and loads no paper
scripts, remote style assets, or externally linked images. Linked figures
outside inline SVGs are copied from local files or downloaded from arxiv.org.

The classification is specific to LaTeXML's title/body structure. An SVG with
two independently positioned labels can require manual review if its markup
resembles a prose box. Browser font availability can affect diagram layout,
and labels in PNGs remain in their original language. A missing image
produces a warning and retains its alternative text. Chrome or Chromium is
required only for papers that contain diagrams. Pandoc's EPUB stage handles
chapter breaks and the removal of TeX annotations.
Set ARXIV_CHROME to select an installed browser executable. Sandboxed
environments that block Chromium's own sandbox can set
ARXIV_CHROME_NO_SANDBOX=1 while running the offline renderer.
"""

from __future__ import annotations

import base64
import copy
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from urllib.error import URLError
from urllib.parse import unquote, urldefrag, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from lxml import etree, html


_LOG = logging.getLogger(__name__)
_ARXIV_ID = re.compile(r"(?:[0-9]{4}\.[0-9]{4,5}|[a-z][a-z0-9.-]*/[0-9]{7})(?:v[0-9]+)?", re.I)
_HTML_NS = "http://www.w3.org/1999/xhtml"
_MATH_NS = "http://www.w3.org/1998/Math/MathML"
_SVG_NS = "http://www.w3.org/2000/svg"
_ELEMENT_NAMESPACES = {_HTML_NS, _MATH_NS, _SVG_NS}
_LITERAL_PREFIXES = {"html", "xhtml", "m", "mml", "math", "svg"}
_BLOCK_TAGS = {
    "address", "article", "aside", "blockquote", "div", "dl", "figure", "h1",
    "h2", "h3", "h4", "h5", "h6", "li", "ol", "p", "pre", "section", "table", "ul",
}
_BOX_BLOCK_CLASSES = {
    "ltx_description", "ltx_enumerate", "ltx_equation", "ltx_equationgroup",
    "ltx_itemize", "ltx_p", "ltx_para", "ltx_quote", "ltx_tabular", "ltx_theorem",
}
_PRESENTATION_CLASSES = {
    "ltx_foreignobject_container", "ltx_foreignobject_content", "ltx_minipage",
}
_DOWNLOAD_TIMEOUT = 45
_BROWSER_TIMEOUT = 30


@dataclass
class PrepResult:
    html_path: Path
    title: str
    authors: list[str]
    stats: dict[str, int]


def _write_bytes(path: Path, data: bytes) -> None:
    """Publish a complete file and allow independent preparations to share downloads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp_path = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)


def _check_download_url(url: str) -> None:
    parsed = urlsplit(url)
    standard_ports = {"http": 80, "https": 443}
    if (
        parsed.hostname != "arxiv.org" or parsed.scheme not in standard_ports
        or parsed.port not in {None, standard_ports[parsed.scheme]}
        or parsed.username is not None or parsed.password is not None
    ):
        raise ValueError(f"Only arxiv.org HTTP(S) downloads are supported: {url}")


class _ArxivRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_download_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_HTTP = build_opener(_ArxivRedirectHandler())


def _download(url: str, destination: Path) -> None:
    _check_download_url(url)
    if destination.is_file():
        return
    request = Request(url, headers={"User-Agent": "epub-translator arXiv HTML preparation"})
    with _HTTP.open(request, timeout=_DOWNLOAD_TIMEOUT) as response:
        _write_bytes(destination, response.read())


def _read_source(source: str, work_dir: Path) -> tuple[bytes, str]:
    local_path = Path(source).expanduser()
    if local_path.suffix.lower() in {".html", ".htm"} and not urlsplit(source).scheme:
        return local_path.read_bytes(), local_path.resolve().as_uri()

    identifier = source
    url = urlsplit(source)
    if url.scheme in {"http", "https"} and url.hostname in {
        "arxiv.org", "www.arxiv.org", "export.arxiv.org",
    }:
        kind, _, identifier = unquote(url.path).strip("/").partition("/")
        if kind not in {"abs", "html", "pdf"}:
            identifier = ""
        elif kind == "pdf":
            identifier = identifier.removesuffix(".pdf")
    if not _ARXIV_ID.fullmatch(identifier):
        raise ValueError(f"Expected an arXiv ID, arXiv abs/html/pdf URL, or local HTML file: {source!r}")

    # LaTeXML resource paths start with the paper ID and are relative to /html/.
    page_url = f"https://arxiv.org/html/{identifier}"
    cache_path = work_dir / ".arxiv-cache" / f"{identifier.replace('/', '_')}.html"
    try:
        _download(page_url, cache_path)
    except (OSError, URLError, ValueError) as exc:
        raise RuntimeError(f"Could not download arXiv HTML from {page_url}: {exc}") from exc
    return cache_path.read_bytes(), "https://arxiv.org/html/"


def _parse_source(data: bytes) -> etree._Element:
    # Respect namespace declarations in XHTML, and use HTML recovery for the
    # site's HTML5 output and fragments containing HTML-only named entities.
    parser = etree.XMLParser(no_network=True, resolve_entities=False, huge_tree=True)
    try:
        root = etree.fromstring(data, parser)
    except etree.XMLSyntaxError:
        root = html.document_fromstring(data, parser=html.HTMLParser(encoding="utf-8", huge_tree=True))

    # HTML mode represents prefixes literally. Recognize declarations as well
    # as the common prefixes when processing HTML fragments without declarations.
    namespace_contexts: dict[etree._Element, dict[str, str]] = {}
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        declarations = {
            name.removeprefix("xmlns:"): value
            for name, value in el.attrib.items()
            if name.startswith("xmlns:")
        }
        inherited = namespace_contexts.get(el.getparent(), {})
        namespaces = inherited | declarations if declarations else inherited
        if namespaces:
            namespace_contexts[el] = namespaces

        if el.tag.startswith("{"):
            namespace, _, name = el.tag[1:].partition("}")
            if namespace in _ELEMENT_NAMESPACES:
                el.tag = name
        elif ":" in el.tag:
            prefix, _, name = el.tag.partition(":")
            if namespaces.get(prefix) in _ELEMENT_NAMESPACES or (
                prefix not in namespaces and prefix in _LITERAL_PREFIXES
            ):
                el.tag = name

        # HTML5 gives math and SVG their native namespaces by element name.
        for name, value in list(el.attrib.items()):
            if (name == "xmlns" or name.startswith("xmlns:")) and value in _ELEMENT_NAMESPACES:
                del el.attrib[name]
    etree.cleanup_namespaces(root)
    return root


def _classes(el: etree._Element) -> set[str]:
    return set(el.get("class", "").split())


def _has_class(root: etree._Element, class_name: str) -> list[etree._Element]:
    return root.xpath(
        "descendant-or-self::*[contains(concat(' ', normalize-space(@class), ' '), $word)]",
        word=f" {class_name} ",
    )


def _visible_text(el: etree._Element) -> str:
    parts = el.xpath(
        "descendant-or-self::*/text()[not(ancestor::annotation or ancestor::annotation-xml)]"
    )
    return " ".join("".join(parts).split())


def _math_count(el: etree._Element) -> int:
    return sum(1 for _ in el.iter("math"))


def _foreign_objects(svg: etree._Element) -> list[etree._Element]:
    return [
        el for el in svg.iter("foreignObject", "foreignobject")
        if next(el.iterancestors("svg"), None) is svg
    ]


def _box_payload(foreign_object: etree._Element) -> list[etree._Element]:
    wrappers = [foreign_object]
    root = foreign_object
    while len(root) == 1 and _classes(root[0]) & _PRESENTATION_CLASSES:
        if (root.text or "").strip() or (root[0].tail or "").strip():
            break
        root = root[0]
        wrappers.append(root)
    return wrappers


def _classify_svg(svg: etree._Element) -> str:
    """Return box, diagram, or decoration for an inline article SVG."""
    objects = _foreign_objects(svg)
    if len(objects) == 2:
        title_wrappers, body_wrappers = map(_box_payload, objects)
        title, body = title_wrappers[-1], body_wrappers[-1]
        body_blocks = sum(
            el.tag in _BLOCK_TAGS or bool(_classes(el) & _BOX_BLOCK_CLASSES)
            for el in body.iterdescendants()
        )
        body_text = _visible_text(body)
        minipages = all(
            any("ltx_minipage" in _classes(wrapper) for wrapper in wrappers)
            for wrappers in (title_wrappers, body_wrappers)
        )
        structured_body = (
            next(body.iter("dl", "ol", "table", "ul"), None) is not None
            or any(el.get("display") == "block" for el in body.iter("math"))
        )
        prose_body = body_blocks >= 2 or len(body_text.split()) >= 8
        if (
            _visible_text(title) and body_blocks and (body_text or _math_count(body))
            and (minipages or structured_body or prose_body)
        ):
            return "box"

    # A graphic with a caption, substantive markup, or any visible text is
    # retained even if small. A standalone, tiny, text-free icon is decorative.
    if next(svg.iter("math", "desc", "image"), None) is None and not _visible_text(svg):
        in_figure = any(a.tag == "figure" or "ltx_figure" in _classes(a) for a in svg.iterancestors())
        dimensions = [_svg_pixels(svg.get(name, "")) for name in ("width", "height")]
        has_icon_class = bool(_classes(svg) & {"icon", "ltx_icon", "decorative"})
        if not in_figure and (
            has_icon_class or all(value is not None and value <= 48 for value in dimensions)
        ):
            return "decoration"
    return "diagram"


def _svg_pixels(value: str) -> float | None:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)(?:px)?", value.strip())
    return float(match[1]) if match else None


def _move_payload(source: etree._Element, target: etree._Element, *, paragraphs: bool = False) -> None:
    if len(target):
        target[-1].tail = source.text
    else:
        target.text = source.text
    for child in list(source):
        if paragraphs and child.tag == "span" and _classes(child) & _BOX_BLOCK_CLASSES:
            wrapper = etree.SubElement(target, "p" if "ltx_p" in _classes(child) else "div")
            wrapper.tail, child.tail = child.tail, None
            wrapper.append(child)
        else:
            target.append(child)


_COLOUR_ATTRS = ("mathcolor", "mathbackground")
_COLOUR_PROPERTIES = {"color", "background", "background-color", "--ltx-fg-color", "--ltx-bg-color"}


def _strip_box_colours(box: etree._Element) -> None:
    """Drop the tcolorbox's hard-coded text colours from the lifted content.

    Inside the SVG, LaTeXML pins every run and formula to the box's colours
    (black body text, white title text on the coloured title bar): on
    2605.29713v2 that is 3026 `mathcolor="#000000"` attributes, none of which
    occur in the ordinary body. Once the box is plain flow content those pins
    only do harm: a reader's dark mode renders the boxed formulas black on
    black, and the title bar that the white title was written for is gone.
    """
    for el in box.iter():
        for attr in _COLOUR_ATTRS:
            el.attrib.pop(attr, None)
        style = el.get("style")
        if style is None:
            continue
        kept = [
            decl.strip() for decl in style.split(";")
            if decl.strip() and decl.partition(":")[0].strip().lower() not in _COLOUR_PROPERTIES
        ]
        if kept:
            el.set("style", ";".join(kept) + ";")
        else:
            del el.attrib["style"]


def _unwrap_box(svg: etree._Element) -> None:
    title_objects, body_objects = map(_box_payload, _foreign_objects(svg))
    box = etree.Element("div", {"class": "ltx_box"})
    if svg.get("id"):
        box.set("id", svg.get("id"))
    title = etree.SubElement(box, "p", {"class": "ltx_box_title"})
    strong = etree.SubElement(title, "strong")
    for wrapper in title_objects:
        if wrapper.get("id"):
            etree.SubElement(strong, "span", id=wrapper.get("id"))
    for child in title_objects[-1].iterdescendants():
        if child.tag in _BLOCK_TAGS and next(child.iterancestors("math"), None) is None:
            child.tag = "span"
    _move_payload(title_objects[-1], strong)
    for wrapper in body_objects:
        if wrapper.get("id"):
            etree.SubElement(box, "span", id=wrapper.get("id"))
    _move_payload(body_objects[-1], box, paragraphs=True)
    _strip_box_colours(box)

    # The live LaTeXML output gives a block-level box an inline SVG wrapper.
    # Remove the now-unnecessary span so the new div remains a flow element.
    parent = svg.getparent()
    replace = svg
    if (
        parent.tag == "span" and _classes(parent) == {"ltx_inline-block"}
        and len(parent.attrib) == 1 and len(parent) == 1
        and not (parent.text or "").strip() and not (svg.tail or "").strip()
    ):
        replace = parent
    box.tail = replace.tail
    replace.getparent().replace(replace, box)


def _image_alt(svg: etree._Element) -> str:
    if svg.get("aria-label"):
        return svg.get("aria-label")
    title = svg.find("title")
    if title is not None and _visible_text(title):
        return _visible_text(title)
    for parent in svg.iterancestors("figure"):
        caption = parent.find("figcaption")
        if caption is not None and _visible_text(caption):
            return _visible_text(caption)
    return "Diagram"


def _replace_diagram(svg: etree._Element, filename: str) -> None:
    image = etree.Element("img", {"class": "ltx_diagram", "src": filename, "alt": _image_alt(svg)})
    if svg.get("id"):
        image.set("id", svg.get("id"))
    image.tail = svg.tail
    svg.getparent().replace(svg, image)


def _local_asset(source: str, base_url: str, work_dir: Path, *, svg: bool = False) -> str:
    absolute_url, fragment = urldefrag(urljoin(base_url, source))
    url = urlsplit(absolute_url)
    basename = Path(unquote(Path(url.path).name)).name
    basename = re.sub(r"[^\w.-]", "_", basename)[:100] or ("image.svg" if svg else "image")
    if svg and not basename.lower().endswith(".svg"):
        basename += ".svg"
    key = hashlib.sha256(absolute_url.encode()).hexdigest()[:16]
    asset = work_dir / "assets" / f"{key}-{basename}"

    if url.scheme in {"http", "https"}:
        _download(absolute_url, asset)
    elif url.scheme == "file" and url.hostname in {None, "localhost"}:
        original = Path(unquote(url.path))
        _write_bytes(asset, original.read_bytes())
    else:
        raise ValueError(f"unsupported image URL {source!r}")

    relative = asset.relative_to(work_dir).as_posix()
    return f"{relative}#{fragment}" if fragment else relative


def _localize_figures(article: etree._Element, base_url: str, work_dir: Path) -> int:
    count = 0
    for el in list(article.iter("img", "object")):
        if article not in el.iterancestors() or next(el.iterancestors("svg"), None) is not None:
            continue
        is_object = el.tag == "object"
        if is_object and el.get("type", "").split(";")[0].strip().lower() != "image/svg+xml":
            continue
        source = el.get("data" if is_object else "src")
        if not source:
            continue

        if is_object:
            image = etree.Element("img", {
                name: value for name, value in el.attrib.items() if name not in {"data", "type"}
            })
            image.set("alt", image.get("alt") or image.get("aria-label") or _visible_text(el))
            image.tail = el.tail
            el.getparent().replace(el, image)
        else:
            image = el
            image.set("alt", image.get("alt") or image.get("aria-label") or "")

        image.attrib.pop("srcset", None)
        if source.lower().startswith("data:"):
            image.set("src", source)
            continue
        try:
            localized = _local_asset(source, base_url, work_dir, svg=is_object)
        except (OSError, URLError, ValueError) as exc:
            _LOG.warning("Could not localize image %s: %s", source, exc)
            fallback = etree.Element("span", {
                key: image.get(key) for key in ("id", "class", "title") if image.get(key)
            })
            fallback.text, fallback.tail = image.get("alt"), image.tail
            image.getparent().replace(image, fallback)
        else:
            image.set("src", localized)
            count += 1
    return count


_DIAGRAM_CSS = """
:root { color-scheme: light; }
body { margin: 0; background: white; color: #292929; font-family: "Noto Serif", serif; }
#diagram-capture > svg { display: block; }
svg text, svg .ltx_foreignobject_content { font-size: .82em; line-height: 1; text-align: left; }
math { font-family: "STIX Two Math", "DejaVu Math TeX Gyre", math; }
foreignObject { --ltx-fo-width: 100%; overflow: visible; }
foreignObject[style*="font-size"] .ltx_foreignobject_content { font-size: .85em; }
foreignObject > .ltx_foreignobject_container {
    display: flex; align-items: end; height: 100%; width: min(var(--ltx-fo-width), 100%);
}
.ltx_foreignobject_content > math:only-child { translate: 0 -.1em; }
.ltx_foreignobject_container:has(> .ltx_foreignobject_content > .ltx_minipage) {
    align-items: start;
}
.ltx_foreignobject_content { display: block; line-height: 1; }
.ltx_foreignobject_content:not(:has(.ltx_minipage)) { white-space: nowrap; }
.ltx_foreignobject_content :not(svg, foreignObject, image, rect, use) {
    line-height: 1;
}
.ltx_foreignobject_content span.ltx_p { display: block; }
.ltx_foreignobject_content .ltx_minipage { display: inline-block; width: 100% !important; }
.ltx_font_bold { font-weight: bold; }
.ltx_font_italic { font-style: italic; }
.ltx_font_medium { font-weight: normal; }
.ltx_font_sansserif { font-family: sans-serif; }
.ltx_font_typewriter { font-family: monospace; }
[style*="--ltx-fg-color"] { color: var(--ltx-fg-color); }
"""


_DIAGRAM_BOUNDS = """
document.fonts.ready.then(() => {
    const container = document.querySelector('#diagram-capture');
    const svg = container.firstElementChild;
    const objects = [...svg.querySelectorAll('foreignObject')];
    const bounds = rects => ({
        left: Math.min(...rects.map(r => r.left)),
        top: Math.min(...rects.map(r => r.top)),
        right: Math.max(...rects.map(r => r.right)),
        bottom: Math.max(...rects.map(r => r.bottom)),
    });

    function paintedContent(root) {
        const rects = [...root.querySelectorAll('math, img')].map(el => el.getBoundingClientRect());
        const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
        const range = document.createRange();
        for (let node = walker.nextNode(); node; node = walker.nextNode()) {
            if (!node.textContent.trim() || node.parentElement.closest('math, style, script, title')) {
                continue;
            }
            range.selectNode(node);
            rects.push(...range.getClientRects());
        }
        return rects.filter(rect => rect.width > 0 && rect.height > 0);
    }

    // TeX and the browser use different font metrics. Reflow LaTeXML labels
    // to fit their slots, leaving room above/below the baseline for single
    // lines and MathML labels whose SVG viewport has TeX's tight glyph bounds.
    for (const object of objects) {
        const label = object.querySelector('.ltx_foreignobject_content');
        if (!label) continue;
        const slot = object.getBoundingClientRect();
        const minipage = label.querySelector('.ltx_minipage');
        const originalSize = parseFloat(getComputedStyle(label).fontSize);
        let fontSize = originalSize;
        for (let pass = 0; pass < 3; pass++) {
            const painted = paintedContent(label);
            if (!painted.length) break;
            const area = bounds(painted);
            const ratio = Math.min(
                slot.width / (area.right - area.left),
                minipage ? slot.height / (area.bottom - area.top) : 1
            );
            if (ratio >= .98 || fontSize <= originalSize * .5) break;
            fontSize = Math.max(originalSize * .5, fontSize * ratio * .98);
            label.style.fontSize = `${fontSize}px`;
        }
    }

    const svgRect = svg.getBoundingClientRect();
    if (!(svgRect.width > 0 && svgRect.height > 0)) return null;
    const extent = bounds([svgRect, ...objects.flatMap(paintedContent)]);
    // Keep a margin for strokes and move protruding labels onto the page.
    const left = extent.left - 1;
    const top = extent.top - 1;
    const right = extent.right + 1;
    const bottom = extent.bottom + 1;
    const dx = Math.max(0, -left);
    const dy = Math.max(0, -top);
    container.style.translate = `${dx}px ${dy}px`;
    return {left: left + dx, top: top + dy, right: right + dx, bottom: bottom + dy};
})
"""


def _html_bytes(root: etree._Element) -> bytes:
    return etree.tostring(root, method="html", encoding="UTF-8", doctype="<!DOCTYPE html>")


def _new_document() -> tuple[etree._Element, etree._Element, etree._Element]:
    root = etree.Element("html", lang="en")
    head = etree.SubElement(root, "head")
    etree.SubElement(head, "meta", charset="utf-8")
    body = etree.SubElement(root, "body")
    return root, head, body


def _diagram_html(svg: etree._Element) -> str:
    root, head, body = _new_document()
    etree.SubElement(head, "meta", {
        "http-equiv": "Content-Security-Policy",
        "content": "default-src 'none'; img-src data:; style-src 'unsafe-inline'",
    })
    etree.SubElement(head, "style").text = _DIAGRAM_CSS
    container = etree.SubElement(body, "div", id="diagram-capture")
    diagram = copy.deepcopy(svg)
    diagram.tail = None
    container.append(diagram)
    return _html_bytes(root).decode("utf-8")


class _DevTools:
    """Issue serial DevTools requests on Chrome's NUL-delimited private pipe."""

    def __init__(self, process: subprocess.Popen[bytes]):
        self.process = process
        self._buffer = bytearray()
        self._request_id = 0

    def send(self, method: str, params: dict | None = None, *, session: str | None = None) -> dict:
        self._request_id += 1
        request = {"id": self._request_id, "method": method, "params": params or {}}
        if session:
            request["sessionId"] = session
        try:
            self.process.stdin.write(json.dumps(request).encode() + b"\0")
            self.process.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError(f"Chrome closed its DevTools pipe during {method}") from exc

        deadline = time.monotonic() + _BROWSER_TIMEOUT
        while True:
            frame_end = self._buffer.find(b"\0")
            if frame_end != -1:
                response = json.loads(self._buffer[:frame_end])
                del self._buffer[:frame_end + 1]
                if response.get("id") != self._request_id:
                    continue
                if "error" in response:
                    raise RuntimeError(f"Chrome {method} failed: {response['error']['message']}")
                return response.get("result", {})

            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise RuntimeError(f"Chrome timed out during {method}")
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError(f"Chrome closed its DevTools pipe during {method}")
            self._buffer.extend(chunk)


def _chrome_path() -> str:
    override = os.environ.get("ARXIV_CHROME")
    if override:
        path = shutil.which(override)
        if path:
            return path
        raise RuntimeError(f"ARXIV_CHROME is not an executable browser: {override}")
    for name in ("google-chrome", "chromium", "chromium-browser", "google-chrome-stable"):
        path = shutil.which(name)
        if path:
            return path
    raise RuntimeError("Inline diagrams require Chrome or Chromium on PATH or via ARXIV_CHROME")


def _capture_diagrams(
    diagrams: list[tuple[etree._Element, str]], work_dir: Path,
) -> None:
    executable = _chrome_path()
    with TemporaryDirectory(prefix=".arxiv-browser-", dir=work_dir) as tmp_dir:
        browser_dir = Path(tmp_dir)
        stderr_path = browser_dir / "chrome.log"
        command = [
            executable, "--headless", "--remote-debugging-pipe", "--disable-background-networking",
            "--disable-component-update", "--disable-dev-shm-usage", "--no-default-browser-check",
            "--no-first-run", "--host-resolver-rules=MAP * ~NOTFOUND",
            f"--user-data-dir={browser_dir / 'profile'}", "about:blank",
        ]
        if os.geteuid() == 0 or os.environ.get("ARXIV_CHROME_NO_SANDBOX") == "1":
            command.insert(1, "--no-sandbox")

        # Chrome expects the incoming pipe on fd 3 and its outgoing pipe on
        # fd 4. Keep Chrome's ordinary stdout separate from DevTools messages.
        with stderr_path.open("wb") as stderr, subprocess.Popen(
            ["sh", "-c", 'exec "$@" 3<&0 4>&1 >&2', "arxiv-chrome", *command],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
        ) as process:
            devtools = _DevTools(process)
            try:
                _capture_on_page(devtools, diagrams, browser_dir)
            except RuntimeError as exc:
                message = stderr_path.read_text(errors="replace").strip().splitlines()
                details = "\n".join(message[-4:])
                raise RuntimeError(
                    f"Could not render inline arXiv diagrams with {executable}: {exc}\n{details}".rstrip()
                ) from exc
            finally:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for _, filename in diagrams:
            (browser_dir / filename).replace(work_dir / filename)


def _capture_on_page(
    devtools: _DevTools, diagrams: list[tuple[etree._Element, str]], destination: Path,
) -> None:
    target = devtools.send("Target.createTarget", {"url": "about:blank"})
    attached = devtools.send("Target.attachToTarget", {**target, "flatten": True})
    session = attached["sessionId"]
    devtools.send("Network.enable", session=session)
    devtools.send("Network.setBlockedURLs", {"urls": ["http://*", "https://*"]}, session=session)
    frame = devtools.send("Page.getFrameTree", session=session)["frameTree"]["frame"]["id"]
    devtools.send("Emulation.setDeviceMetricsOverride", {
        "width": 1200, "height": 900, "deviceScaleFactor": 2, "mobile": False,
    }, session=session)
    for svg, filename in diagrams:
        devtools.send("Page.setDocumentContent", {"frameId": frame, "html": _diagram_html(svg)}, session=session)
        bounds = devtools.send("Runtime.evaluate", {
            "expression": _DIAGRAM_BOUNDS,
            "awaitPromise": True,
            "returnByValue": True,
        }, session=session)
        rect = bounds.get("result", {}).get("value")
        if not rect:
            raise RuntimeError(f"SVG {svg.get('id', filename)} has no visible dimensions")
        x, y = math.floor(rect["left"]), math.floor(rect["top"])
        screenshot = devtools.send("Page.captureScreenshot", {
            "format": "png",
            "captureBeyondViewport": True,
            "clip": {
                "x": x, "y": y, "width": math.ceil(rect["right"]) - x,
                "height": math.ceil(rect["bottom"]) - y, "scale": 1,
            },
        }, session=session)
        (destination / filename).write_bytes(base64.b64decode(screenshot["data"]))


def prepare(source: str, work_dir: Path) -> PrepResult:
    """Fetch or read LaTeXML HTML and write the prepared paper into work_dir."""
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    data, base_url = _read_source(source, work_dir)
    document = _parse_source(data)
    articles = list(document.iter("article"))
    article = next((el for el in articles if "ltx_document" in _classes(el)), None)
    if article is None:
        article = articles[0] if articles else None
    if article is None:
        raise ValueError(f"No article found in arXiv HTML from {source!r}")

    titles = _has_class(article, "ltx_title_document")
    title = _visible_text(titles[0]) if titles else ""
    authors = list(dict.fromkeys(filter(None, map(_visible_text, _has_class(article, "ltx_personname")))))
    math_in = _math_count(document)
    stats = {
        "math_in": math_in,
        "math_out": 0,
        "math_in_boxes": 0,
        "math_in_diagrams": 0,
        "math_in_shell": math_in - _math_count(article),
        "boxes_unwrapped": 0,
        "diagrams_rendered": 0,
        "svgs_dropped": 0,
        "figures_localized": 0,
    }

    diagrams = []
    svgs = [(svg, article in svg.iterancestors()) for svg in document.iter("svg")]
    for index, (svg, in_article) in enumerate(svgs, 1):
        if not in_article:
            action = "shell"
        elif article not in svg.iterancestors() or next(svg.iterancestors("svg"), None) is not None:
            action = "nested"
        else:
            action = _classify_svg(svg)
        formula_count = _math_count(svg)
        _LOG.debug("SVG %02d id=%s foreignObjects=%d math=%d action=%s",
                   index, svg.get("id", "-"), len(_foreign_objects(svg)), formula_count, action)
        if action == "box":
            _unwrap_box(svg)
            stats["boxes_unwrapped"] += 1
            stats["math_in_boxes"] += formula_count
        elif action == "diagram":
            filename = f"diagram-{len(diagrams) + 1:03d}.png"
            diagrams.append((svg, filename))
            stats["math_in_diagrams"] += formula_count
        elif action == "decoration":
            _remove_with_tail(svg)
            stats["svgs_dropped"] += 1
        elif action == "shell":
            stats["svgs_dropped"] += 1

    stats["figures_localized"] = _localize_figures(article, base_url, work_dir)
    if diagrams:
        _capture_diagrams(diagrams, work_dir)
        for svg, filename in diagrams:
            _replace_diagram(svg, filename)
    stats["diagrams_rendered"] = len(diagrams)
    stats["math_out"] = _math_count(article)
    expected_math = math_in - stats["math_in_shell"] - stats["math_in_diagrams"]
    if stats["math_out"] != expected_math or next(article.iter("svg"), None) is not None:
        raise RuntimeError(
            f"arXiv HTML preparation did not preserve the article: "
            f"expected {expected_math} formulas, found {stats['math_out']}"
        )

    root, head, body = _new_document()
    if document.get("lang"):
        root.set("lang", document.get("lang"))
    etree.SubElement(head, "title").text = title
    article.tail = None
    body.append(article)
    output = work_dir / "paper.html"
    _write_bytes(output, _html_bytes(root))
    return PrepResult(output, title, authors, stats)


def _remove_with_tail(el: etree._Element) -> None:
    parent = el.getparent()
    previous = el.getprevious()
    if previous is None:
        parent.text = (parent.text or "") + (el.tail or "")
    else:
        previous.tail = (previous.tail or "") + (el.tail or "")
    parent.remove(el)
