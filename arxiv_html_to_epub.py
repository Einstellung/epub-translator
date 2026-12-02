"""Convert prepared LaTeXML HTML into a chapter-split EPUB3 for translation."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from copy import deepcopy
from pathlib import Path
from urllib.parse import unquote, urlsplit

from lxml import etree, html

from arxiv_html_prep import prepare, PrepResult
from pdf_to_epub import _check_pandoc, _repackage_epub, _strip_annotations, _validate_xml


_MATHML_NS = "http://www.w3.org/1998/Math/MathML"
_XHTML_NS = "http://www.w3.org/1999/xhtml"
_OPF_NS = {"opf": "http://www.idpf.org/2007/opf"}
_MATH_MARKER = "data-arxiv-epub-math"
_BIBLIOGRAPHY_MARKER = "data-arxiv-epub-bibliography"
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


def _default_output(source: str) -> Path:
    url = urlsplit(source)
    if url.scheme in {"http", "https"}:
        identifier = unquote(url.path.lstrip("/").partition("/")[2]).removesuffix(".pdf")
    elif Path(source).suffix.lower() in {".html", ".htm"}:
        identifier = Path(source).stem
    else:
        identifier = source
    return Path("input") / f"{identifier.replace('/', '-')}.epub"


def _expose_headings(document: etree._ElementTree) -> None:
    """Expose LaTeXML headings to Pandoc's EPUB splitter and keep their anchors."""
    for section in reversed(list(document.iter("section"))):
        classes = section.get("class", "").split()
        bibliography = "ltx_bibliography" in classes
        heading = next((child for child in section if child.tag in _HEADINGS), None)
        if bibliography:
            if heading is None:
                heading = html.Element("h2")
                heading.text = "References"
                section.insert(0, heading)
            heading.tag = "h2"
            heading.set(_BIBLIOGRAPHY_MARKER, "true")
        if heading is None:
            continue

        # Pandoc's section wrapper takes its ID from the header. Keep a separate
        # anchor when the source names the section and the header independently.
        section_id = section.get("id")
        heading_id = heading.get("id")
        if section_id:
            heading.set("id", section_id)
            if heading_id and heading_id != section_id:
                alias = html.Element("span", id=heading_id)
                alias.tail, heading.text = heading.text, None
                heading.insert(0, alias)
        classes.extend(heading.get("class", "").split())
        if classes:
            heading.set("class", " ".join(dict.fromkeys(classes)))
        section.drop_tag()

    # Pandoc drops these IDs from its paragraph and inline nodes. Preserve
    # citation backlinks by giving their IDs to an empty span at the same spot.
    for node in document.xpath("//p[@id] | //em[@id] | //cite[@id]"):
        anchor = html.Element("span", id=node.attrib.pop("id"))
        anchor.tail, node.text = node.text, None
        node.insert(0, anchor)


def _mask_math(document: etree._ElementTree) -> list[etree._Element]:
    """Carry the source MathML past Pandoc's lossy MathML-to-TeX conversion."""
    formulas = []
    for index, node in enumerate(document.xpath("//math[not(ancestor::math)]")):
        node.set("xmlns", _MATHML_NS)
        # HTML lowercases MathML's one mixed-case attribute.
        for element in node.iter():
            if "definitionurl" in element.attrib:
                definition_url = element.attrib.pop("definitionurl")
                element.set("definitionURL", definition_url)
        xml = etree.tostring(node, encoding="utf-8", with_tail=False)
        formulas.append(etree.fromstring(xml))

        placeholder = html.Element("span", {_MATH_MARKER: str(index)})
        if anchor := node.get("id"):
            placeholder.set("id", anchor)
        # Pandoc copies heading inlines into the TOC. Give those copies a text
        # label so they don't add a second occurrence of the formula.
        text = node.xpath(".//text()[not(ancestor::annotation or ancestor::annotation-xml)]")
        placeholder.text = " ".join("".join(text).split()) or node.get("alttext") or "Math"
        placeholder.tail = node.tail
        node.getparent().replace(node, placeholder)
    return formulas


def _write_xhtml(tree: etree._ElementTree, path: Path) -> None:
    # The shared annotation stripper expects paired <annotation> tags. An
    # explicit prefix keeps similarly named annotation-xml elements intact.
    xml = etree.tostring(tree, encoding="utf-8", xml_declaration=True)
    xml = re.sub(rb"(<annotation(?=[\s/>])[^>]*?)/>", rb"\1></annotation>", xml)
    xml = re.sub(
        rb"<annotation-xml(?=[\s/>])",
        f'<mml:annotation-xml xmlns:mml="{_MATHML_NS}"'.encode(),
        xml,
    )
    xml = xml.replace(b"</annotation-xml>", b"</mml:annotation-xml>")
    path.write_bytes(xml)


def _restore_math_and_register_bibliography(
    epub_dir: Path, formulas: list[etree._Element],
) -> tuple[int, int]:
    opf_path = next(epub_dir.rglob("*.opf"))
    package = etree.parse(opf_path)
    manifest = package.findall("opf:manifest/opf:item", _OPF_NS)
    spine = package.findall("opf:spine/opf:itemref", _OPF_NS)
    spine_by_id = {item.get("idref"): item for item in spine}

    restored = Counter()
    image_count = chapters = bibliography_count = 0
    for item in manifest:
        if item.get("media-type") != "application/xhtml+xml":
            continue
        path = opf_path.parent / unquote(item.get("href"))
        tree = etree.parse(path)
        item_id = item.get("id")
        in_spine = item_id in spine_by_id
        markers = tree.xpath(f"//*[@{_MATH_MARKER}]")
        for marker in markers:
            index = int(marker.attrib.pop(_MATH_MARKER))
            if in_spine:
                formula = deepcopy(formulas[index])
                formula.tail = marker.tail
                marker.getparent().replace(marker, formula)
                restored[index] += 1
            else:
                marker.attrib.pop("id", None)

        bibliographies = tree.xpath(f"//*[@{_BIBLIOGRAPHY_MARKER}]")
        for heading in bibliographies:
            del heading.attrib[_BIBLIOGRAPHY_MARKER]
        if bibliographies and in_spine:
            bibliography_count += 1
            item.set("id", "references")
            spine_by_id[item_id].set("idref", "references")

        if in_spine:
            chapters += 1
            image_count += sum(1 for _ in tree.iter(f"{{{_XHTML_NS}}}img"))
        if tree.find(f".//{{{_MATHML_NS}}}math") is not None:
            properties = item.get("properties", "").split()
            if "mathml" not in properties:
                item.set("properties", " ".join([*properties, "mathml"]))
        if markers or bibliographies:
            _write_xhtml(tree, path)

    if bibliography_count > 1:
        sys.exit("error: expected one bibliography section, found several")
    package.write(opf_path, encoding="utf-8", xml_declaration=True)
    if any(restored[index] != 1 for index in range(len(formulas))):
        sys.exit(
            f"error: MathML count mismatch while restoring formulas "
            f"(prepared placeholders: {len(formulas)}, restored: {restored.total()})"
        )
    return chapters, image_count


def _convert_prepared(prep: PrepResult, run_dir: Path, epub_path: Path) -> None:
    # Keep the prepared HTML intact for debugging and resolve images relative to it.
    document = html.parse(prep.html_path, parser=html.HTMLParser(encoding="utf-8"))
    _expose_headings(document)
    formulas = _mask_math(document)
    pandoc_input = run_dir / "pandoc.html"
    document.write(pandoc_input, method="html", encoding="utf-8")
    raw_epub = run_dir / "raw.epub"
    command = [
        "pandoc", str(pandoc_input), "--from=html", "--to=epub3",
        "--split-level=2", "--epub-title-page=false", "--mathml",
        f"--metadata=title:{prep.title}",
        f"--metadata=lang:{document.getroot().get('lang', 'en')}",
        *[f"--metadata=author:{author}" for author in prep.authors],
        "-o", str(raw_epub),
    ]
    result = subprocess.run(command, cwd=prep.html_path.parent, capture_output=True, text=True)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode:
        sys.exit(f"error: pandoc exited with status {result.returncode}")

    epub_dir = run_dir / "epub"
    with zipfile.ZipFile(raw_epub) as archive:
        archive.extractall(epub_dir)
    chapters, images = _restore_math_and_register_bibliography(epub_dir, formulas)
    removed = _strip_annotations(epub_dir)
    _validate_xml(epub_dir)
    expected = prep.stats["math_out"]
    math_count = sum(
        1
        for path in epub_dir.rglob("*.xhtml")
        for _ in etree.parse(path).iter(f"{{{_MATHML_NS}}}math")
    )
    if math_count != expected:
        sys.exit(f"error: MathML count mismatch (prepared: {expected}, EPUB: {math_count})")

    # Stage beside the destination so replacing an older EPUB is atomic.
    epub_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".arxiv-epub-", dir=epub_path.parent) as publish_dir:
        staged = Path(publish_dir) / epub_path.name
        _repackage_epub(epub_dir, staged)
        os.replace(staged, epub_path)

    print(
        f"EPUB: {chapters} spine documents, MathML {expected} prepared / {math_count} EPUB, "
        f"{images} images, {prep.stats['boxes_unwrapped']} text boxes, "
        f"{removed} annotations removed"
    )
    print(f"done -> {epub_path}")


def convert(
    source: str,
    epub_path: Path,
    work_dir: Path | None = None,
    keep_work: bool = False,
) -> Path:
    """Prepare an arXiv source, convert it, and return the published EPUB path."""
    _check_pandoc()
    epub_path = epub_path.resolve()
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        work_dir = work_dir.resolve()
    if keep_work:
        run_dir = Path(tempfile.mkdtemp(prefix="arxiv-epub-", dir=work_dir))
        print(f"Keeping work directory at {run_dir}", flush=True)
        _convert_prepared(prepare(source, run_dir), run_dir, epub_path)
    else:
        with tempfile.TemporaryDirectory(prefix="arxiv-epub-", dir=work_dir) as temp_dir:
            run_dir = Path(temp_dir)
            _convert_prepared(prepare(source, run_dir), run_dir, epub_path)
    return epub_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert arXiv HTML to a translation-ready EPUB3.")
    parser.add_argument("source", help="arXiv ID, abs/html/pdf URL, or a local HTML file")
    parser.add_argument("-o", "--output", type=Path, help="EPUB path (default: input/<name>.epub)")
    parser.add_argument("--work-dir", type=Path, help="parent for the per-run work directory")
    parser.add_argument("--keep-work", action="store_true", help="keep the per-run work directory")
    args = parser.parse_args(argv)
    convert(args.source, args.output or _default_output(args.source), args.work_dir, args.keep_work)


if __name__ == "__main__":
    main()
