"""append-block appends a block's "translation" even when it is the block itself.

Seen on the Abbreviations page of *Fundamentals of Active Inference*: the
abbreviation column is its own `<p>`, the model returns it unchanged, and the
book reads "1D 1D / 2D 2D / AcT AcT".
"""

import zipfile

import translate_book as tb


def write(path, html):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("OEBPS/a.xhtml", html)


def read(path):
    with zipfile.ZipFile(path) as z:
        assert z.namelist()[0] == "mimetype"
        return z.read("OEBPS/a.xhtml").decode()


SRC = (
    '<div class="n"><p class="k">1D</p></div><p class="r">One-dimensional</p>'
    "<p>Same.</p><p>Same.</p>"  # the source itself repeats this one
)
OUT = (
    '<div class="n"><p class="k">1D</p><p class="k">1D</p></div>'
    '<p class="r">One-dimensional</p><p class="r">一维</p>'
    "<p>Same.</p><p>Same.</p>"
)


def test_identical_copy_dropped_source_repeats_kept(tmp_path):
    write(tmp_path / "src.epub", SRC)
    write(tmp_path / "out.epub", OUT)
    assert tb.drop_identical_copies(tmp_path / "out.epub", tmp_path / "src.epub") == 1
    out = read(tmp_path / "out.epub")
    assert out.count('<p class="k">1D</p>') == 1
    assert '<p class="r">一维</p>' in out
    assert out.count("<p>Same.</p>") == 2


def test_nothing_to_drop_leaves_archive_alone(tmp_path):
    write(tmp_path / "src.epub", SRC)
    write(tmp_path / "out.epub", SRC)
    before = (tmp_path / "out.epub").read_bytes()
    assert tb.drop_identical_copies(tmp_path / "out.epub", tmp_path / "src.epub") == 0
    assert (tmp_path / "out.epub").read_bytes() == before
