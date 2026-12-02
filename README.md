## EPUB bilingual converter

This project wraps `epub-translator` with `uv` and environment-based OpenAI-compatible API settings.
For books and papers that need conversion first, see [arXiv HTML to EPUB](#arxiv-papers-html--epub-no-ocr)
or [PDF to EPUB](#pdf-to-epub-math-aware).

### Setup

```bash
cp .env.example .env
```

Edit `.env`:

```bash
EPUB_TRANSLATOR_API_KEY=your transit/proxy key
EPUB_TRANSLATOR_BASE_URL=https://your-proxy.example.com/v1
EPUB_TRANSLATOR_MODEL=the-model-name-supported-by-your-proxy
```

Then patch the dependencies (see [Local dependency patches](#local-dependency-patches) —
this is required, and required again after every `uv sync`):

```bash
uv run python apply_patches.py
```

The tests cover the pure text passes (the markdown repair in `pdf_to_epub.py`,
the bilingual layout pass `fix_layout.py`), and need no GPU:

```bash
uv run pytest
```

### Local dependency patches

`epub-translator` ships two bugs that are fatal for a book-length run, plus one
behaviour this project does not want; all three are fixed in `patches/*.patch` rather
than upstream:

* **`<|endoftext|>` kills the process.** A book *about* language models quotes
  `<|endoftext|>`, `<|fim_prefix|>` and friends as ordinary prose. `tiktoken` refuses to
  encode those and raises `ValueError: Encountered text corresponding to disallowed
  special token`, which takes down the whole run — measured at 60% through *Hands-On
  Large Language Models*, with no way to resume past it. The patches pass
  `disallowed_special=()` at all five call sites (`xml_translator/score.py` ×3,
  `hill_climbing.py`, `validation.py`), so the markers count as the plain text they are.
  Fixing only `score.py` just moves the crash to `hill_climbing.py`.
* **429 / 500 / 529 were not retried.** `EPUB_TRANSLATOR_RETRY_TIMES` only ever applied
  to 502/503/504, so a rate limit ended the run. The patch adds 429, 500 and 529 (and
  keeps the 520–527 Cloudflare range). 402 "insufficient balance" and the 4xx credential
  errors still fail on the first response — retrying those only delays the error you
  have to act on.
* **The reader's outline came back bilingual.** Every entry in the sidebar TOC turned
  into source-plus-translation crammed onto one line — `Cover 封面`, `Chapter One:
  Before the Book 第一章：书成之前` — which is unreadable at sidebar width and is not
  what a bilingual build is for. Suspiciously, `toc.ncx` of the same book stayed clean
  English: `epub/toc.py` is a translation channel of its own (`read_toc()` → LLM →
  `write_toc()`), separate from the spine walk, and `_find_toc_path()` picks *exactly
  one* file per book — the nav document for EPUB3, the NCX for EPUB2. So an EPUB3 book
  gets its nav translated and its NCX left alone, and an EPUB2 book the reverse.
  This one cannot be fixed in our own code: the nav document lives only in the OPF
  manifest as `properties="nav"` and is not in the spine, so `front_matter.py` and
  `exclude_spine_ids` — which both walk the spine — never see it, and the library
  exposes no switch. The patch makes `read_toc()` return an empty TOC list, which closes
  the channel at its source: `translate()` then gives the TOC no progress weight, emits
  no TOC task (no tokens spent on it) and never calls `write_toc`. Nav and NCX are
  copied through byte for byte — still in the manifest, still `properties="nav"`, every
  link still resolving, just not translated. Verified end to end on both branches: an
  EPUB3 slice (nav + NCX) and an EPUB2 slice (NCX only), each with the two TOC files
  SHA-identical to the source, zero dangling TOC links, and the chapter text translated
  as usual.

`uv sync` restores the pristine wheel and silently drops all three, so run this after
every sync:

```bash
uv run python apply_patches.py           # idempotent; safe to run any time
uv run python apply_patches.py --check   # exit 1 if anything is unpatched
```

It refuses to run outside the project virtualenv, and if a patch no longer fits (because
the dependency was upgraded) it says so and exits non-zero instead of leaving a
half-patched environment. Regenerate the patch against the new version before starting a
book.

Do not hand-edit files under `.venv/` instead: `uv` installs packages by *hardlinking*
out of `~/.cache/uv/archive-v0/`, so an in-place edit also rewrites the shared uv cache
and every other project on the machine inherits it. `apply_patches.py` always writes a
new file and `os.replace`s it, which breaks the hardlink and leaves the cache clean.

### DeepSeek

DeepSeek speaks plain OpenAI chat-completions, so there is no DeepSeek provider — keep
`EPUB_TRANSLATOR_PROVIDER=openai` and change three lines in `.env`:

```bash
EPUB_TRANSLATOR_PROVIDER=openai
EPUB_TRANSLATOR_API_KEY=sk-your-deepseek-key
EPUB_TRANSLATOR_BASE_URL=https://api.deepseek.com/v1
EPUB_TRANSLATOR_MODEL=deepseek-v4-flash
EPUB_TRANSLATOR_EXTRA_BODY='{"thinking": {"type": "disabled"}}'
```

* **The `/v1` in `BASE_URL` is not optional.** The two stages build the URL differently:
  the translation stage hands the value to the openai SDK, which appends
  `/chat/completions` verbatim, while `glossary.py` adds a `/v1` itself when the base
  lacks one. Drop the `/v1` and the two stages talk to two different paths, one of which
  404s.
* **`deepseek-v4-flash`** is the sensible default; `deepseek-v4-pro` is the stronger,
  pricier one. `deepseek-chat` and `deepseek-reasoner` are retired.
* **Thinking mode is on by default**, and it is pure overhead here. Measured on one real
  translation request: default = 291 reasoning tokens / 321 completion tokens / 3.4s,
  versus 0 / 27 / 1.1s with thinking disabled — same translation quality for this job.
  The reasoning text never reaches the translation either way (the library streams and
  reads only `delta.content`), so it is cost and latency for nothing.
  `EPUB_TRANSLATOR_EXTRA_BODY` turns it off.
* **Concurrency 16** is fine against `api.deepseek.com` directly; drop to 4–8 if 429s
  start showing up.

**Quoting `EPUB_TRANSLATOR_EXTRA_BODY` in `.env`** — python-dotenv, as tested:

| form | result |
|---|---|
| `EXTRA_BODY='{"thinking": {"type": "disabled"}}'` | works — **use this** |
| `EXTRA_BODY={"thinking":{"type":"disabled"}}` | works (bare is fine) |
| either of the above with a trailing `# comment` | works |
| `EXTRA_BODY="{"thinking": {"type": "disabled"}}"` | **breaks** — dotenv reports "could not parse statement", drops the variable, and the run proceeds with thinking still on |

Count the braces: the value needs two closing ones. A truncated value fails at startup
with a message naming the variable and quoting the value back, before any request is
sent — it never wastes a run.

`EPUB_TRANSLATOR_EXTRA_BODY` is a general escape hatch, not a DeepSeek feature: whatever
JSON object you put there is merged into every chat-completions request body, in both
the glossary and the translation stage. Unset or empty, the request body is exactly what
it was before. Malformed JSON fails at startup with the offending value quoted back at
you, not a traceback. The `claude-code` and `anthropic` backends do not build an
OpenAI-style body and print a warning if it is set.

### Alternative engine: the local Claude Code CLI

Instead of an HTTP API you can drive the `claude` CLI that is already installed and
logged in on this machine. No API key, no base URL:

```bash
EPUB_TRANSLATOR_PROVIDER=claude-code
EPUB_TRANSLATOR_CLAUDE_CODE_MODEL=sonnet   # or opus / haiku / a full model name
```

Every translation request becomes one `claude -p` subprocess, started in an empty
temporary directory with `--safe-mode --tools "" --max-turns 1`, so the agent has no
tools, no MCP servers, no skills and no CLAUDE.md. It is *not* a plain translation
model, though, and it is worth knowing why before you point it at a book:

* **The harness still injects its own preamble.** Even with `--safe-mode` and
  `--system-prompt-file`, roughly 160 tokens go in ahead of your system prompt —
  measured: a one-character system prompt plus a one-character user turn still reports
  163 input tokens, and asking the model to echo them back returns the product identity,
  today's date and **the logged-in user's e-mail address**. Treat every request as
  attributable, not anonymous.
* **It keeps its chat reflexes.** Handed a bare short input such as `Part II` or
  `Preface`, it answers "I notice you haven't included the source text to translate…"
  about a third of the time. `claude_code_llm.py` therefore hardens the translation
  system prompt and labels the user turn, and validates every response before returning
  it, so a chat-style non-answer is retried instead of being written into `.cache`
  forever.

Requests go through the same on-disk cache, so a crashed run resumes. Ctrl-C is safe:
SIGINT/SIGTERM kill every live `claude` process group and remove its temp directory
before exiting. Measured on this machine: ~4s per short request, and 8 concurrent
requests also finish in ~4s total; each process is ~290MB resident, so cap them with
`EPUB_TRANSLATOR_CLAUDE_CODE_MAX_CONCURRENCY` on a small machine. See `.env.example`
for the timeout/retry knobs.

### Convert

Put EPUB files in `input/`, then run:

```bash
uv run python main.py input/book.epub
```

The default output is:

```text
output/book.zh-bilingual.epub
```

Useful options:

```bash
uv run python main.py input/book.epub --concurrency 1
uv run python main.py input/book.epub --submit append-text
uv run python main.py input/book.epub --submit replace
uv run python main.py input/book.epub --language ja
uv run python main.py input/book.epub -o output/custom.epub
```

`append-block` is the default bilingual mode. It keeps the original text and adds translated blocks after it.

## One-command translation (YAML + progress bar)

For translating a whole book, use the YAML-driven runner instead of long CLI flags.
It builds a book-level glossary, skips chapters you don't want (endnotes, index),
shows a live progress bar, and is resumable.

`translate_book.yaml` in the repo root is a **template** — don't edit it directly.
Keep one config file per book under `configs/` and load the one you want:

```bash
cp translate_book.yaml configs/my-book.yaml      # one-time per book
# edit configs/my-book.yaml to point at your EPUB
uv run python translate_book.py configs/my-book.yaml
uv run python polish_cjk.py output/my-book.zh-bilingual.epub out.epub   # see below
```

For a Chinese target in `append-block` mode the runner ends with the
[bilingual layout pass](#bilingual-layout-pass-fix_layoutpy), so its output
already has list items and footnotes in one piece.

**For a Chinese target, `translate_book.py` is not the last step.** Publisher
stylesheets set a Latin-only `font-family` (Verdana, Arial), so every Han
character falls back to whatever font the reading app happens to pick — the
translation renders lighter and larger than the surrounding English, at a line
height meant for Latin. Run `polish_cjk.py` afterwards; see
[CJK typography pass](#cjk-typography-pass-polish_cjkpy).

Running `translate_book.py` with no argument falls back to the root template.
A book config points at the source EPUB and tunes glossary/exclusions/style:

```yaml
source: "output/My Book.epub"
concurrency: 16            # 16 is fast and not rate-limited in practice
glossary:
  enabled: true
  auto_generate: true     # extract + resolve a glossary from the book on first run
  min_freq: 2
skip_front_matter: true   # auto-skip cover/title/copyright/dedication/toc/preface/part pages
exclude_spine_ids: []     # extra spine ids to skip (e.g. endnotes, index); [] = none
user_prompt: |            # appended to the system prompt — domain/style hints
  这是一本机器人学技术书，术语统一、公式与代码原文保留。
```

### 前置页面默认不翻译

翻译从正文第一章开始。封面、赞誉/题献页、书名页、版权页、目录、前言，以及只有一行标题的
Part 分隔页，`front_matter.py` 会自动识别并跳过——它们照旧原样留在成品的阅读顺序里，只是不译。

识别分层，从权威到启发式：nav `landmarks` → OPF `<guide>` → 文档自己的 `epub:type`
（`epub:type="toc"` 和 DPUB-ARIA 的 `role="doc-toc"` 一视同仁）→ spine id/文件名 → 体量。
"正文从哪开始"的指针（`landmarks bodymatter`、`guide type="text"`）只在它没指向一个本身就是
前置页面的文档时才采信——实测 O'Reilly 把 `type="text"` 指到书名页、企鹅兰登把 `bodymatter`
指到题献页，照单全收就会漏排一半前置页。安全上宁可漏排不可错排：泛泛的
`epub:type="frontmatter"` 单独不足以排除（Reentry 的 7000 字 Prologue 就挂着这个标），
文件名匹配对长文档不生效，前置页面只能是 spine 的连续前缀。

**目录页一律不翻译**，且不受"连续前缀"的限制：无论它排在 spine 的哪个位置（Calibre 和企鹅兰登
都会把 inline 目录塞在正文起点之后），只要判定为目录就跳过。判定不看别人怎么标，只看文档本身
像不像目录——**短**（≤ 6000 字符）**且链接密集**（链接文字占比 ≥ 0.30）。两个条件缺一不可：
Reentry 的 OPF 把 `<reference type="toc">` 指到了 7000 字的叙事 Prologue，O'Reilly 的正文章节
因为交叉引用多，链接占比高达 0.47–0.58，只靠其中一个条件就会把正文当目录扔掉。

每本书跑之前都会把 9 行/26 行的判定表打印出来（每个文档：排还是留、依据哪一层），误判一眼可见。
误判时用 `front_matter_keep_ids: [该文档的 spine id]` 强制翻译它，或 `skip_front_matter: false`
整个关掉。单独审计一本书：

```bash
uv run python front_matter.py "input/My Book.epub"
```

Every term/name in the glossary is rendered consistently across the whole book.
The run caches per book under `.cache/<book>`, so an interrupted run resumes where
it left off. Generate or inspect a glossary on its own with:

```bash
uv run python glossary.py "input/My Book.epub" --min-freq 2
```

## Agent translation: parallel codex jobs instead of an API

`translate_book.py` sends every paragraph to an API model. `agent_translate.py`
is the alternative that calls no API: it cuts the book into chunks, and one
agent session per chunk translates it and writes a JSONL file. Use it when you
want a stronger model than the API offers and don't want to pay per token.
The usage comes out of a Codex subscription instead, through the
`codex-dispatch` MCP server (model `sol`, i.e. gpt-6.2-sol). The price is that
you lose the library's per-paragraph validation and retries; `check` is the
safety net, and chunks it rejects go back to an agent for a redo.

The pipeline masks math, code, tables and inline images exactly like `translate_book.py`, so
the translators see `MATHPLACEHOLDER0345X`-style sentinels, never LaTeX. It
ends in the same restore and [layout pass](#bilingual-layout-pass-fix_layoutpy),
and the result is an `append-block` bilingual EPUB.

```bash
# 1. Mask the book and cut it into chunks (run dir is created if missing).
uv run python agent_translate.py prepare input/book.epub runs/book
#    --chunk-words 2000 (default) sets the target chunk size;
#    --exclude references ... lists spine ids to leave untranslated.

# 2. One agent reads the whole book and writes glossary.tsv + style.md (any dir you like).
# 3. Submit one translator job per chunk, all at once (brief below).

# 4. Validate. Chunks with errors go back to a translator; warnings are advisory.
uv run python agent_translate.py check runs/book --all     # or: check runs/book 07

# 5. Fill the translations back into the EPUB.
uv run python agent_translate.py assemble runs/book output/book.zh-bilingual.epub

# 6. Same CJK typography pass as every other route.
uv run python polish_cjk.py output/book.zh-bilingual.epub out.epub
```

Step 2 is a single agent job: it reads the whole book (the chunks and their
`context.txt` files) and writes `glossary.tsv` (columns `english`, `chinese`,
`freq`, `confidence`, `alternatives`, `note`, `context`) and `style.md`, so that 28 parallel translators agree on terminology.
Step 3 uses the translator brief template
[`templates/agent_translate_brief.md`](templates/agent_translate_brief.md):
fill in its placeholders (`{{BOOK_TITLE}}`, `{{RUN_DIR}}`, `{{AUDIENCE}}`, ...),
save it next to the run, and submit one job per chunk whose only instruction is
"translate chunk NN following the brief". The brief tells each translator to
run `check` on its own chunk before it finishes.

### Run directory and data format

`prepare` writes everything under the run dir:

| Path | Content |
|---|---|
| `masked.epub`, `mappings.json` | the masked book and the placeholder table that `assemble` restores from |
| `manifest.json` | chunk list: number, spine document, ID range, block and word counts |
| `chunks/NN.jsonl` | source, one `{"id": "...", "html": "..."}` per block, in document order |
| `chunks/NN.context.txt` | plain text of the whole chapter around the chunk, for reference only |
| `out/NN.jsonl` | the translator's output, one `{"id": "...", "zh": "..."}` per source row |

Chunks break at `h2`/`h3` boundaries, so a chunk is one or a few whole sections
of about 1200 to 2800 words. A block is one paragraph, heading, list item or
caption. Inline markup is compacted into short pseudo-tags the translator
must keep around the corresponding Chinese: `<i>` (italic, emphasis), `<b>`,
`<a n="3">` (links; the number lets `assemble` match each tag to the
original element and restore its attributes such as `href`), `<sup>`, `<sub>`, `<code>`, `<br/>` and a few more. Formulas, code and
images are the sentinel strings and must survive verbatim; they may move to
fit Chinese word order. Blocks that are half a sentence cut by a display
formula stay separate blocks, so the translation is a half sentence too.

`check` errors (exit code 1): bad JSON, IDs missing from or extra to the source,
a blank translation, a translation without Han characters, an invalid XML
fragment, or a sentinel or pseudo-tag multiset that differs from the source.
Warnings (exit code 0): unchanged text, a long English passage, and an unusual
length ratio. `assemble` then reports how many blocks it filled and which
IDs are missing.

### Terminology policy

When unsure, keep the English. A reader who can read the English term prefers
it to a doubtful translation, so the brief tells translators not to force a
translation and not to add a Chinese gloss in brackets. Every glossary entry
whose confidence is not `high` stays English, and terms absent from the
glossary are translated only if a standard, unambiguous Chinese rendering
exists. Decisions the user makes after reading the glossary (for example "keep
`score` in English", "use the common Chinese names for Markov, Bayes and
Jacobian terms") go into the brief's "decisions" section, which overrides the
glossary and the style guide.

### A measured run

arXiv 2605.29713v2, *The Little Book of Generative AI Foundations*, about
52,000 words (see [arXiv HTML to EPUB](#arxiv-papers-html--epub-no-ocr)):

- `prepare` cut it into 28 chunks and 2066 blocks, 1200 to 2800 words each.
- All 28 jobs were submitted at once. The last one finished 7.5 minutes after
  submission; a single chunk took 1 to 7.5 minutes. No 429 appears in the logs.
- `check --all`: 0 errors and 89 warnings, every one of them the length-ratio
  warning for Chinese that came out shorter than the English.
- `assemble`: 0 missing blocks; all 2189 formulas restored (3426 occurrences in
  the finished book, because translations repeat inline formulas); all 28 text
  boxes carry a translation; no duplicate IDs.
- Each chunk's session used about 0.9 to 1.2 M tokens, mostly cached input. The
  whole book cost about 2 % of the weekly Codex allowance (prolite plan, weekly
  window).

### Concurrency

`codex-dispatch` itself does not cap how many jobs run at once. OpenAI's
documentation gives no concurrency limit either; it says Pro has no 5-hour
window and a weekly allowance instead. In a test, 20 minimal jobs submitted
together all succeeded with no 429. In practice, submit every chunk together
and watch the weekly allowance rather than the job count.

### Gotchas

- Don't `uv run` in a fresh git worktree: it builds the whole torch/vllm
  environment from scratch. Call the main checkout's `.venv/bin/python`
  directly; the brief's `check` command does the same.
- Inside the codex sandbox the shared `.git` of a worktree is read-only. If an
  agent changes code, have it hand back a `git bundle` and fetch from that
  instead of committing in place. Translator jobs only write `out/NN.jsonl`
  and don't hit this.

## arXiv papers: HTML → EPUB (no OCR)

Use this route when arXiv offers an HTML version of the paper or book. arXiv
generates that HTML from the authors' TeX with LaTeXML, so the converter starts
with structured text and MathML. It skips OCR and runs without a local TeX
build. For a PDF with no HTML version, use the [PDF converter](#pdf-to-epub-math-aware).

With `pandoc` on PATH, convert the pinned revision of *The Little Book of
Generative AI Foundations*, then pass the resulting EPUB into the translator.

```bash
uv run python arxiv_html_to_epub.py 2605.29713v2      # -> input/2605.29713v2.epub
uv run python translate_book.py configs/genai-foundations-2605.29713.yaml
```

For another paper, set `source` in its config under `configs/` to the new EPUB.

The converter accepts an arXiv ID, an arXiv abstract, HTML or PDF URL, or a
local `.html` file. It uses the HTML edition even when given a PDF URL. A local
file's relative assets are resolved alongside it. By default the EPUB goes in
`input/` and takes its name from the ID (including the version when supplied)
or the local file stem. Use `-o` to set a different output path, `--work-dir`
to place the run's working directory under a specific parent, and
`--keep-work` to retain the intermediate files.

Direct Pandoc conversion of arXiv `2605.29713v2` dropped 53 inline SVGs,
taking 343 formulas and boxed prose with them. The preparation step removes
the arXiv page chrome, copies linked illustrations into local assets, and
unwraps LaTeXML's SVG-backed `tcolorbox` titles, paragraphs, lists and MathML
so they reach the translator as ordinary content. A headless browser renders
TikZ diagrams as PNGs. Their labels and formulas become part of the pixels
and stay in the original language. Captions remain text.

On `2605.29713v2` the 53 inline SVGs sort into 28 text boxes (the source's
28 `tcolorbox`es, 230 formulas, all kept as MathML), 14 diagrams (its 14
`tikzpicture`s, 113 formulas, now pixels) and 11 text-free decorations. The
prepared HTML holds 2189 of the page's 2310 MathML elements: the 113 drawn
into diagrams and 8 in the site's table of contents, which only repeats
headings. The boxes' hard-coded text colours (3026 `mathcolor="#000000"`,
plus white title text meant for a coloured title bar that no longer exists)
are dropped, so the boxed formulas stay visible in a reader's dark mode.
The whole conversion takes about a minute, most of it downloads.

Book chapters, prefaces and appendices, or a paper's top-level (`h2`)
sections, get separate EPUB documents. The bibliography stays in its own
spine entry with idref `references`, which the example YAML excludes from
translation. The converter carries the source MathML through Pandoc's layout
pass so matrices, alignment and equation anchors survive. It strips
annotations that can cause readers to show formulas twice and checks that
the EPUB contains the same number of MathML elements as the prepared HTML.
Formulas already rasterized into diagrams are outside this count.

## PDF to EPUB (math-aware)

Have a PDF instead of an EPUB? Convert it first, then feed the EPUB into the
translator above. Layout, text and formula recognition run through
**PaddleOCR-VL 1.6** against a local vLLM inference server, and `pandoc` turns
the result into a clean, math-correct EPUB. The script starts the server, waits
for it, and kills it when the conversion is done, so there is nothing to leave
running:

```bash
uv run python pdf_to_epub.py input/book.pdf                    # -> output/book.epub
uv run python pdf_to_epub.py input/paper.pdf --split-references
uv run python pdf_to_epub.py input/book.pdf --server-url http://localhost:8118/v1
```

Converting several PDFs in a row? Start one server by hand (command below) and
pass `--server-url`, so the ~30 s of model loading is paid once. With
`--server-url` the script never starts or stops anything: if nothing answers at
that endpoint it says so and exits.

Add `--split-references` for papers. It moves the References/Bibliography
section into its own `references.xhtml` and registers it in the OPF manifest and
spine with idref `references`. An academic PDF converts to a single-document
EPUB (the whole paper as one `ch001.xhtml`), so without the split there is no
spine id for the translator's `exclude_spine_ids` to name; with it the
bibliography stays in the book and out of translation (`translate_book.yaml`
already excludes `references`). A size check keeps everything in place if the
heading was mis-detected, so it cannot empty the body. Headings recognised:
References / Bibliography / 参考文献, case-insensitive, leading numbering
ignored. `--strip-references` is kept as an alias.

Requirements: `pandoc` on PATH (`sudo apt install pandoc`) and an NVIDIA GPU.
PaddleOCR-VL's models (~2 GB) download once into `~/.paddlex/official_models`
and are reused. `_run_paddle` launches the OCR client with every `*_PROXY`
variable stripped from its environment, since the vLLM server it talks to is
always on localhost and httpx otherwise raises at client construction on an
unsupported scheme such as `socks://`.

### Installing the OCR engine

`uv sync` is the whole install — the engine shares the project venv:

```bash
uv sync
uv run python apply_patches.py    # required again after every sync
```

Three things in `pyproject.toml` make that possible, and none of them is
obvious:

* `paddlepaddle-gpu` exists only on Paddle's own index, declared as an
  `explicit` uv index so nothing else is resolved against it. The `cu130` index
  carries nightlies only, so we take the `cu126` stable wheel; it runs fine
  against a CUDA 13.0 driver.
* That wheel pins the CUDA 12.6 runtime wheels while `torch==2.8.0` pins 12.8,
  so uv refuses the pair outright. `tool.uv.override-dependencies` forces the
  12.8 set on both. That is not a guess: installing the two with `pip` one after
  the other silently overwrote 12.6 with 12.8, and that is the state
  PaddleOCR-VL has been running on all along. Bumping `torch` means re-reading
  its pins and updating that list.
* `flash-attn` comes from a prebuilt wheel URL (torch 2.8 / cp312 /
  cxx11abiTRUE); building it from the sdist takes hours. It is not optional even
  though vLLM ships its own kernels: paddlex's
  `is_genai_engine_plugin_available` requires it on a CUDA box, and without it
  the `genai_server` subcommand is not registered at all. The wheel's filename
  version carries a local tag its own metadata does not, so uv considers the
  installed copy stale and hardlinks it back on every `uv run` — one line of
  noise per command, and nothing a version specifier can prevent.

`paddleocr install_genai_server_deps vllm` is the documented way to install the
serving backend and it does not work in a uv venv: it shells out to
`python -m pip`, which is not there. The dependency list in `pyproject.toml` is
what `paddlex.utils.deps.get_genai_dep_specs("vllm-server")` returns.

### The inference server and its VRAM budget

The server holds most of the card while it is up, so only one runs at a time.
Start one by hand like this (the `--backend_config` is what `pdf_to_epub.py`
writes for itself, plus a memory budget):

```bash
uv run paddleocr genai_server --model_name PaddleOCR-VL-1.6-0.9B \
    --backend vllm --port 8118 --backend_config vllm_12gb.yaml
```

`vllm_12gb.yaml` holds only the knobs that are fixed. paddlex's own default of
`max_num_batched_tokens=131072` does not fit a 12 GB card at all: the encoder
cache alone leaves the KV cache at -0.36 GiB and the engine exits with "No
available memory for the cache blocks". 16384 fits a page image with room to
spare and still gives a 280k-token KV cache.

`gpu-memory-utilization` is deliberately **not** in that file. vLLM reads it as
a fraction of *total* VRAM and refuses to start unless that much is *free*
(`v1/worker/gpu_worker.py`), so any fixed value is wrong as soon as the
desktop's own usage moves — the 0.62 this repo used to ship dies with a browser
open. `pdf_to_epub.py` reads free VRAM from `nvidia-smi`, holds back 4.5 GB for
the OCR client, and rounds what is left down to a multiple of 0.05. Below 0.35
it refuses to start instead of launching something that will die during
profiling.

**The 4.5 GB reserve is a measurement, and page size is what it measures.** The
client holds PaddleOCR-VL's layout detector, paddle's allocator and the page
bitmaps, so a bigger page costs more; the reserve used to be 3 GB, taken from
this repo's small US-letter test pages. A4 does not fit in that. On the 92-page
A4 paper the computed budget came out at 0.60 and the client died with `Cannot
allocate 366.210938MB memory on GPU 0, 11.332764GB memory has been allocated`.

How to measure it again, for a page size not tried here: sample the per-process
figure while a conversion runs, rather than the card total, because the total
cannot tell the client apart from the server.

```bash
while :; do nvidia-smi --query-compute-apps=pid,used_memory \
    --format=csv,noheader; sleep 3; done
```

Two compute processes show up. The vLLM server is the one that starts first and
grows towards its budget; the client is the other one, and on A4 at the engine's
own 200 dpi it sits at **3952 MiB** for the whole run — paddle's allocator does
not give memory back, so the steady state is the peak. 4.5 GB is that plus room
for the desktop to move, and on a 12 GB card it lands on the 0.50 that ran this
paper through end to end.

Measured on an RTX 3060 12 GB with the desktop holding ~1.3 GB. The two short
page sets ran under the old 3 GB reserve, at a computed budget of 0.60; the
paper ran at 0.50, which is what 4.5 GB leaves on this card.

| page set | wall time | peak VRAM |
| --- | --- | --- |
| 3 two-column pages with figures and a BNF grammar (`07-contract-net` p7-9) | 46 s, of which 28 s is the server starting | 9876 MiB |
| 1 page, 3x3 matrix product (`airobotics_p34`) | 40 s, of which 28 s is the server starting | 8889 MiB |
| 92 A4 pages, math throughout, 10 algorithms (arXiv 2608.25512) | 196 s to the finished EPUB, of which 194 s is OCR and 28 s of that the server starting | 11068 MiB: server 5950, client 3952, desktop the rest |

OCR itself is 1.8-4 s per page, the larger figure on short runs where the ~2 s
layout-model load in the client still counts; the rest of each figure above is
the server coming up.

### What the pipeline does, and the gotchas it handles

1. **OCR -> Markdown**, PaddleOCR-VL 1.6 in a subprocess against the server.
2. **Repairs the markdown the engine wrote**, in three ways, each of which cost
   whole pages on the first long paper that went through here (arXiv 2608.25512,
   92 A4 pages).
   * An **unterminated `\[`** is closed at the end of its paragraph. pandoc's
     math parser runs to the next closer wherever that is, so one dropped `\]`
     pulled 6725 characters — prose, a figure and 54 inline formulas — into a
     single unrenderable span. An odd number of `$$` in a paragraph is the same
     fault in the other delimiter.
   * **`$ x $` is tightened to `$x$`.** pandoc's `tex_math_dollars` rejects a
     space just inside the delimiters, and `markdown+raw_tex` then reads the
     command inside as raw inline TeX and drops it from the HTML, so
     `$ \Gamma_n $` reaches the reader as `$ _n $`. The engine pads both sides
     on this paper 1218 times; tightening them took it from 764 `<math>`
     elements to 1974.
   * **Algorithm listings are fenced.** The engine writes one step per markdown
     line with no fence, so markdown joins an 18-line algorithm into one run-on
     sentence and `mask_code` in the translator — which protects only what is
     marked up as code — has nothing to work with. An `Algorithm N Title`
     caption is signal enough to fence the short lines that follow it, blank
     lines dropped, which also rejoins a listing split across a page break;
     with no caption, four fifths of at least four consecutive short lines must
     read as a step. 10 blocks on this paper, no prose caught.
3. **Escapes angle brackets that are text.** The Contract Net paper prints its
   message grammar as `<message> => <header> <addressee> ...`. pandoc passes raw
   HTML through, so the EPUB ends up with an unclosed `<header>` and stops being
   well-formed XHTML. A bare tag the document never closes becomes literal text;
   a void tag is kept but self-closed, because raw `<br>` is not XHTML either.
   PaddleOCR-VL escapes such names itself on some pages and not others, which is
   why this cannot be left to the engine — on `07-contract-net` p7-9 it emitted
   33 of them unescaped.
4. **Resolves image paths.** The engine writes `imgs/<name>` while the images
   land flat in the work directory, so pandoc cannot embed them; we rewrite to
   absolute paths. Both syntaxes are covered: `![](path)` and the
   `<img src="imgs/…">` inside a centring `<div>` that the engine emits for a
   scaled figure.
5. **pandoc `--mathml`** converts the `$…$` LaTeX to MathML. pandoc's matrix
   handling is correct where the OCR engines' own renderers flattened or dropped
   matrices.
6. **Strips `<annotation>` duplicates.** pandoc embeds a raw-LaTeX annotation
   next to each formula; readers without full `<semantics>` support print it as
   body text, doubling every formula.
7. **Parses every XHTML, OPF and NCX** with lxml and with `xml.etree`. The
   translator uses `xml.etree`, which is stricter than most EPUB readers and
   gives up on the first bad document — a run once died at 0% because pandoc had
   written a valueless attribute. A file only `xml.etree` rejects is rewritten
   from the lxml tree; one neither can read aborts the conversion by name,
   rather than shipping an EPUB that breaks translation later.
8. **Repackages** the EPUB with `mimetype` stored first, per spec.

### Known weak spots

* **Hyphenation is rejoined, but not always cleanly.** The engine reassembles
  words the typesetter broke across a line or column, and occasionally leaves
  the tail of one as its own block (`tum.`) or substitutes a similar word
  ("data." for "datum.").
* **Figure captions on magazine layouts** can come out as a heading as well as
  a caption, which then shows up in the generated TOC.
* **Scanned pages** cost about one substitution per 200 words.
* **Code blocks** come through as prose unless they are algorithm listings,
  which step 2 above fences. A book full of listings in another shape still
  needs a hand-check; `mask_code` in the translator only protects what is marked
  up as code.
* **A term the engine thinks it knows is silently corrected.** On 2608.25512 it
  read "coeffect" as "coefficient" 99 times, headings included, while leaving
  125 other occurrences alone — so the paper's central concept reads as a number
  in a third of the places it appears, and a glossary built from that text would
  carry the wrong word into the translation. Nothing in the markdown marks these
  apart from a real coefficient; a `sed` over the output before translating is
  the only fix, and it needs the word list of the particular paper.
* **A display formula whose braces come out unbalanced stays raw LaTeX.** 11 of
  them on that paper, all `\begin{array}` markup from multi-line braced
  equations. pandoc leaves what it cannot parse as text, which is the honest
  outcome, but the reader sees `\left(\begin{array}{c}...` in the body.
* **Theorem and figure captions can become headings**, which puts them in the
  generated TOC alongside the real sections.

### PaddleOCR-VL replaced DeepSeek-OCR on 2026-09-12

`--engine deepseek`, which ran DeepSeek-OCR through `pdf_craft`, is gone, along
with `--ocr-size`, the LaTeX de-escaping step it needed (`pdf_craft` doubled
every command backslash inside math) and its 6.3 GB model cache in `models/`,
which is safe to delete. The numbers that decided it, same page sets, same
machine, one engine at a time on an RTX 3060 12 GB:

| page set | PaddleOCR-VL 1.6 (vLLM) | DeepSeek-OCR (`base`) |
| --- | --- | --- |
| 4 scanned pages (`04-nii-blackboard`) | 15 s — 3.8 s/page, peak 10339 MiB | 97 s — 24.2 s/page, peak 8602 MiB |
| 3 two-column pages (`01-leases`) | 14 s — 4.7 s/page, peak 9937 MiB | 100 s — 33.3 s/page, peak 8602 MiB |
| 3 two-column pages with figures (`07-contract-net`) | 13 s — 4.3 s/page, peak 9941 MiB | 105 s — 35.0 s/page, peak 8606 MiB |
| 1 page, 3x3 matrix product (`airobotics_p34`) | 13 s, peak 9041 MiB | 42 s, peak 8602 MiB |

Quality, both engines' markdown read against the PDFs: PaddleOCR-VL rejoined
hyphenated words where DeepSeek left them broken and inserted a stray period
(`at the most "op- . portune" time`); it kept heading levels consistent where
DeepSeek gave sibling sections different depths in the same paper; over a
200-word sample of scanned text it made 1 substitution against DeepSeek's 6.
Both followed two-column reading order and both reproduced the 3x3 matrix
product in full. Upstream's numbers agree: OmniDocBench v1.5 puts
PaddleOCR-VL-1.5 at 0.075 overall edit distance against DeepSeek-OCR-2 at 0.100,
and the DeepSeek-OCR reachable through `pdf_craft` is the earlier v1.

So the engine that remains is faster and hungrier: 10.3 GB of a 12 GB card at
peak against DeepSeek-OCR's 8.6 GB, and it needs a server where DeepSeek-OCR
needed none. That is the trade the runtime VRAM budget above exists to manage.

### Translating a math EPUB: math is masked automatically

`epub_translator` does **not** pass MathML through cleanly. Internally
(`translation/xml_interrupter.py`) it converts every `<math>` element to LaTeX
via `mathml2latex` (which spams `Unknown Tag appeared!! ... semantics`, because
it can't parse the MathML `<semantics>` wrapper) and hands the LaTeX to the LLM.
The result: inline math comes back as a prefixed `<m:math>` form most readers
won't render, and **display math / matrices leak into the output as literal
`$$...$$` LaTeX text** (sometimes an empty `\begin{array}` — the structure is
lost entirely).

`translate_book.py` fixes this end-to-end with a **mask → translate → restore**
wrapper (`mask_math.py`): before translation every `<math>` element is replaced
with an inert `MATHPLACEHOLDERnnnnX` sentinel the translator/LLM pass through
verbatim; afterwards the original, default-namespaced MathML is substituted
back into every occurrence (append-block duplicates each block, so all copies
are restored). Math never reaches the LLM, so it survives as renderable
`<math xmlns="…MathML">` with subscripts/superscripts/matrices intact.

```bash
uv run python pdf_to_epub.py input/book.pdf -o output/book.epub
uv run python translate_book.py configs/book.yaml     # masking is on by default
```

This is automatic — no post-processing step needed. Set `mask_math: false` in
the YAML config to opt out. `fix_epub_math.py` remains as a fallback repair for
EPUBs produced by the older `main.py` path (it only re-namespaces surviving
`<m:math>` and cannot recover display math that already leaked to LaTeX; the
mask wrapper prevents the leak in the first place).

### Code is never translated

Same trick, applied to source code (`mask_code.py`, on by default). Telling the
LLM "don't translate code" is not a guarantee: one chapter of *Hands-On Large
Language Models* carries 1,366 inline `<code>` elements, and a single slip
renames an identifier inside the Chinese text or collapses the inline markup
when the paragraph is re-assembled. So the model never sees the code:

* every **`<pre>` listing** (including the `<code>` spans nested in it) is
  swapped for an EMPTY `<pre data-codemask="N"></pre>`. Empty means the
  translator never visits it, which is what keeps append-block from emitting
  every listing twice — the block passes through untouched and is restored
  exactly once, in place;
* every **inline `<code>`** becomes a `CODEPLACEHOLDERnnnnnX` sentinel that
  stays inside the sentence, so the prose around it is still translated with
  the code pinned at its original position.

Afterwards the ORIGINAL bytes are put back at every occurrence — entities,
whitespace and syntax-highlight spans included — so the code in the output is
byte-for-byte the code in the source. Round-tripping the reference book without
an LLM (844 elements: 55 `<pre>` blocks + 789 inline `<code>`) reproduces the
source EPUB byte-identically.

Set `mask_code: false` in the YAML config to opt out.

### Tables are never translated

Third masker, same shape (`mask_table.py`, on by default). `table`, `tr`, `td`
and `th` are **not** in the translator's inline-tag set, so every single cell
counts as its own block — and in `append-block` mode a translated copy is
appended after every block. Inside a table that means a translated `<td>` after
each original `<td>`: a 3-column `<thead>` comes back with **6 cells**, the
layout collapses in the reader, and the columns that hold model names, token
counts and years are "translated" for nothing. Even where a cell does hold
prose, interleaving two languages cell by cell across a grid is unreadable.

So a table is kept entirely in the source language: every `<table>` element is
swapped for an EMPTY `<table data-tablemask="N"></table>` (text-free for the
same reason as the `<pre>` placeholder — a sentinel with text would be emitted
twice and duplicate the table), and the original markup is put back verbatim
afterwards. The **caption** normally sits outside the element
(`<h6>Table 3-1. …</h6>`), so it is translated like any other block and the
reader still gets a Chinese description of what the table shows.

Set `mask_table: false` in the YAML config to opt out.

### How the three maskers stack

Masking runs **math → code → table**; restoring runs the reverse,
**table → code → math**. The placeholder alphabets are mutually inert, so the
masking order is free, but whichever masker runs LAST captures the earlier
ones' placeholders inside its own mapping (a `<math>` inside a `<pre>` is
already a math sentinel when the `<pre>` is captured; a `<pre>` inside a table
cell is already a code placeholder when the `<table>` is captured), and those
placeholders only return to the document when that mapping is restored — so the
last masker must be the first restorer (LIFO).

The plumbing all three share — content-file discovery, EPUB repackaging and the
depth-counting element scanner — lives in `mask_common.py`. Round-tripping the
reference book through all three maskers without an LLM (844 `<pre>`/`<code>`
elements + 4 `<table>`s) reproduces every source XHTML document byte-identically.

### Inline images (formula pictures) survive translation

Fourth masker (`mask_img.py`, on by default). Publisher EPUBs often typeset
inline math as tiny `<img>`s inside running text. The translator rebuilds the
translated copy of a block from its text segments and simply drops a text-less
`<img>` — *Fundamentals of Active Inference* lost every one of its ~1000 inline
formula images from the Chinese half ("似然的分类分布由参数化").

Every `<img>` whose block also carries letters is swapped for a text sentinel
`IMGPLACEHOLDER00001X` that travels with the sentence; afterwards every
occurrence is replaced by the original tag, attributes and all. An image alone
in its block (a figure, a display equation, `<img/> (2.3)`) is left alone —
masking it would make the translator duplicate the figure.

Before restoring, each masked paragraph is audited: in the translated copy
(the next sibling with the same tag that holds CJK text) each of its sentinels
must occur exactly once. A sentinel the LLM dropped is re-inserted next to its
neighbour, a duplicate is removed, one that wandered into another paragraph is
moved back; all of it is counted and printed (`LLM repairs: ...`). Masking runs
**after** tables (images inside a table never reach this module) and restoring
runs **first**. Set `mask_img: false` to opt out.

A related clean-up, `drop_identical_copies` (on by default): a block whose
"translation" is the block itself — an abbreviation column `<p>1D</p>`, an
end-of-example `■` — used to be appended verbatim and read as "1D 1D". Such a
byte-identical copy right after its original is removed unless the source
itself has that pair.



## Bilingual layout pass (`fix_layout.py`)

`append-block` writes each translation as a clone of the original block,
attributes and all, inserted right after it. `fix_layout.py` repairs the four
places where that is wrong; `translate_book.py` runs it as its last step, and it
runs standalone on a book translated earlier:

```bash
uv run python fix_layout.py output/book.zh-bilingual.epub output/book.fixed.epub
uv run python fix_layout.py output/book.zh-bilingual.epub --stats   # count only
```

* **Language.** Every translation block sits under `<html xml:lang="en">` and
  so was declared English. It gets `lang="zh"`, plus `xml:lang="zh"` when the
  document uses `xml:lang`.
* **List items.** The translation of an `<li>` was a second `<li>`: an extra
  bullet, and an `<ol>` numbered the translations too. It moves inside the
  original item as `<li>English<div lang="zh">中文</div></li>` — the shape the
  Reading-Partner app's own translator writes.
* **Footnotes.** A note that is itself the leaf block (`<aside
  epub:type="footnote">`) became two notes for one reference, and readers that
  hide footnote asides never showed the translated one. Its translation moves
  into the original note the same way. A translation inside a note also
  repeated the note's backlink (`1`, `*`); that copy is dropped, so one note
  has one backlink. Note references in the translated body text are kept.
* **TOC numbers.** Books translated before the TOC patch have
  `I. INTRODUCTION I. 引言` in nav/NCX; the repeated number is dropped
  (`I. INTRODUCTION 引言`). Current runs leave the TOC untranslated.

A block counts as a translation when it is the next sibling of an original
with the same tag and attributes (the translator's `__translated` id suffix and
`polish_cjk.py`'s class and lang aside), the original has no CJK characters,
and the clone is CJK-dominant. Text the translator joined in append-text form
(`<li>text 中文<ul>…</ul></li>`) has no clone and stays as it is. Like
`polish_cjk.py`, the pass edits the raw text at points and re-serialises
nothing, untouched entries are byte-identical, a second run changes nothing,
and the two passes can run in either order.

## CJK typography pass (`polish_cjk.py`)

Retail EPUBs set `font-family` for **Latin** text — Manning's reasoning-model
book, for instance, has `#sbo-rt-content div{font-family:Verdana}` governing
every body paragraph. Verdana has no Chinese glyphs, so once the translation is
appended the reader falls back **per character** to whatever CJK font the device
happens to pick: the weight no longer matches (looks washed out), Han characters
fill the whole em box while the Latin letters around them do not (looks
oversized), and the mixed-script baseline wobbles. On top of that the source CSS
usually sets no `line-height` for body text, and the translator's segment
mapping copies the English spacing into the Chinese output, leaving stray
spaces at the start/end of translated blocks and inside inline tags
(`<em> 《书名》 </em>`).

`polish_cjk.py` is a standalone post-processing pass over a finished bilingual
EPUB that fixes all three:

1. **Tags the translated blocks.** Every block-level element whose *own-level*
   text is CJK-dominant (weighted `2·CJK / (2·CJK + latin_letters) ≥ 0.15`, at
   least one CJK character) gets `class="zh-translation"` and
   `lang`/`xml:lang="zh-CN"`. Descendant block elements are opaque when that
   text is measured, so container `<div>`s are never tagged but a translated
   paragraph that wraps an inline `<pre>` still is.
2. **Injects CSS.** A `<style id="zh-polish">` is appended to each document's
   `<head>` with a cross-platform Chinese font stack (Latin faces first so Latin
   words inside a Chinese paragraph keep Latin glyphs), `line-height`,
   `text-align: justify` with `text-justify: inter-ideograph`, and a monospace
   reset for `code`/`pre` inside translated blocks. It sets **no colour**, so
   the source book's `@media (prefers-color-scheme: dark)` rules keep governing
   the translation exactly as they govern the original. Re-running replaces the
   block in place instead of stacking a second copy.
3. **Cleans stray whitespace**, and only inside tagged blocks: runs at the start
   or end of a block, runs between two CJK characters, and runs next to CJK
   punctuation are deleted; a run with CJK on one side and Latin on the other
   collapses to a single space (`使用 pip` keeps its space).
4. **Embeds a Chinese font subset** (on by default). A font stack alone still
   leaves rendering up to whatever the device happens to have installed, so the
   pass subsets a CJK face down to the characters this book actually uses,
   writes it into the EPUB, registers it in the OPF manifest, adds an
   `@font-face` to the injected CSS, and splices the family into the **CJK
   position** of the stack — Latin faces stay ahead of it, so English words and
   digits inside a translated paragraph keep their Latin glyphs.

Nothing is re-serialised: the parser only produces source offsets, and the edits
are point replacements on the raw text, so untagged content is byte-identical by
construction. Repackaging rewrites the source zip entry by entry, preserving
order, timestamps and attributes, with `mimetype` first and stored — the same
invariant `pdf_to_epub._repackage_epub` maintains — which also makes the output
deterministic.

### The embedded font

The subset is built with fontTools (a plain dependency, so `uv sync` has it)
at run time from
`/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc` **font number 2**
(Noto Sans CJK **SC** — index 0 is the JP face, whose glyph forms are wrong for
Chinese body text). Noto is OFL-licensed, so embedding and redistributing a
subset is fine. Output flavour is WOFF, not WOFF2: no brotli module is needed,
and EPUB3 readers support WOFF more widely than WOFF2 — not worth a dependency
to save ~30 KB.

Two coverage tiers:

| `--font-coverage` | characters | font bytes | EPUB delta |
|---|---|---|---|
| `book` (default) | only what the translation uses (1198 for the reasoning-model book) | 194 KiB | +218 KB |
| `gb2312` | that ∪ all of GB2312 (7445, generated from Python's `gb2312` codec, no hard-coded table) | 1.24 MiB | +1.30 MB |

Pick `gb2312` when the reader is likely to annotate inside the book: their own
notes then render in the same face instead of falling back.

The font file follows the book's own convention — it lands in whichever
directory already holds fonts (`OEBPS/Misc/` next to `JetBrains.woff2` here,
`OEBPS/fonts/`, or the OPF directory itself), falling back to `Misc/`. Because
the `<style>` is inlined per document rather than written to a shared CSS file,
the `@font-face` `src` is resolved **relative to each document**, which matters
in books whose documents sit at different depths (`OEBPS/` and `OEBPS/xhtml/`).
Idempotency is per-artefact: one font entry, one `@font-face` per document, one
manifest item, and re-running reproduces the file byte for byte. Two details
that determinism depends on — `recalcTimestamp=False` when loading the source
face (otherwise every save stamps the current time), and stripping
`<style>`/`<script>` before collecting the character set (the injected stack
itself contains `微软雅黑`, which would otherwise grow the subset on the second
run).

If the font source is missing or fontTools cannot load it, the pass **fails
loudly** with instructions (`apt install fonts-noto-cjk`, `--font-file`,
`--no-embed-font`) and writes nothing — degrading silently to "no font embedded"
would leave you believing the book carries one.

```bash
uv run python polish_cjk.py output/book.epub output/book.polished.epub
uv run python polish_cjk.py output/book.epub --stats     # count only, no write
uv run python polish_cjk.py in.epub out.epub --no-embed-font        # skip the font
uv run python polish_cjk.py in.epub out.epub --font-coverage gb2312
# knobs: --line-height --font-family --mono-family --text-align
#        --letter-spacing --threshold --min-cjk
#        --embed-font/--no-embed-font --font-coverage --font-file --font-number
```

Measured on `output/从零构建推理模型_中英对照.epub` (26 documents): 1946 blocks
tagged, 4114 whitespace fixes; CJK `<p>`s starting or ending with whitespace
went 1132/1160 → 0/0, spaces inside inline tags 180/192 → 0/0. Meanwhile the
source book's 473 `<pre>` and 1703 `<code>` elements are still present verbatim,
all 3489 `pre`/`code` fragments in the book are byte-identical before and after,
all 180 images and every other non-XHTML entry (including `toc.ncx` and the
26-entry spine) are unchanged, the 25 607 nodes outside translated blocks are
byte-identical, and running the tool on its own output reproduces the file
byte for byte. The embedded `book`-tier subset covers all 1198 CJK characters
in the book with zero misses, and its `@font-face` `src` resolves to the font
from all 26 documents.

The pass is not book-specific: it has also been run over
`The Presidents Book of Secrets` (1191 blocks, 2383 characters, font in
`OEBPS/Misc/`), `The Experience Machine` (764 blocks, 2158 characters, font in
the publisher's own `OEBPS/fonts/`, documents split across two directories, and
that book's two pre-existing `@font-face` rules left untouched),
`Hands-On大语言模型` (772 blocks, 1069 characters, font at the OPF root, all 55
`<pre>` and 2645 `<code>` byte-identical) and `具身智能` (378 blocks, 879
characters, `EPUB/` root instead of `OEBPS/`) — every book byte-identical
outside its XHTML and OPF, with the same coverage and idempotency results.
