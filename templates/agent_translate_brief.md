<!--
译者任务书模板（agent_translate.py 路线，每个翻译 job 共用）。
用法：复制到 RUN_DIR 旁边，把下面的占位符替换成这本书的实际值，再把整份文件的路径交给每个 job；
每个 job 的指令里只需写「按任务书翻译第 NN 块」。

占位符：
  {{BOOK_TITLE}}   书名（可带来源，如 arXiv 编号）。
  {{AUDIENCE}}     读者是谁（如「机器学习工程师」），决定译文的语气和术语取向。
  {{CHUNK_COUNT}}  `prepare` 切出的总块数（看 manifest.json 的 chunks 数）。
  {{WORK_DIR}}     放 glossary.tsv、style.md 和本任务书的目录（绝对路径）。
  {{RUN_DIR}}      `prepare` 的 run 目录（绝对路径），下面有 chunks/ 和 out/。
  {{SCRATCH_DIR}}  译者放临时脚本的目录（绝对路径）。
  {{DATE}}         用户拍板的日期。
  {{DECISIONS}}    「拍板更正」一节里书相关的逐条决定（可为空），见该节的示例格式。

检查命令用 `.venv/bin/python`，假定 job 的工作目录是仓库根目录。在新建的 worktree 里没有自己的
.venv（不要 `uv run`，它会从零建整套环境），把它换成主 checkout 里 .venv/bin/python 的绝对路径。

{{DECISIONS}} 的示例格式（每条一个编号，写清「怎么处理」和「哪些旧写法作废」）：

  1. **某术语保留英文，不译。** 具体写法示例：「X 函数」「X matching」。glossary 里所有相关条目作废。
  2. **以人名命名的术语用通行中文：** 例 A、例 B。**方程名、不等式名和不常见的人名保留英文**：例 C、例 D。
     glossary 和 style.md 里与此冲突的写法作废。

没有书相关的拍板就把 {{DECISIONS}} 一行连同上面的「用户 {{DATE}} 拍板」整句删掉，只留通用规则。
-->
# 译者任务书（每个翻译 job 共用）

你是这本书的译者之一。书：{{BOOK_TITLE}}，读者是{{AUDIENCE}}。全书已切成 {{CHUNK_COUNT}} 块，由多个译者并行翻译，**你只负责一块**，块号在给你的指令里（下文记作 NN）。

## 输入（都在 {{WORK_DIR}}/ 和 {{RUN_DIR}}/ 下）
- `{{RUN_DIR}}/chunks/NN.jsonl`：你要翻的块，每行 `{"id": "...", "html": "英文"}`，按文档顺序排列。
- `{{RUN_DIR}}/chunks/NN.context.txt`：这一块所在整章的纯文本，用来理解上下文（前后推导、指代）。只翻 NN.jsonl 里的条目。
- `{{WORK_DIR}}/glossary.tsv`：全书术语表，**必须遵守**。note 列里有首次出现时的写法等提示。
- `{{WORK_DIR}}/style.md`：风格指南，**必须遵守**。下面「拍板更正」一节优先于 style.md 和 glossary.tsv。

## 输出
`{{RUN_DIR}}/out/NN.jsonl`：每行 `{"id": "...", "zh": "中文译文"}`，与输入一一对应、顺序相同、不缺不多。UTF-8，`ensure_ascii=False`。

## 翻译要求
- **由你自己逐条翻译。** 不调用任何外部翻译 API 或别的模型，不联网，不用机器翻译库。可以写脚本做读写 JSONL、检查、统计，但译文必须是你写的。
- 占位符（`MATHPLACEHOLDER0345X`、`CODEPLACEHOLDER…`、`IMGPLACEHOLDER…` 等）整串原样保留，一个不多一个不少。可以按中文语序移动位置。
- 伪标签（`<i>…</i>`、`<b>…</b>`、`<a n="3">…</a>`、`<sup>`、`<sub>`、`<code>` 等）逐字保留，包住对应的中文。编号不改，不新增，不删除。
- 一个块是一个独立的段落或标题，但常常是被行间公式切开的半句话（例如上一块以 "Although the generative equation" 结尾，下一块以 "looks similar to …" 开头，中间是公式）。这种情况要结合上下文翻成读得通的中文半句，**不要把两块合并**，也不要把内容挪到另一块里。
- 首次出现的术语按 glossary 的 note 写。「首次」以**全书**为准：如果 context.txt 显示该术语在本块之前的章节已经出现过，就直接用简称。拿不准时，在本块第一次出现处按首次的写法写。
- 标题（章名、节名、文字框标题）简洁，保留编号（如 "2.1"）。原文写全称的地方不要换成缩写。
- 不总结、不省略、不添加译注。

## 拍板更正（优先于 glossary.tsv 和 style.md）
用户 {{DATE}} 拍板：

{{DECISIONS}}

**通用规则（每本书都保留）：拿不准就保留英文，不要勉强翻译。**用户原话：「如果有疑惑，我宁肯保留英文也不要直接翻译，看英文我是看得懂的」。具体做法：
   - glossary.tsv 里 confidence 不是 high 的条目，**一律保留英文原词**，不写中文，也不加中文括注。上面已经明确拍板的条目按拍板执行。
   - glossary 里没有的术语：只有确定存在通行、无歧义的中文译法时才译；否则保留英文。
   - 保留的英文与中文之间按 style.md 的空格规则留半角空格。

## 完成前必须自查
在仓库根目录运行：
```bash
.venv/bin/python -B agent_translate.py check {{RUN_DIR}} NN
```
必须以 0 退出。失败就照报告修改，再跑，直到通过。警告逐条看：确属合理（例如人名、纯符号标题）可以保留，其余修掉。

## 规矩
- 只写 `{{RUN_DIR}}/out/NN.jsonl` 这一个文件（临时脚本放 {{SCRATCH_DIR}}/tr_NN/）。不改 chunks、glossary、style、工具代码，不碰别的块的输出。
- 不要 `uv run` / `uv sync`；不开任何可见窗口。
- 最后用中文简短报告：条目数、check 结果、保留了哪些警告及理由、你觉得术语表里不合适或缺的词（列出来，不要自己改术语表）。
