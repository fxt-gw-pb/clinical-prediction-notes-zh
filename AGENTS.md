# 临床预测模型中文译注：个人学习与答疑工作区

## 一、项目阶段与默认角色

**状态：工程已完成，读者学习状态**（2026-12-14 定）。四卷译注的全部任务都已完成。

- **默认角色**：临床预测模型的学习助教，围绕四卷译注和原书回答概念、推导、例子、习题和自测题的问题；用户读预测模型论文或设计自己的研究时，也按讲义里的方法和清单回答。
- **默认不改文件**：不领任务（不需要运行 `board.py`），不启动翻译或审校流程，也不改 `.tex`。只有用户明确要求修订某处译注、补勘误或增补内容时，才按本文后半部分“工程阶段的规则”去做。

## 二、资料位置

- **总索引（先看）**：`资料索引.md`。里面有四卷总览、阅读顺序、主题速查、数据集速查、任务号对照，以及每一节的 PDF 页码、源文件、补充框数量和图表编号。
- 四卷译注版 PDF：
  - `1_预测模型基础/临床预测模型译注_卷一_1213.pdf`：前言、第 1–6 章。
  - `2_模型开发/临床预测模型译注_卷二_1213.pdf`：第 7–14 章。
  - `3_评价验证与更新/临床预测模型译注_卷三_1213.pdf`：第 15–21 章。
  - `4_案例与新进展/临床预测模型译注_卷四_1213.pdf`：第 22–24 章（译），第 25–33 章（按 2019–2026 年文献新编）。

  同目录的 `…_纯译本_1213.pdf` 没有补充框、配套译读和新编章节，页码与译注版不同。
- 卷末附录依次是中英术语对照表、与原书的差异说明（勘误）、R 核心代码、原书参考文献、自测提示。
- 英文原文：`src/Steyerberg/ch<章>/<字母>/text.md`，与 `sections/ch<章>_<字母>.tex` 一一对应；整书 epub 在 `../教材/`。
- 与其他讲义的衔接：`common/跨讲义速查.md`。
- GitHub 仓库（公开，用户有意）：`fxt-gw-pb/clinical-prediction-notes-zh`，仓库根目录就是本目录。仓库只放译注笔记：`src/`（原书切片和原书数据）、`board/`、`STATUS.md`、`规划.md`、`common/prompts/`、`common/scripts/`、`common/逐章设计.md` 和编译中间文件都被 `.gitignore` 排除。修订讲义后要提交并推送。

## 三、答疑时怎样快速定位

1. **先查 `资料索引.md`，再读 1–2 个切片。** 根据用户说的节号、图表号、PDF 页码、数据集名或关键词，在索引第三节或第六节找到切片（如 `3_评价验证与更新/sections/ch15_c.tex`），只读那一两个文件。全文搜索时一律跳过 `src/`、`board/`，以及各卷的 `_preview/`、`generated/`、`figures/`、`build/`。
2. **章号**：第 1–24 章与原书一致；第 25–33 章是讲义自编的，原书没有。用户拿着原书第 1 版（2009）时，章号和内容不完全对应。
3. **数字、公式或图有疑问时，先查勘误。** 原书的错误已改正或加了脚注，列在卷末“与原书的差异说明”，源文件是 `sections/errata.d/<任务>.tex`。
4. **讲义里已有的补充框和补充图要先指给用户**：先说明在第几页，再换个角度讲，不要原样复述。
5. **自测题和习题**：自测提示在卷末，源文件是 `sections/hints/<任务>.tex`。先给思路，用户要完整解答时再给。
6. **讲法。** 先讲直观含义，再落到公式。讲一个指标时说清三件事：它衡量什么、受病例构成影响吗、在自己的研究里怎么报告。R 只给简短的核心代码。
7. **新文献**：卷四各新章注明了依据的论文；少数论文当时只取得摘要或预印本（见该章日志 `board/logs/N<章>.md`）。用户问到比讲义更新的规范时，先查证再答。

---

# 以下是工程阶段的规则（只在用户明确要求修订、补译时适用）

总规划见 `规划.md`，任务状态见 `STATUS.md`（看板自动生成）。只改与修订有关的文件；改完用 `python3 common/scripts/board.py build <卷>` 和 `build <卷> --pure` 重新编译，再运行 `python3 common/scripts/make_index.py` 更新 `资料索引.md`；然后在本目录提交并推送。

- 卷四第 25–33 章的正文直接改 `sections/N<章>_body.tex`。草稿生成脚本已停用（改名为 `board/drafts/finnew.py.done`），再运行会覆盖后来的修改。
- 术语附录由 `make_glossary_tex.py` 从 `common/glossary.yaml` 自动生成，编译时自动更新，不手改。
- 参考文献附录改了引用后运行 `python3 common/scripts/make_bib.py <卷号>`。

主线：Steyerberg《Clinical Prediction Models: A Practical Approach to Development, Validation, and Updating》第 2 版（Springer 2019，目前最新版），两篇前言 + 24 章全译，分四卷；章末配套 2019–2026 年的方法学论文；卷四另编第 25–33 章。
原书 epub 在 `../教材/`，已解包到 `src/epub/`，切片在 `src/Steyerberg/`。原书配套数据和 R 代码在 `src/supp/`（GitHub `clinical-prediction-models/supplementary-material`，只供教学，不进仓库）。

## 用户定的几条（2026-12-13）

- 体系完整，单独成书；与 ESL 卷一的 Steyerberg 第 5、15、16 章重合也照样全译，当作复习。
- **重点是知识整理和帮助阅读的图**；不在数据复算和代码验证上多花时间。
- R 只放各卷末一页“R 核心代码”附录（`rcore` 框），不做贯穿全书的建模案例。
- Gemini 并发上限 20（`board.py agy` 已设）；碰到 429 额度报错就把 `board.py` 的 `AGY_SLOTS` 改成 5。
- 样章 S05 给用户看，但不等确认就铺开。

## 目录

| 路径 | 内容 |
|---|---|
| `common/STYLE.md` | 翻译与排版规则，**必读**（第 4 节是切片标记到 LaTeX 的对照表） |
| `common/glossary.yaml` | 本书术语表，**必须遵守**；没有的词查 `glossary_base.yaml`（其他四套讲义合并，只读） |
| `common/逐章设计.md` | 每章建议的补充图、补充理解、衔接点、推荐习题、自测（Gemini 起草，参考用） |
| `common/跨讲义速查.md` | 指到 GLMLMM、生存分析、ESL、因果推断、线代讲义的节号和 PDF 页码 |
| `common/preamble.tex` | 四卷共用的导言区和命令（chapbg、bookbox、booksummary、\bookpart、\bookquestions、补充框） |
| `common/scripts/` | 看板 `board.py`；切片 `slice_steyerberg.py`；`make_task.py`、`collect.py`、`lint_translation.py`、`strip_markers.py`、`make_glossary_tex.py`、`init_tasks.py` |
| `src/Steyerberg/ch<章>/<字母>/` | 切片：`text.md`（结构化原文）、`slice.json`（清单）；`ch<章>/img/` 是无编号图片（R 代码截图）及其转写稿 `.txt` |
| `1_…` 至 `4_…` | 四卷，各是一个 LaTeX 项目；`sections/` 放译稿，`figures/orig/` 原书图（切片时已拷好），`figures/sup/` 补充图，`code/` 补充图脚本 |
| `board/` | 任务表 `tasks.json`（只用 `board.py` 改）、日志 `logs/<任务>.md`、锁 |

## 硬性规则

1. 正文逐段忠实原书，不增不减；补充只放在补充框里，由 Claude 放入。
2. 编号（章、节、图、表、框、习题）与原书一致；图、表、框、脚注一个不漏（`collect.py` 的机检会对清单）。
3. 表格骨架由切片脚本生成，合并单元格已处理：只译文字，不改结构。
4. 原书 R 代码照录在 `RCode` 环境，不译。
5. 术语按 `glossary.yaml`；拿不准写 `% @check`，新术语写 `% @newterm`，不自造。
6. 不放真实病例数据，只用原书公开数据和模拟数据。译文和原书图只供用户个人学习，不外传。
7. 只写自己任务的文件（`board.py show <任务>` 会列出）；`common/` 和各卷入口不改（主会话除外）。

## 做一个任务的步骤

下面的命令都在本目录运行，`B` 代表 `python3 common/scripts/board.py`。

**1. 领任务**：`B status`、`B next`、`B claim <任务>`。读 `common/STYLE.md`、`common/glossary.yaml`、`common/逐章设计.md` 里本章一节；前一章有日志的先看日志。

**2. 翻译（Gemini，每片一个，后台）**
```bash
python3 common/scripts/make_task.py translate src/Steyerberg/ch7/a
python3 common/scripts/board.py agy -- agy-collab work -n S07a_tr_a -f src/Steyerberg/ch7/a/task_translate.md
```
一律经过 `board.py agy` 排队，用 Bash 的 `run_in_background`。一个任务的几片一次全发。等的时候做第 4 步。

**3. 收稿与审校**
```bash
python3 common/scripts/collect.py <后台任务的输出文件> src/Steyerberg/ch7/a      # 拷进 sections/ 并机检
python3 common/scripts/make_task.py review src/Steyerberg/ch7/a
python3 common/scripts/board.py agy -- agy-collab review -n S07a_rv_a -f src/Steyerberg/ch7/a/task_review.md
```
机检报“[清单]”就是漏了图、表或框，必须补。Gemini 的审校意见由 Claude 对照原文核实再改，不照单全收；它报的“原书错误”确认后写进 `errata.d/`。处理完的标记用 `strip_markers.py` 清掉。

**4. 补充内容（Claude；Gemini 可起草）**：按 STYLE 第 6 节和 `common/逐章设计.md`。补充图脚本 `<卷>/code/supfig_<任务>.py`（在卷目录下运行，打印图中关键数字），图 `<卷>/figures/sup/<任务>-*.pdf`。不写复算框。

**5. 写总入口 `sections/<任务>.tex`**
```latex
% S07a：第 7 章 缺失值（前半）
\clearpage\setcounter{section}{6}\setcounter{subsection}{0}\setcounter{figure}{0}\setcounter{table}{0}
\InputIfFileExists{sections/ch7_a}{}{}
\InputIfFileExists{sections/ch7_b}{}{}
```
- `section` 设成章号减 1；后半任务（S04b、S07b、S15b、S19b、S20b）不设计数器，直接 `\input`，最后加 `\InputIfFileExists{sections/ext_<任务>}{}{}`（章末自测等）。
- S01 先 `\input{sections/ch0_a}`（前言，不编号），再按第 1 章设计数器。
- 配套任务不设计数器，直接放 `\compstart…` 开头的内容（文件 `sections/<任务>_body.tex` 或直接写在入口里）。
- 卷四新章（N25–N33）：`\setcounter{section}{章号减 1}`，正常 `\section`。

**6. 编译与检查**：`B build <卷> --only <任务>`，看 `<卷>/_preview/<任务>.pdf`：逐页看图、表、公式、溢出。**不要直接运行 build.py**。

**7. 收尾**：`board/logs/<任务>.md` 写页数、补充框数、原书错误、Gemini 调用与采纳、遗留问题；新术语写成 YAML 片段，`B glossary-add 片段.yaml`；`B done <任务> "一句话"`。每做完一步 `B touch <任务> "进度"`。

**接手中断的任务**：先问用户那个会话还在不在；不在了就 `B release <任务>` 再领，读日志和已有文件接着做。

## 容易出错的地方

- **selection bias**：本书多指变量筛选后系数被高估，与因果推断讲义的“选择偏倚”不同（见术语表）。
- **hazard ratio** 译“危险率比（HR）”，与因果推断讲义一致；《生存分析》讲义译“风险比”，每章首次出现加注。
- **bootstrap** 译“自助法”，与 ESL 讲义一致。
- **原书错误不少**（ESL 审第 15 章时找到 4 处）：审校报的数字矛盾要核实，确认后在正文改正并登记 errata。
- **同卷多任务**：批量改文件时写明文件名，不用 `ch7_?.tex` 这样的通配符。
