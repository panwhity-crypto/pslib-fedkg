# 基于分布式推理的公安图书馆跨馆联邦检索

本仓库包含论文《基于分布式推理的公安图书馆跨馆联邦检索研究》使用的数据集与代码。

## 当前中文实验和离线复算

新版中文实验使用同一套 320 题、5 个分馆及 15 个完整实验组。跨馆答全率的分母为其中的 120 题。另列新案例、单馆可答对照、重复回答与等义改写。英文 700 题沿用历史实现。详见 [U2 说明](study320/README.md) 和 [实验方案](study320/PROTOCOL.md)。

在仓库根目录使用 Python 3.12 即可重建题库、复算表格、核对输出、检查跨馆传输与事实出处。此命令离线运行，无须密钥。

```bash
python -X utf8 study320/replicate320.py
```

在 `work/study320-verify/tables/` 查看八张表。离线核查页为 `work/study320-verify/rebuilt/逐题核查.html`。增加 `--full` 可核验抽样区间与单元测试，额外依赖见 [配置](study320/requirements.txt)。

## 历史版本与原实验入口

下文保留原版和 R1.1 的复现方式及目录说明。下文旧中文题数、实现配置和旧统计不能与 U2 合并。

在仓库根目录运行下列命令。离线复算使用 Python 3.12 标准库，无须密钥或安装模型依赖。

```bash
python -X utf8 supplement/reproduce.py
python -X utf8 supplement/run.py
```

第一条命令重新生成补测任务，核对 10 个文件的 SHA-256、评分器测试及逐题数值，输出到 `work/tables/`。第二条只展示补测运行规模。下文的建库、在线推理和评测会产生模型调用费用。原版主实验与 R1.1 补测的版本、指标及复算范围见[实验对照说明](supplement/README.md)。

## 目录结构

```
data/
  sd3/                     PSLib-QA 数据集
    N1/ … N5/              5 个节点的馆藏，docs.json 为文献，images/ 为附图
    world.json             虚构案例的基本要素（标准答案来源）
    questions.json         开发集（5 类问题，120 题）
    questions_agg_dev.json 开发集（关联汇总类，40 题）
    questions_devdesc3.json 开发集补充题（仅用于训练 RAGRoute 路由网络）
    questions_test16.json  测试集（5 类问题，200 题）
    questions_agg_test.json 测试集（关联汇总类，40 题）
    questions_test6.json   测试集合并文件（6 类问题，240 题）
  2w17/                    2WikiMultiHopQA 划分
    N1/ … N5/              5 个节点的段落（HippoRAG 发布的完整语料，共 6119 段）
    questions_dev.json     开发集（60 题）
    questions_test.json    测试集（700 题）
  filler_bank.json         生成语料时使用的通用段落句库
src/
  fk16.py                  本文方法：分馆本地检索与拒答、中心馆对各馆答案的融合与校验、按查询结构的分步与并行下发，另含析因实验用的集中式推理变体
  fedkg.py                 节点索引构建与查询编码
  baselines_orig.py        对比方法 FedRAG 与 RAGRoute（原设置与对齐设置）
  metrics.py               评价指标（Fac-F1 等）
  llm.py                   模型调用、缓存与并发
run16.py                   实验运行入口
build_sd3k.py              构建 PSLib-QA 各节点的知识图谱索引
final_tables.py            汇总论文表3至表7的结果，包括显著性检验、上传字数与原文重合比例
gen_sd.py 等               数据集生成脚本，见下文
```

## 环境

Python 3.10 及以上。

```
pip install -r requirements.txt
```

模型通过阿里云百炼（DashScope）的 OpenAI 兼容接口调用。密钥通过环境变量提供，二选一：

```
export DASHSCOPE_API_KEY=你的密钥
# 或
export DASHSCOPE_KEY_FILE=存放密钥的文件路径
```

论文实验使用的模型配置：

```
export NODE_MODEL=qwen-flash CENTER_MODEL=qwen-flash SUM_MODEL=qwen-flash EVAL_MODEL=qwen-flash
export VL_MODEL=qwen3-vl-plus EMB_MODEL=text-embedding-v4
```

## 运行实验

先构建 PSLib-QA 的节点索引（2WikiMultiHopQA 的索引在首次运行时自动构建）：

```
python build_sd3k.py
```

运行各方法，结果写入 `results/<数据集>_<划分>/<方法>.jsonl`：

```
# PSLib-QA 测试集
for m in ours nopar nostep noverify noid nogateconf single central fedrag_o ragroute fedrag_al ragroute_al ans1 ev1 ev; do
  python run16.py sd3 test6 $m
done
# 2WikiMultiHopQA 测试集
for m in ours nopar nostep single central fedrag_o ragroute fedrag_al ragroute_al ans1 ev1 ev; do
  python run16.py 2w17 test $m
done
```

方法名称：

| 名称 | 含义 |
|---|---|
| ours | 本文方法 |
| noverify | 关闭答案聚合后的一致性校验 |
| nopar | 去掉并行拆分 |
| nostep | 去掉分步下发 |
| noid | 去掉标识符匹配 |
| nogateconf | 去掉拒答与置信度（各候选按相同置信度处理，答案校验照常进行） |
| single | 单节点参照 |
| central | 集中式参照 |
| fedrag_o | FedRAG 原设置 |
| ragroute | RAGRoute 原设置 |
| fedrag_al | FedRAG 对齐设置 |
| ragroute_al | RAGRoute 对齐设置 |
| ans1 | 析因实验：分布式推理、一次下发 |
| ev1 | 析因实验：集中式推理、一次下发 |
| ev | 析因实验：集中式推理、按结构下发（分步下发、并行拆分与回退） |

汇总结果（精确率、召回率与 2WikiMultiHopQA 的答案抽取会调用评测模型）：

```
python final_tables.py
```

文本生成默认 temperature 为 0，答案一致性检查未通过后重新聚合时为 0.3，模型调用结果缓存在 `src/cache/llm.sqlite`。

## 数据集生成

PSLib-QA 中的案例、人名与机构均为虚构。生成顺序如下：

```
python make_filler.py      # 生成通用段落句库 data/filler_bank.json（调用模型，仓库中已附生成结果）
python gen_sd.py           # 生成虚构案例要素、语料、附图与开发集，输出 data/sd
python gen_test16.py       # 生成 5 类问题的测试集
python make_sd2.py         # 按馆藏体例重排文献，输出 data/sd2
python make_sd3.py         # 统一案例编号格式，输出 data/sd3
python make_agg_sd3.py     # 生成关联汇总类问题
```

`questions_test6.json` 由 `questions_test16.json` 与 `questions_agg_test.json` 合并得到。`gen_sd.py` 中的 `FONT` 需改为本机可用的中文字体路径。

2WikiMultiHopQA 的划分由 `prep_2w17.py` 生成。原始数据为 HippoRAG 发布的 1000 题子集及其语料，需放在 `data/2w/raw/` 下：

```
data/2w/raw/2wikimultihopqa.json          # 1000 题
data/2w/raw/2wikimultihopqa_corpus.json   # 语料，6119 段
```

两个文件可从 HippoRAG 仓库（OSU-NLP-Group/HippoRAG）的 `reproduce/dataset/` 目录下载。
