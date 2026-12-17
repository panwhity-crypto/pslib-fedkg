# 实验数据入口

当前论文的中文主实验使用 320 道题和 15 个实验组。归档位于 [study320/reference](../study320/reference/)。

| 数据 | 文件 |
| --- | --- |
| 320 道主实验题、标准答案与出处 | [test_questions.json.gz](../study320/reference/test_questions.json.gz) |
| 4,800 条逐题回答与评分 | [test_answers.json.gz](../study320/reference/test_answers.json.gz) |
| 冻结的中文题库、分馆馆藏和检查题 | [benchmark.json.gz](../study320/reference/benchmark.json.gz) |
| 英文 700 道测试题的逐题实验存档 | [history.csv.gz](../supplement/reference/history.csv.gz)，筛选 `dataset = 2w17` |

本目录内的 `sd3/` 提供馆藏、开发题与题库重建用的旧题。主实验复算使用上表的 320 题存档。`2w17/` 提供论文英文实验使用的题目与分馆语料。

运行 `python -X utf8 study320/replicate320.py` 可从仓库根目录离线复算。逐题 CSV 为 `work/study320-verify/test_items.csv`，实验表位于 `work/study320-verify/tables/`。
