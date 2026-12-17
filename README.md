# 基于分布式推理的公安图书馆跨馆联邦检索

本仓库提供论文当前版本的实验代码与复算材料。中文主实验包含 320 题、5 个分馆及 15 个实验组，其中 120 题用于计算跨馆答全率。新案例、单馆可答对照、重复回答与等义改写单独报告。英文 2WikiMultiHopQA 实验使用 700 题的存档结果。

[实验数据入口](data/README.md)汇集当前 320 题的题库、逐题结果及英文实验存档。

## 离线复算

在仓库根目录使用 Python 3.12 运行，无须联网或 API 密钥。

~~~bash
python -X utf8 study320/replicate320.py
~~~

8 张实验表保存在 `work/study320-verify/tables/`。使用浏览器打开 `work/study320-verify/rebuilt/逐题核查.html` 可查阅各方法的答复、证据与评分。加上 `--full` 可核验补充分析并运行测试，所需依赖见 [study320/requirements.txt](study320/requirements.txt)。

## 文件说明

| 目录 | 内容 |
| --- | --- |
| [study320/](study320/) | 中文实验实现、[实验方案](study320/PROTOCOL.md)、逐题结果与[复算说明](study320/README.md) |
| [data/](data/) | 馆藏、开发题和用于重建题库的材料，以及 2WikiMultiHopQA 划分 |
| [src/](src/) | 检索、索引、对比方法与模型接口 |
| [supplement/](supplement/) | 供当前复算流程调用的题库重建代码和存档结果 |

公安图书馆中文实验使用的案情、人物、规范与馆藏资料均为合成材料。
