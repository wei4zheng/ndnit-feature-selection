# 结合邻域依赖度与非劣效检验的特征选择方法

[English](README.md)

本仓库是下面这篇论文的程序和逐折结果：

> Y. Zhang, S. Wei. *A Feature Selection Method Combining Neighborhood Dependency and
> Non-Inferiority Testing for Corporate Bankruptcy Prediction.* 稿件，2026 年。
> （结合邻域依赖度与非劣效检验的特征选择方法及其在企业破产预测中的应用）

方法的作用是缩短财务指标清单，前提是能够排除 AUC 下降 0.02 及以上。共三步，都只用训练数据：

| 步骤 | 做什么 | 程序位置 |
|---|---|---|
| 0 | 给有缺失值的指标各加一个 0/1 标记列 | `ndnit/data.py` 的 `load` |
| 1 | 给所有列排序：邻域依赖度的增加量减去平均监督冗余 | `ndnit/ranking.py` 的 `neighborhood` |
| 2 | 按 50、30、20、15、10、8、5、3、2、1 的顺序，逐个与全部列比较，第一次不通过就停。AUC 之差的单侧 95% 下限（已对训练集重叠作校正）高于 −0.02 为通过 | `ndnit/noninferiority.py` |

## 主要结果

四种分类器、20 个外层折的平均值。下限指保留的列与全部列的 AUC 之差的单侧 95% 下限。

| 任务 | AUC，原始指标 | AUC，全部列 | AUC，保留的列 | 下限 | 保留个数的中位数 |
|---|---|---|---|---|---|
| S（斯洛伐克，独立检验） | 0.9282 | 0.9281 | 0.9251 | −0.0107 | 103 列中的 30 列 |
| T1（中国台湾） | 0.9363 | 0.9363 | 0.9297 | −0.0129 | 93 列中的 20 列 |
| P5（波兰，提前 5 年） | 0.8538 | 0.9267 | 0.9286 | −0.0005 | 69 列中的 50 列 |
| P4（波兰，提前 4 年） | 0.8184 | 0.8733 | 0.8739 | −0.0028 | 71 列中的 50 列 |
| P3（波兰，提前 3 年） | 0.8232 | 0.8953 | 0.8928 | −0.0054 | 73 列中的 73 列 |
| P2（波兰，提前 2 年） | 0.8355 | 0.9064 | 0.9004 | −0.0109 | 73 列中的 30 列 |
| P1（波兰，提前 1 年） | 0.8904 | 0.9324 | 0.9266 | −0.0120 | 73 列中的 15 列 |

T1 和 P1 至 P5 在研制方法时用过。S 是独立检验：样本和判断标准在用它跑任何模型之前就写定了。事先写定的四项要求中三项达标（AUC 之差、保留个数、跨年检验）；第四项“加入缺失标记列能提高 AUC”没有达标，在这份数据上加不加这些列没有差别（见 `paper_results/tables.md` 的表 4）。

全部表格见 [paper_results/tables.md](paper_results/tables.md)。

## 安装

需要 Python 3.12 或更新的版本（论文用的是 Windows 11 上的 3.14.6）。

```
pip install -r requirements.txt
python -m unittest discover tests
```

英伟达显卡可有可无。RTX 30 系列及以后的显卡可以用来统计邻域，只需装好显卡驱动，不用装 CUDA 工具包；
没有这样的显卡，程序自动改用处理器。统计的是整数，两种方式结果相同。

## 数据

```
python get_data.py
```

这条命令下载三套公开数据，并与论文所用的文件核对：

- *Taiwanese Bankruptcy Prediction*（中国台湾企业），<https://doi.org/10.24432/C5004D>（任务 T1）
- Polish Companies Bankruptcy，<https://doi.org/10.24432/C5F600>（`1year.arff` 对应任务 P5，依次类推，
  `5year.arff` 对应任务 P1）
- *Dataset of financial ratios of Slovak companies*（斯洛伐克企业，Mendeley Data），
  <https://doi.org/10.17632/j89csb932y.2>（任务 S）。`ndnit/data.py` 里的 `slovakia` 把同一家企业的记录连起来，
  再抽出 10,004 家企业，每家只用一次

## 重现论文的表和图

**用已有的逐折结果（几秒钟）。** `paper_results/` 里是论文所用的每一折的结果。

```
python summarize.py        # 生成 paper_results/tables.md 和 summary.json
python figures.py          # 生成图 6、8、9 和图 12 至图 16（图 13 需要先下载数据）
```

**从原始数据重新计算。** 每项任务一条命令，每个外层折写一个文件到 `results/`；中断以后再运行，会接着算。

| 命令 | 用在哪里 |
|---|---|
| `python run.py --task T1` | 所有表（T1 没有缺失值，第 0 步不增加列） |
| `python run.py --task P1 --flags add`，P2 至 P5 和 S 相同 | 表 6、7、9、10、12；图 6、12 至 16 |
| `python run.py --task P1`，P2 至 P5 相同；S 加上 `--methods ND` | 表 6（原始指标）、8、11；图 12、13、15 |
| `python run.py --task P1 --flags only`，P2 至 P5 和 S 相同 | 7.3 节，只用标记列 |
| `python run.py --task S --flags add --out-of-time --methods ND`，再运行 `python temporal.py --results results` | 表 5，跨年检验 |
| `python simulate.py --out results` | 表 1；图 8、9（一到两小时） |
| `python simulate_margin.py --out results` | 第 5.2 节，界限处单次检验的实测通过率与正态模型的对比（约五分钟，在 `simulate.py` 之后运行） |
| `python run.py --task P1 --methods ND --radius 0.1` | 7.7 节，敏感性 |
| `python run.py --task P1 --methods ND --radius 0.2` | 7.7 节，敏感性 |
| `python run.py --task P1 --methods ND --no-clip` | 7.7 节，敏感性 |

然后运行 `python summarize.py --results results` 和 `python figures.py --results results`。

**补充分析。** 结果写到 `supplement_results/`，论文所用的结果已经在里面。

| 命令 | 用在哪里 |
|---|---|
| `python simulate_ranked.py --order estimated` 和 `--order fixed` | 5.3 节和表 A2：每个模拟数据集各自估计排序，并在选出的列上重新训练模型 |
| `python simulate_pipeline.py --stage calibrate --workers 18`，然后 `--stage run`、`--stage summarize` | 5.3 节最后一个设定：完整流程，每个内层训练部分都按式 (5) 排序，分类器是主实验的随机森林；2000 家企业、破产比例 10%，保留 10 列的损失定在界值上，1000 份数据（18 个进程约三小时；`--quick` 跑一个小规模版本）。运行前写下的方案是 `supplement_results/pipeline/plan_zh.md`，旁边有它的校验值 |
| `python level_bounds.py` | 5.2 节：定理 7 的上下界，以及正态模型下的精确检验水平 |
| `python supplement.py temporal --seeds 20261216 20261217 ... 20261225` | 7.1 节，严格按时间划分：每一年只用当时已知的标签抽样，常数指标和缺失超过 30% 的指标只看 2013—2014 年来剔除；抽十次 |
| `python supplement.py temporal --sample paper --columns train` | 7.1 节：表 5 的样本，指标只看训练年份来剔除 |
| `python supplement.py forest --task S --methods ND`，其余六项任务相同 | 7.7 节：去掉训练部分里为常数的列后重跑随机森林 |
| `python supplement.py audit` | 6.1 节和 7.7 节：S 中健康记录与后来破产记录的关联核查，以及前 10% 召回率的并列情况 |
| `python checks_simulation.py` | 4.2 节、5.3 节和表 A3：定理 7 的检验水平与上下界，估计排序下的单次检验通过率和三档阈值的误选率（几秒钟，用两项模拟已存的结果） |
| `python checks_outer.py` | 6.5 节和 7.6 节：表 6、表 10、表 12 的外层下界在 c = 1/9 和 c = 1/4 下的值，以及平均相关为 0.10、0.15、0.20 时外层检验的水平（几秒钟，用已存的逐折结果） |
| `python diagnostics/shadow.py` | 7.7 节：排序过程中没有其他邻居的企业所占比例，以及随机打乱的影子列的排位（显卡上约 20 分钟） |
| `python diagnostics/shape_check.py` | 7.7 节：偏态列和噪声列的小模拟，偏态列各自携带独立信息，另附偏态列与原列冗余的旧设计作对照（几秒钟） |
| `python checks_folds.py` | 6.1、7.1、7.5、7.6、7.7 节，用已存的逐折结果：更严的临界值、每折固定取前 30 列和前 50 列、排序之间的区间、严格时间划分的记录连接、实际在用的列数 |

运行 `checks_folds.py` 时，程序要重新链接斯洛伐克企业的记录。请从 Mendeley Data
（<https://doi.org/10.17632/j89csb932y.2>）下载原始数据，把 32 个 CSV 文件放在 `data/slovakia/` 下。
运行 `temporal` 时，加上 `--keep-constant` 会在文件名的 `.json` 前加上 `_keep_constant`，不加时文件名不变。

`reproduction_paper_all_keep_constant.json` 是 `temporal --sample paper --columns all --keep-constant` 的结果，改了文件名，
它与表 5 完全一致。`supplement_results/forest/` 里 S 的第 0 至 6 折还同时算了随机森林排序（`--methods ND RF`），
论文只用 `ND`。`temporal`、`audit` 和 S 的随机森林重跑需要斯洛伐克数据。

**时间。** 在 Intel Core Ultra 7 265F、NVIDIA RTX 5060 Ti、16 个进程的条件下，P1 和 T1 算一个外层折（九种排序）
需要 3 至 4 分钟；P2 至 P4 的企业更多，时间更长。大部分时间用在训练分类器上。单看本文的排序，不加标记列时最大的
训练集（9374 家企业、63 列）用一个处理器核心需要 37 秒，用显卡需要 0.9 秒。

**与论文的一致性。** 仓库里的逐折结果由本程序的工作版写出。这里公布的版本重新计算了其中四折（P1 的 `add`、`none`、
`only` 和 T1），数字完全相同。软件包版本不同时，最后几位小数可能有差别。

`run.py` 的常用选项：`--folds 0 1 2` 只算 20 折中的几折；`--workers` 设定进程数；`--backend cpu` 或
`--backend cuda` 指定用处理器还是显卡统计邻域。

## 文件

```
get_data.py              下载数据
run.py                   对一项任务做实验
temporal.py              跨年检验（任务 S）
simulate.py              真实损失已知的模拟实验，检验第 2 步
simulate_margin.py       界限处的单次检验：模拟结果与正态模型对比
simulate_ranked.py       估计排序并重新训练模型的模拟实验
simulate_pipeline.py     完整流程的模拟实验：本文的排序加随机森林
level_bounds.py          定理 7 的上下界和正态模型下的精确水平
supplement.py            严格时间划分、去掉常数列重跑随机森林、数据核查
checks_simulation.py     从已存的模拟结果算单次检验、三档阈值和定理 7 的数
checks_folds.py          从已存的逐折结果算第 6、7 节的其余数字
checks_outer.py          从已存的逐折结果算 c = 1/9 和 c = 1/4 下的外层下界
diagnostics/             排序诊断：影子列、没有其他邻居的企业、偏态列
summarize.py             论文的表格和其他数字
figures.py               论文的数据图
ndnit/data.py            读数据、加标记列、嵌套交叉验证的划分
ndnit/ranking.py         本文的排序和八种对照排序
ndnit/cuda.py            用显卡统计邻域
ndnit/noninferiority.py  校正的下限，以及各种定个数的规则
ndnit/models.py          预处理、分类器、评价指标
ndnit/experiment.py      一个外层折
tests/                   单元测试，其中有一份按定义直接写成的排序
paper_results/           论文所用的每一折的结果
supplement_results/      补充分析的结果
```

程序里的排序名称：`ND` 是本文的排序，`FARNRS` 只用邻域依赖度，`CI` 只用监督冗余，`AUC1` 是单个指标的 AUC，
其余与论文相同。

每一折的文件包含：`orders`（在外层训练数据上的次序）、`stats`（内层各个数与全部列之差、标准误和下限）、
`rules`（各规则选出的个数）、`metrics`（外层测试数据上的 AUC、PR-AUC 和前 10% 的召回率）、`varies`
（在训练数据上不是常数的列）和 `config`。除 `ND` 以外的排序，内层下限降到 −0.03 就不再往下算，因为更小的个数
已经不可能被选中。

## 换成别的数据

在 `ndnit/data.py` 的 `TASKS` 里加一项，写明文件、0/1 标签列的名称、`pandas.read_csv` 的选项，`altman` 写空列表，
再用新的名称运行 `run.py`。

## 许可

程序采用 [MIT 许可证](LICENSE)。仓库不含数据，数据的使用条件见 UCI 和 Mendeley Data 的页面。
