# GRAIN 机器学习准备接口 v1

[可选 Rust 运算引擎：安装、切换与新旧版本实测](GRAIN_NATIVE_ENGINE.md) · `python -m grain_core.native`

这是发布工具旁的一条可选路线，不改原生 atlas、GMM、LNN 或人格计分。交付物是可供训练和检验的数据包，不是训练好的人格模型。现有本地编码器、其他领域的行动日志均可接入；不用将身份、文本或向量发给服务。不同库的人默认无关。

## 五分钟演练

在仓库根目录运行；使用已安装主库依赖的 Python。只有 e-means 需要额外在自己的实验环境安装 `python -m pip install -r requirements-ml-optional.txt`。我们调用 [Faiss 官方 CPU 实现](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)，不把普通 K-means 改名，不自动下载模型，不静默回退。

```bash
python -m examples.ml_prep_demo /tmp/grain-ml-input
python -m grain_core.ml_prepare /tmp/grain-ml-input/manifest.json /tmp/grain-ml-audit --preflight --backend emeans --k 3
python -m grain_core.ml_prepare /tmp/grain-ml-input/manifest.json /tmp/grain-ml-raw --backend continuous
python -m grain_core.ml_prepare /tmp/grain-ml-input/manifest.json /tmp/grain-ml-mbk --backend minibatch --k 3 --cap 100
python -m grain_core.ml_prepare /tmp/grain-ml-input/manifest.json /tmp/grain-ml-em --backend emeans --k 3 --cap 100
python -m grain_core.ml_training /tmp/grain-ml-raw --mode continuous
python -m grain_core.ml_training /tmp/grain-ml-mbk --mode prototype
python -m grain_core.ml_training /tmp/grain-ml-em --mode prototype
python -m grain_core.ml_training /tmp/grain-ml-em --mode joint
python -m grain_core.ml_training /tmp/grain-ml-raw --compare-with /tmp/grain-ml-mbk /tmp/grain-ml-em
```

输出目录必须是新路径。示例人为植入了跨任务规律，随机种子固定，用来检验接口而非检验人格理论。把行动来源的 `actor_links` 删除再跑 preflight：两个库依旧有数据，但跨库个人历史的可匹配数应降为零。

## 接真实数据

以示例生成的 `manifest.json` 为完整可运行模板。每个来源是一份 [evidence-stream.v1](GRAIN_EVIDENCE_PANEL.md) JSONL：首行是坐标声明，后续是数值事件、覆盖声明或独立记录的行动机会。相对路径以 manifest 所在目录为准。

- `views` 声明有序坐标和不可变的 `basis`（建议编码器、预处理、权重版本的摘要）。各来源的 `basis` 必须与声明一致；同维不同基不得合并。输入可为冻结 GRAIN 坐标、另一语义编码、行为向量等，不要求来自一套模型。大规模发现阶段仍需保留独立视角。
- 原文适配：`grain_core.evidence_text.iter_encoded_text_evidence(records, channel=..., basis=..., coordinates=..., encode=...)` 返回视角规格和事件迭代器。传入已冻结的本地批量编码函数或读缓存的函数；每条返回向量或明确的 `None`。将规格中的坐标和迭代器交给 `evidence_stream.write_stream`。同一来源的多个视角须为同次行为沿用同一 `observation_id`。只知道作者相同，不足以把两段材料对齐成同一事件。
- `sources[].name` 隔离本地 ID；只有经核实的 `actor_links` 将作者链接到公共假名。保留来源和情境，不能仅用同一昵称作链接。`contexts` 显式把本地条件对应到研究条件；`windows` 将本地窗口映射到可比较的整数顺序。跨来源时间不可比时应分开制包。
- `history_contexts`、`train_contexts`、`eval_contexts` 两两不交。共同历史仅取不晚于 `history_through` 的声明窗口；行动从其后记录。作者按固定盐哈希分为发现、训练、验收，**只用发现作者的历史拟合原型**。验收作者在其他可见情境的早期历史是测试输入，不是用于拟合的材料。冻结外部编码器本身的训练来源由调用者审查。
- `measures`、`criteria` 及各来源的 `criteria` 显式对齐行动定义和版本。例如“拿到核实机会后是否实际查阅附件”，而非从同一句文本先生成一个人格标签再拿它监督自身。日志的独立性是数据提供者需要核实的事实。仅 `eligible=true` 且 `outcome=true/false` 进训练分母；未知及无机会分开计数。完整收集声明不会凭空生成负例。

## 给机器学习的输出

匿名语料另有 `sources[].role="reference_only"`：需填写 `independence_note` 说明为何可作为与验收材料独立的参考，无身份链接、无行动目标。数值事件可用来源内占位 actor，导出的作者为 null，报告按匿名事件计数，不折算人数、不生成个人轨迹或错配样本。如果无法核实匿名来源与目标人群是否重叠，请单独制探索包，不作严格留出。纯无标签制包允许 `measures=[]`、`criteria={}`、训练与验收情境为空。区分 `representation_ready`（可建表示）和 `matched_contrast_ready`（还可做个人历史对照）。

- `events-{discovery,train,eval}.jsonl` 以独立观测为单位，保存每个实际读到的视角及连续向量 `x`；原型模式还保存 `code` 和 `residual = x - center[code]`。同一事件可以有多视角；未读出的视角不填成零。没有任一有效视角的观测不提供训练输入。原型只是临时代码；两个后端的第 3 簇不是同一个概念。
- `centers.npz` 为发现集的冻结原型；`PreparedBundle.centers()` 核对各视角摘要后加载。`ml_prepare.encode_batch` 可将同基的新向量放入这些原型，不需重训。同一观察窗内相同顺序表示并列，不使用文件行号推定真实心理时间。
- `train.jsonl` 和 `eval.jsonl` 各一行对应一名作者在一个来源、窗口、情境、一种行动的机会合计。包含本人的多视角历史和匹配陌生人的历史，以及是/否次数。错配只在同一目标来源/情境/窗口/行动、相同历史来源/视角/情境/窗口集合内进行；用固定种子的循环错排，不使用行动结果，不保证历史条数相同。单人层仍导出，明确标出无对照。无可用历史的目标单元不参与估计，数量写在报告。
- `report.json` 提供输入及策略摘要、版本、切分、各视角的有效作者/事件、独立行动分母、错配支持数、未知数和发现集各簇覆盖。只有各视角有足够发现材料、训练有两种结果、两边有错配对照且后端可用才置 `matched_contrast_ready=true`。这是工程可运行条件，不能用它判定统计把握度或效度。

```python
from grain_core.ml_training import PreparedBundle

b = PreparedBundle("/tmp/grain-ml-em")
for x, withheld in b.masked_view("train", given="meaning", target="action"):
    pass  # x 是输入；withheld 中包含另一个视角的原向量、原型与残差
for (actor, order), bag in b.windows("eval"):
    for observation in bag:
        pass  # 按声明的窗口流式读取，并列观测不强造先后
```

`ml_training` 是固定一遍的小型逻辑回归验线器，不是主模型。三个比较共用同一组可错配行动：仅情境（来源、情境和行动类型）、加本人历史、同一模型换陌生人历史。报告按已知机会加权的 Brier 值与分母，越低越好。查看 `swapped_minus_own_brier` 能回答“同样的情境与信息量口径下，历史归属是否带来差异”。比较连续、仅原型和联合表示时，用同一 manifest、输入摘要、切分和样本预算；没有匹配支持时返回原因，而非虚构分数。已设计成按人/情境严格留出；不是多折估计或心理推论终局。

## 扩容前看什么

先跑 preflight：它完整读取数值输入、建临时磁盘索引并核对真实可用分母，**不拟合、不导出训练样本**。`--cap` 限制每一视角发现集的均匀事件蓄水池，不是按作者均衡抽样；`--batch` 限制赋码批量；`--budget-mib` 对本工具的稠密数组估算设闸，不是对第三方库、Python 或 SQLite 的进程 RSS 强限。报告给出暂存数据库大小与可用空间。大库还要为排序、分组及含浮点数的 JSONL 留余量；先用代表性分片估实际峰值，不将 CPU 小样本结果外推为 GPU 加速比。

分别记录建图耗时、残差、罕见独立行动的覆盖和跨场景对照。覆盖更差时保留连续视角，不用更小的总体聚类误差替代罕见行为检验。公开仓库只保留造数程序；真实输入、身份映射与输出包均应置于仓库外的获准目录。

现有真实输入也可在不拟合模型的情况下验线：`python -m examples.ml_choice_preflight /path/to/exp1_data.csv`。在已许可的 Dorfman Exp1 任务记录上，只以第一块、条件 1 作为历史，后续条件 2/3 分别作训练/验收目标。本次 10,800 次选择经过作者、情境、历史及错配支持筛选，训练有 11 人、550 次机会；验收虽有 500 个符合目标条件的已知机会，其中只有 3 人、150 次机会有匹配历史。这是**任务日志接口与分母验收**，没有读取文本、训练模型或评估人格。
