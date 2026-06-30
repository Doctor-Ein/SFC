# 结构化 Feature 到足球解说生成的实验思路

本文档用于回应当前项目中两个核心质疑，并整理后续实验与论文写作的基本思路。

## 1. 项目核心假设

本项目的目标不是直接让模型从原始比赛视频或完整 tracking 坐标中理解足球比赛，而是先将一个局部比赛片段压缩为一段可读、可控、低语义的结构化描述，再由语言模型生成英文解说词。

当前代码中的基本流程是：

```text
structured_input
-> linearize_structured_input()
-> BART encoder
-> BART decoder
-> target_commentary
```

其中 `structured_input` 包含如下信息：

- 当前解说主体：`subject`
- 球状态：`ball_status`
- 比赛时间：`clock`
- 控球或动作状态：`ball_control_state`
- 周围对手和队友数量
- 周围球员的相对位置和运动方向

这些字段本质上不是自然语言句子，但也不是完全任意的数值 feature。项目的关键假设是：如果将这些字段按稳定顺序线性化，它们可以被视为一种“残缺但可读的文本”。BART 的任务就不再是凭空理解原始比赛，而是根据这段残缺文本恢复出更自然、更连贯的解说表达。

## 2. 对问题一的回应：Feature 为什么可以交给 BART

老师提出的第一个问题是：BART 原本是在文本上训练的，而我们输入的是 feature，这样做是否合理？

我们的回答是：这里并不是直接把原始数值特征喂给 BART，而是把结构化 feature 转换成一种具备文本性质的中间表示。

例如当前实现会把结构化输入线性化为类似下面的形式：

```text
Generate vivid English football commentary for this structured play:
subject=Messi;
ball_status=ground;
clock=12';
ball_control_state=slow_down_to_keep_the_ball;
nearby_opponent_count=1;
nearby_teammate_count=1;
player_1: name=Messi, side=self, relative_position=center, movement_direction=hold;
player_2: name=Van Dijk, side=opponent, relative_position=front-left, movement_direction=side-left;
player_3: name=Dani Alves, side=teammate, relative_position=outside-left, movement_direction=forward
```

这段输入具有几个文本模型可以利用的特征：

- 它由离散 token 组成，而不是连续坐标向量。
- 字段名具有明确语义，例如 `subject`、`relative_position`、`movement_direction`。
- 字段顺序稳定，降低了模型学习输入结构的难度。
- 取值本身接近自然语言词汇，例如 `forward`、`opponent`、`outside-left`。
- 任务前缀明确告诉模型当前任务是生成足球解说。

因此，这里的输入可以理解为一种“模板化、压缩过的文本”。它和自然语言句子的区别在于语法不完整，但它已经具备足够的词义线索。BART 的预训练能力可以用于理解这些 token 之间的关系，而微调阶段则让模型学习如何把这种残缺文本修复成完整解说句。

## 3. 可设计的验证实验

为了证明这种思路不是单纯凑巧有效，可以设计几组对照实验。

### 3.1 输入表示对照实验

目标是验证“结构化 feature 线性化为文本”是否优于其他输入形式。

实验组可以包括：

| 实验组 | 输入形式 | 目的 |
| --- | --- | --- |
| A | 当前字段名加取值的线性化文本 | 主实验方法 |
| B | 去掉字段名，只保留取值序列 | 验证字段名是否提供语义锚点 |
| C | 随机打乱字段顺序 | 验证稳定结构是否重要 |
| D | 使用更接近原始 feature 的紧凑编码 | 验证纯 feature 表达是否更难 |

如果 A 明显优于 B、C、D，就可以说明：不是任意 feature 都适合 BART，而是“带字段语义、顺序稳定、接近文本的结构化 feature”更适合被 BART 建模。

### 3.2 关键术语区分式训练实验 （原理解释部分阐述，不具体执行实验）


相比字段消融，当前阶段更需要验证模型是否能掌握足球解说中的关键术语差异。原因是很多球场事实在普通英文中可能共享相近的介词或动词，但在足球语境中含义不同。

例如：

- `overlap`：队友从外侧套边插上，通常对应 `outside`、`around the outside`、`overlap`。
- `underlap`：队友从内侧或肋部前插，通常对应 `underneath`、`inside channel`、`come underneath`。
- `cut inside`：持球人向内线切入，不等同于队友套边或肋部插上。
- `arrive`：强调队友到达支援位置，不一定表示具体跑动线路。
- `come underneath`：强调队友来到持球人身下或内侧接应，不能简单等价为 arrive。

因此，训练数据需要对这些术语做成对、成组的区分式样本，让模型在相似结构下学习不同表达。

建议优先构造如下对照：

| 场景事实 | 推荐字段 | 目标表达 |
| --- | --- | --- |
| 外侧套边 | `ball_control_state=wait_for_overlap`，队友 `relative_position=outside-left/right`，`movement_direction=forward` | `overlap`, `around the outside`, `arrive on the outside` |
| 内侧前插 | `ball_control_state=wait_for_underlap`，队友 `relative_position=inside-left/right`，`movement_direction=forward` | `underlap`, `come underneath`, `inside channel` |
| 内切 | `ball_control_state=cut_inside`，主体 `movement_direction=inside-left/right` | `cuts inside`, `comes inside`, `drives inside` |
| 到位支援 | `ball_control_state=slow_down_to_keep_the_ball`，队友在外侧或身后 | `arrive`, `show for the pass`, `offer support` |

这个实验可以替换原本的字段消融实验。它更贴合当前 demo 和论文叙事：我们不仅证明模型能生成句子，还要证明结构化 feature 能帮助模型学习足球术语之间的边界。

可以设置两组训练数据：

| 实验组 | 数据特点 | 观察目标 |
| --- | --- | --- |
| General templates | 普通模板，术语没有刻意区分 | 观察模型是否混用 overlap / underlap / arrive |
| Contrastive terminology templates | 成组构造相近 feature，但目标术语严格区分 | 观察模型是否更准确使用 `overlap`、`underneath`、`arrive` |

如果第二组在 demo 场景中能更稳定地产生 `Dani Alves arrives on the outside` 或 `comes underneath` 这类符合输入事实的表达，就可以作为“关键术语可控生成”的实验证据。

### 3.3 乱配标签实验 （已删去）

### 3.4 多表达训练实验 （已删去，但可以在未来部分提及）

## 4. 对问题二的回应：为什么小模型加 LoRA 可以成立

老师提出的第二个问题是：BART 的基础能力是否不够，是否需要更大的模型？

我们的回答是：当前任务经过结构化 feature 设计后，难度已经从“复杂语义理解”转移为“受控文本重组与润色”。因此，在当前阶段，小模型加 LoRA 是合理的。

原因如下：

### 4.1 输入已经提供了明确词义

模型不需要从视频中判断谁在控球、谁在套边、谁在压迫，因为这些信息已经在 feature 中显式给出。

例如：

```text
ball_control_state=slow_down_to_keep_the_ball
relative_position=outside-left
movement_direction=forward
side=teammate
```

这些字段已经把解说需要的核心事实压缩出来。模型主要需要学习：

- 哪些字段应该被说出来
- 用什么英文表达这些字段
- 如何把多个事实组织成一句自然解说
- 如何避免与输入矛盾

这更接近条件文本生成，而不是开放式推理。

### 4.2 LoRA 微调适合小数据闭环

当前项目的数据规模较小，且目标是验证 pipeline 和方法论。直接全量微调大模型成本较高，也更容易过拟合或掩盖方法本身的贡献。

LoRA 的优势在于：

- 训练成本低，适合快速实验多组输入表示。
- 保留 BART 原有语言生成能力。
- 只调整少量参数，让模型适应结构化输入到解说词的映射。
- 便于比较不同 schema、不同数据构造策略的影响。

换言之，本阶段的重点不是证明“大模型可以生成更华丽的句子”，而是证明“结构化 feature 线性化为残缺文本后，小型 seq2seq 模型也能学习到有效映射”。

### 4.3 大模型可作为对照，不必作为主方法 （本次报告因实验资源跳过）

后续可以加入更大模型作为对照实验，但不一定要把它作为核心方案。

可设计如下模型规模对照：

| 模型 | 训练方式 | 实验目的 |
| --- | --- | --- |
| BART-base + LoRA | 当前主方法 | 验证小模型可行性 |
| BART-base 全量微调 | 对照 | 验证 LoRA 是否足够 |
| T5-small / T5-base | 对照 | 验证 seq2seq 架构泛化 |
| 更大 BART / T5 | 上界参考 | 验证模型规模收益 |
| LLM few-shot | 上界参考 | 验证大模型在低样本下的表现 |

如果 BART-base + LoRA 在事实一致性和可读性上已经达到较好效果，而大模型只是提升表达华丽程度，那么可以说明当前任务并不强依赖大模型的深层语义能力。

## 5. 推荐评价指标

该任务不能只看 BLEU 或 loss，因为解说词允许多种表达方式。建议结合自动指标和人工评价。

### 5.1 自动指标

可记录：

- `eval_loss`：观察训练是否收敛
- BLEU / ROUGE：衡量与参考解说的词面接近程度
- BERTScore：衡量语义相似度
- 字段覆盖率：检查输入中的关键事实是否被说出
- 事实一致性错误率：检查是否生成与输入矛盾的内容

字段覆盖率可以人工或规则化统计，例如：

- `subject` 是否出现在输出中
- 关键队友或对手是否出现在输出中
- `ball_control_state` 是否被正确转述
- 左右方向是否保持一致

### 5.2 人工评价

可以设计 1 到 5 分量表：

| 维度 | 问题 |
| --- | --- |
| 流畅性 | 句子是否像自然英文解说 |
| 事实一致性 | 是否符合输入 feature |
| 信息覆盖 | 是否表达了关键事件 |
| 解说风格 | 是否像足球解说而非普通描述 |
| 简洁性 | 是否避免无关内容 |

对于论文而言，事实一致性和信息覆盖应比单纯文采更重要。

## 6. 后续实验路线

建议按以下顺序推进：

1. 固定当前 schema，扩大 curated 数据规模。
2. 做输入表示对照实验，验证字段名和稳定顺序的价值。
3. 做关键术语区分式训练实验，优先验证 overlap / underlap / arrive / come underneath 的表达边界。
4. 做模型规模对照，比较 BART-base + LoRA 与更大模型。
5. 做人工评价，重点比较事实一致性和可读性。
6. 最后再讨论是否需要加入更长时序窗口，例如最近 3 到 5 个切片。

## 7. 可用于论文中的表述

本项目可以将方法概括为：

> 我们将足球局部事件表示为一种低语义、可线性化的结构化文本。该表示保留了主体、球状态、相对位置、运动方向和局部人数等可抽取信息，避免直接依赖高层战术标签或复杂坐标序列。随后，我们将该结构化文本视为一种信息不完整但语义明确的输入，由 BART 通过条件生成方式恢复为自然语言解说。由于输入已经显式提供了解说所需的核心语义，模型主要学习的是事实选择、语言组织和解说风格迁移，因此采用 BART-base + LoRA 的参数高效微调方案即可完成初步验证。

更简洁地说：

> 我们不是要求 BART 从原始 feature 中直接理解足球，而是先把 feature 组织成一种残缺文本，再让 BART 完成从残缺文本到完整解说词的恢复。

这一表述可以回应两个关键问题：

- 对于“feature 不是文本”的质疑：我们的输入经过字段命名、符号化和线性化，已经成为可被语言模型处理的结构化文本。
- 对于“BART 能力是否不足”的质疑：当前任务的主要难点已由 schema 设计承担，模型只需学习受控表达生成，因此小模型加 LoRA 是合理且可验证的起点。
