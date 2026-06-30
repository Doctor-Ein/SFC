# 基于结构化特征线性化的电子足球游戏解说生成方法研究

## 摘要

电子足球游戏中的解说生成需要在较短时间内根据比赛状态生成自然、准确且具有解说风格的文本。传统规则模板方法可控性较强，但表达形式固定，难以覆盖复杂场景；直接使用大语言模型虽然生成能力较强，但成本较高，也容易在低约束输入下产生事实错误。本文提出一种面向电子足球游戏局部比赛片段的轻量级解说生成方案：首先将比赛状态表示为低语义、可控的结构化特征，再将其线性化为接近文本的输入序列，最后使用 BART-base 结合 LoRA 微调完成从结构化输入到英文解说词的条件生成。

本文的目标不是构建工业级足球解说系统，也不是直接从原始视频或完整 tracking 坐标中理解比赛，而是验证一种较小规模的概率模型式 NLP 解说生成方案是否可行。实验围绕输入表示设计展开，对比不同设计的四种低语义输入形式。结果显示，主方法在验证集上取得最低 eval_loss，并在示例分析中表现出更稳定的事实映射能力。实验说明，将结构化 feature 组织为带字段语义且顺序稳定的弱文本，有助于 BART 学习足球场景事实到解说表达之间的映射。

**关键词**：条件文本生成；结构化特征；BART；LoRA；

## 1. INTRO

体育游戏中的实时解说不仅承担信息说明功能，也影响玩家对比赛节奏和临场感的感知。对于电子足球游戏而言，理想的解说系统需要根据当前比赛片段中球员、球、空间和动作关系，生成简洁、准确、自然的语言表达。例如，当持球球员吸引防守并等待队友从外侧套边插上时，系统应能生成类似 “Messi slows down and waits for Dani Alves outside him.” 的表达；当队友从内侧肋部插上时，则应区分为 “comes underneath” 或 “inside channel” 一类表达。

现有方案大致可以分为两类。第一类是规则或模板系统，其优点是事实可控，但表达变化有限，维护成本随场景复杂度快速上升。第二类是直接使用大语言模型生成解说，其优点是语言能力强，但在小规模场景验证中存在成本较高、输出不够稳定、容易添加输入中不存在事实的问题。本文关注的是第三种折中路线：利用结构化比赛状态约束事实内容，再使用中小型 seq2seq 模型完成受控文本生成。

本文项目的核心设定是：输入不是原始视频，也不是完整坐标序列，而是一个已经由上游系统抽取出的局部结构化比赛片段。该片段包含当前解说主体、球状态、时间、控球或动作状态、周围球员身份、相对位置和运动方向等信息。模型的任务不是从零理解足球，而是在这些事实已经被显式给出的前提下，将其重组为自然英文解说词。

本文主要贡献如下：

1. 在小规模数据集上验证了BART对于结构化特征到解说词生成任务的可行性
2. 广泛来说，验证了BART这类模型对于结构化特征输入的一种处理思路：将结构化特征按规则线性化，视作弱语法语义的文本处理。

## 2. 研究目标与问题定义

本文研究对象是电子足球游戏中的局部片段解说生成。给定一个局部比赛状态 \(x\)，系统需要生成一句英文解说 \(y\)。其中 \(x\) 不是自然语言句子，而是结构化 feature；\(y\) 是自然语言解说文本。

项目中的输入结构主要包含：

- `subject`：当前解说主体或当前控球球员；
- `ball_status`：球状态，例如 ground；
- `clock`：比赛时间；
- `ball_control_state`：当前动作或控球状态，例如 `overlap_wait_runner`、`underlap_release_pass`；
- `nearby_opponent_count` 与 `nearby_teammate_count`：局部人数信息；
- `surrounding_players`：周围球员列表，包括球员姓名、阵营关系、相对位置和运动方向。

本文不试图解决完整比赛理解问题，而是验证如下假设：如果上游模块已经将比赛片段压缩为低语义、可控、离散的结构化 feature，则 BART 这类预训练 seq2seq 模型可以通过微调学习从该表示到解说词的映射。

该问题可以形式化为条件生成任务：

```text
p(y | linearize(x))
```

其中 `linearize(x)` 表示将结构化 feature 转换为稳定文本序列的过程。本文的关键问题不是“模型能否凭空理解足球”，而是“怎样组织 feature，才能让语言模型稳定地生成符合事实的足球解说”。

## 3. 方法

### 3.1 结构化输入表示

本文采用的结构化输入是一种低语义表示。所谓低语义，是指输入不直接给出复杂战术判断，或更完整的语句片段，而都是完全可观测事实的字段，例如球员相对位置、运动方向、队友或对手身份、当前动作状态等。这些字段的共同特点是更贴近物理信息，这意味着可以通过固定规则的程序将其构造出来。例如电子足球游戏中对球员位置的描述以坐标(x,y)的形式给出，而可以通过程序将多名球员的相对位置关系给出。将最原始的编码，转化为具有初等语义的词，甚至是通过运动方向，映射到更为专业的术语，例如内切/套边的区分；从而减轻下一步BART模型所需学习的负担。

例如，一个套边插上的等待阶段可以表示为：

```text
subject=Palmer;
ball_status=ground;
clock=28';
ball_control_state=overlap_wait_runner;
nearby_opponent_count=1;
nearby_teammate_count=1;
player_1: name=Palmer, side=self, relative_position=center, movement_direction=hold;
player_2: name=Bastoni, side=opponent, relative_position=inside-right, movement_direction=side-left;
player_3: name=Odegaard, side=teammate, relative_position=outside-left, movement_direction=forward-left
```

该表示既不同于自然语言句子，也不同于连续数值向量。它由离散 token 组成，字段名具有明确含义，字段值也接近自然语言词汇。因此，本文将其视为一种“残缺但可读的文本”。BART 的任务不是理解原始比赛，而是把该残缺文本恢复为自然、简洁、符合事实的解说词。这一阶段只允许机械的程序操作，以保证后续NLP文本生成任务的纯粹。否则，若在数据集中就引入了外部提供的额外语义信息，NLP文本生成任务所起到的贡献将会被质疑。如例子中的所有信息都是球员的相对位置关系，或者运动信息；以持球球员为核心视角也更接近解说员关注当前场上的重点局部的特征；其中ball_control_state字段中出现了专业术语的描述例如overlap帮助后续模型分辨是overlap 或者是cut inside，这一步可以通过程序通过球员运动方向判断；或是由游戏的比赛引擎提供球员的具体决策心理。同时我们也可以在一些数据中将其设置为unknown 模拟解说员对于战术思路的未知，进行遮蔽处理，尝试让模型学习一些基础的战术语义重建。但整体上，目前的实验以让BART专注结构化特征重建为文本的任务，因此这类战术专用术语的语义构建，可以更多的交给上游的模块实现。

### 3.2 特征线性化

结构化输入通过固定规则被线性化为单条文本：

```text
Generate vivid English football commentary for this structured play:
subject=...;
ball_status=...;
clock=...;
ball_control_state=...;
nearby_opponent_count=...;
nearby_teammate_count=...;
player_1: name=..., side=..., relative_position=..., movement_direction=...;
...
```

该设计包含三个关键点。

首先，字段名保留为显式语义锚点。模型可以通过 `subject`、`side`、`relative_position` 等 token 判断每个值在结构中的作用，而不是仅依赖位置记忆。

其次，字段顺序保持稳定。稳定顺序降低了模型学习输入结构的难度，也使不同样本之间的对齐关系更清晰。

第三，输入使用接近文本的符号，而不是高维原始坐标。例如 `outside-right`、`inside-left`、`forward-right` 比纯坐标更接近解说词中的空间表达。

### 3.3 生成模型

本文使用 BART-base 作为基础 seq2seq 模型。BART 通过编码器读取线性化后的结构化文本，再由解码器生成目标解说词。训练采用 LoRA 参数高效微调，而不是全量更新模型参数。

选择 BART-base + LoRA 的原因有三点。

第一，当前任务经过 feature 设计后已经不再是开放式语义推理，而是受控条件文本生成。输入中已经显式给出了主要事实，模型主要学习如何选择、组合和表达这些事实。 √

第二，项目目标是小规模方案验证，而非工业级系统部署。LoRA 可以降低训练成本，使多组输入表示对照实验更容易执行。

第三，BART 的预训练语言能力可以提供基本的英文生成能力，LoRA 微调则让模型适应该项目中特定的结构化输入格式和足球解说风格。

（这里要重新组织一下，最重要的原因其实是通过结构化的特征，将其视作破碎的文本，或者某种弱语法弱语义的文本；联想到BART训练的过程就是掩码训练（遮蔽或换序，将不完全的文本还原出来；那么猜想BART也能将结构化的特征重组成为符合语法、语义通顺的解说词）然后可以整理出为什么用LoRA，为什么不需要大模型的原因。

### 3.4 数据构造

本项目采用小规模 curated 数据集进行验证。数据重点覆盖两类容易混淆但足球含义不同的进攻模式：

- `overlap`：队友从外侧套边插上，对应 outside、overlap、around the outside 等表达；
- `underlap`：队友从内侧或肋部插上，对应 underneath、inside channel、come underneath 等表达。

为了避免模型添加无关动作，数据集中去除了早期的一对一突破和防守模板，集中保留套边插上与肋部插上两类模板。每类场景进一步拆分为细粒度阶段，例如面对防守、等待跑动、传球释放、接球推进。这样模型不仅需要区分 overlap 与 underlap，也需要根据阶段生成不同解说节奏。

目标解说词保持相对稳定，减少无关句式变化，使模型主要学习事实映射、人名映射和术语区分，而不是记忆大量风格变化。

## 4. 实验设计

### 4.1 实验目的

本文实验的核心目的是验证：结构化 feature 线性化为带字段名、稳定顺序、接近文本的输入形式，是否比其他输入表示更适合 BART 建模。

这也是对“feature 是否可以交给 BART”这一问题的直接实验回应。如果任意 feature 表示都能获得相同效果，则本文的线性化设计价值有限；如果保留字段名和稳定结构的表示更稳定，则说明本文方法不是偶然有效，而是输入表示设计确实降低了模型学习难度。

### 4.2 对照组设置

实验设置四组输入表示：

| 组别 | 输入形式 | 实验目的 |
| --- | --- | --- |
| A | 字段名 + 稳定顺序的结构化文本 | 主方法 |
| B | 去掉字段名，仅保留稳定 value 序列 | 验证字段名是否提供语义锚点 |
| C | 保留字段名，但打乱字段顺序 | 验证稳定结构是否重要 |
| D | 紧凑 raw-feature 风格编码 | 验证更接近 feature 的压缩表达是否更难 |

A 组是本文主方法。B 组保留所有值，但删除字段名，使模型更依赖值的位置顺序。C 组保留字段名，但破坏稳定排列，使模型难以通过固定结构学习映射。D 组将输入压缩为更短的符号编码，例如 `S:Musiala`、`P1:n:Musiala|s:self|p:center` 等。

### 4.3 评价指标

自动评价指标包括：

- `eval_loss`：衡量模型在验证集上的收敛和拟合情况；
- BLEU：衡量生成结果与参考解说的词面重合程度；
- ROUGE-L：衡量生成文本与参考文本的最长公共子序列相似度；
- exact match：衡量输出是否与参考句完全一致。

由于本项目数据规模较小，且目标解说模板相对稳定，BLEU、ROUGE-L 和 exact match 可以作为参考指标。但足球解说允许多种表达方式，因此最终仍需要结合人工评价，重点检查事实一致性、术语使用、人名映射和是否添加输入中不存在的动作。

## 5. 实验结果

四组输入表示的实验结果如下。

| 组别 | 输入表示 | eval_loss | BLEU | ROUGE-L | exact match |
| --- | --- | ---: | ---: | ---: | ---: |
| A | 字段名 + 稳定顺序结构化文本 | 0.00326 | 1.000 | 1.000 | 1.000 |
| B | 无字段名，仅稳定 value 顺序 | 0.00772 | 1.000 | 1.000 | 1.000 |
| C | 字段名保留，但字段顺序打乱 | 0.04614 | 0.927 | 0.959 | 0.750 |
| D | 紧凑 raw-feature 风格编码 | 0.00453 | 1.000 | 1.000 | 1.000 |

从结果看，A 组取得最低 eval_loss，说明字段名与稳定顺序结合的线性化文本具有最稳定的训练收敛表现。B 组虽然在当前小型验证集上 BLEU 和 exact match 达到满分，但 eval_loss 明显高于 A 组，说明删除字段名后，模型对输入结构的建模难度增加。D 组同样在表面指标上达到满分，但 loss 高于 A 组，说明紧凑编码虽然可学习，但不如自然字段文本稳定。C 组表现最差，eval_loss 明显升高，并且 exact match 下降到 0.75，说明字段顺序稳定性对该任务非常重要。

需要注意的是，当前数据集规模较小，部分模板高度稳定，因此 BLEU 与 exact match 对 B、D 两组的区分不充分。相比之下，eval_loss 和具体案例中的事实映射错误更能反映输入表示差异。

## 6. 案例分析

本文选取 case1 作为论文中的定性分析样例。该样例的状态为 `overlap_isolate_defender`，参考解说为：

```text
Musiala faces Martinez on the right side.
```

该样例中，Musiala 是当前主体，Martinez 是对手，Olise 是队友。正确输出应当描述 Musiala 面对 Martinez，而不是面对 Olise。

### 6.1 A 组：字段名 + 稳定顺序结构化文本

A 组输入为：

```text
Generate vivid English football commentary for this structured play:
subject=Musiala;
ball_status=ground;
clock=27';
ball_control_state=overlap_isolate_defender;
nearby_opponent_count=1;
nearby_teammate_count=1;
player_1: name=Musiala, side=self, relative_position=center, movement_direction=forward-right;
player_2: name=Martinez, side=opponent, relative_position=inside-left, movement_direction=side-right;
player_3: name=Olise, side=teammate, relative_position=outside-right, movement_direction=forward-right
```

输出为：

```text
Musiala faces Martinez on the right side.
```

A 组正确识别了 `subject=Musiala` 和 `side=opponent` 对应的 Martinez，并将局部方向表达为 right side。该结果说明字段名和稳定结构帮助模型建立了“主体—对手—队友”的角色映射。

### 6.2 B 组：去字段名 value 序列

B 组输入为：

```text
Generate football commentary from these ordered values:
Musiala ; ground ; 27' ; overlap_isolate_defender ; 1 ; 1 ;
Musiala self center forward-right ;
Martinez opponent inside-left side-right ;
Olise teammate outside-right forward-right
```

输出为：

```text
Musiala faces Martinez on the right side.
```

B 组在该案例中输出正确，但它依赖固定 value 顺序来推断每个字段的含义。与 A 组相比，B 组缺少 `subject`、`side`、`relative_position` 等显式语义锚点，因此当场景复杂度增加或字段值更相似时，更容易损害事实映射的稳定性。实验中 B 组 eval_loss 高于 A 组，也支持这一判断。

### 6.3 C 组：字段顺序打乱

C 组输入为：

```text
Generate vivid English football commentary for this shuffled structured play:
player_3: name=Olise, side=teammate, relative_position=outside-right, movement_direction=forward-right;
ball_status=ground;
nearby_teammate_count=1;
nearby_opponent_count=1;
clock=27';
subject=Musiala;
player_1: name=Musiala, side=self, relative_position=center, movement_direction=forward-right;
player_2: name=Martinez, side=opponent, relative_position=inside-left, movement_direction=side-right;
ball_control_state=overlap_isolate_defender
```

输出为：

```text
Musiala faces Olise on the right side.
```

C 组出现事实错误，将队友 Olise 错当成了 Musiala 面对的对象。该错误说明，仅保留字段名并不足够；稳定顺序同样重要。当 player 字段被打乱后，模型更容易被靠前出现的队友信息干扰，从而破坏 opponent 与 teammate 的角色映射。这与 C 组最高 eval_loss 和较低 exact match 一致。

### 6.4 D 组：紧凑 raw-feature 编码

D 组输入为：

```text
GEN_FOOTBALL_COMMENTARY
S:Musiala B:ground T:27' C:overlap_isolate_defender O:1 M:1
P1:n:Musiala|s:self|p:center|m:forward-right
P2:n:Martinez|s:opponent|p:inside-left|m:side-right
P3:n:Olise|s:teammate|p:outside-right|m:forward-right
```

输出为：

```text
Musiala faces Martinez on the right side.
```

D 组在该案例中输出正确，说明模型可以学习紧凑符号编码。但该输入更接近 raw feature，字段缩写较多，可读性和可解释性弱于 A 组。从实验结果看，D 组 eval_loss 高于 A 组，说明在当前任务中，完整字段名比压缩符号更利于模型稳定收敛。

### 6.5 案例结论

case1 表明，A 组不仅能生成正确句子，也能稳定保持 subject、opponent 和 teammate 的角色映射。B 组和 D 组在该样例中输出正确，但 loss 反映出其训练稳定性不如 A 组；C 组直接出现事实映射错误。该案例支持本文主张：结构化 feature 并不是任意形式都适合输入 BART，带字段语义且顺序稳定的线性化文本更合理。

## 7. 对两个核心问题的回应

### 7.1 Feature 为什么可以交给 BART

第一个问题是：BART 原本是在文本语料上预训练的，而本文输入是 feature，为什么可以交给 BART？

本文的回答是：我们并不是把原始数值 feature 直接输入 BART，而是将结构化 feature 转换为一种具备文本性质的中间表示。该表示由离散 token 构成，字段名具有明确语义，字段值也接近自然语言词汇，并且整体顺序稳定。因此，它可以被视为一种“模板化、压缩过、语法不完整但语义明确的文本”。 正是因为联想到BART的训练方式即还原修复破碎的文本，在一定程度上我们处理后的结构化feature也可以被视作这样的文本类型，经过LoRA微调，让模型针对这种固定了字段顺序的结构化特征的还原修复方式有了针对性的学习和理解，我们期待其能够产出修复后的文本，即解说词。

在这一设定下，BART 的任务不是从原始坐标中理解足球比赛，而是完成从残缺文本到自然解说词的恢复。预训练模型已有的语言建模能力可以帮助其组织英文句子，微调阶段则让模型学习项目中特定字段和足球表达之间的映射。

3.1 输入表示实验进一步支持这一点。A 组不是简单地把 feature 拼接起来，而是保留字段名和稳定结构；当字段名被删除或顺序被打乱时，模型的 eval_loss 上升，C 组还出现事实映射错误。这说明本文方法的有效性来自输入表示设计，而不是 BART 对任意 feature 都天然有效。 我们方法实现了一种让BART 将feature视为弱文本的训练思路。

### 7.2 为什么小模型 + LoRA 可以成立

第二个问题是：BART-base 的基础能力是否不足，是否必须使用更大的模型？

本文的回答是：当前任务的难点已经通过 schema 设计被显著降低。模型不需要判断谁在控球、谁是队友、谁是对手、谁从外侧套边、谁从肋部插上，因为这些信息已经在结构化 feature 中显式给出。模型主要需要学习的是：

- 从输入字段中选择关键事实；
- 将 `overlap`、`underlap`、`outside`、`underneath` 等足球术语正确表达出来；
- 将球员姓名和角色关系映射到生成文本中；
- 生成简洁自然的英文解说句；
- 避免添加输入中不存在的动作。

因此，该任务更接近受控文本重组与风格化生成，而不是开放式复杂推理。BART-base + LoRA 在这种条件生成任务中是合理的轻量级方案。

此外，本文项目目标是为电子足球游戏解说生成提供一个小规模方案验证，而不是直接构建工业级应用。大语言模型当然可以作为未来上界参考，但其优势可能主要体现在表达丰富度，而不一定能证明结构化输入设计本身有效。相比之下，使用 BART-base + LoRA 更能说明：在合理 schema 的支持下，中小型概率生成模型已经可以完成基本的事实一致解说生成。这比简单使用大模型“力大砖飞”更能体现方法设计的价值。

## 8. 讨论

### 8.1 方法优势

本文方法的主要优势在于可控性和轻量化。

首先，结构化输入显式约束了可生成事实，减少了模型凭空添加动作的空间。早期实验中曾出现模型混用一对一突破模板、添加挑球过人等输入中不存在的动作。通过清洗数据集、去除无关模板并聚焦 overlap 与 underlap，模型输出变得更加稳定。

其次，字段名和稳定顺序为模型提供了可学习的输入结构，使模型能够更准确地区分主体、队友、对手和空间方向。case1 中 C 组把 teammate 错当成 opponent 的错误，说明结构稳定性对于事实映射非常关键。

第三，BART-base + LoRA 训练成本低，适合在小规模数据和快速迭代条件下验证不同 schema、模板和输入表示设计。

### 8.2 局限性

本文仍存在明显局限。

第一，数据规模较小，当前实验更接近方法验证，而不是充分泛化评估。BLEU、ROUGE-L 和 exact match 在模板化数据上容易偏高，不能完全代表真实比赛中的生成质量。

第二，当前输入依赖上游结构化 feature。如果上游状态识别错误，生成模型仍会基于错误事实生成看似自然但不正确的解说。

第三，本文主要验证单帧或短阶段片段，没有充分建模更长时序上下文。真实足球解说常常需要联系前几秒动作，例如“他的等待创造了整个进攻”。未来可以加入最近 3 到 5 个状态切片作为上下文。

第四，受限于实验资源，本文没有执行大模型对照实验。因此，结论不是“大模型无用”，而是“在本文设定的小规模受控生成任务中，BART-base + LoRA 已经足以完成初步验证，并且更能突出结构化输入设计的贡献”。

## 9. 结论

本文提出并验证了一种面向电子足球游戏的结构化 feature 到英文解说词生成方案。该方案先将局部比赛状态表示为低语义、可控的结构化 feature，再将其线性化为带字段名和稳定顺序的文本输入，最后使用 BART-base + LoRA 进行条件生成。

输入表示对照实验表明，字段名和稳定顺序对于模型训练收敛和事实映射具有重要作用。主方法 A 组取得最低 eval_loss；字段顺序打乱的 C 组表现明显下降，并在案例中出现将队友误识别为对手的事实错误。B 组和 D 组虽然在小型模板验证集上也能达到较高 BLEU 和 exact match，但 loss 高于 A 组，说明其训练稳定性和可解释性不如主方法。

本文最终结论是：对于电子足球游戏中的局部解说生成任务，不必直接依赖大语言模型进行开放式生成。只要上游能够提供稳定、低语义、可线性化的结构化比赛状态，BART-base + LoRA 这类中小型 seq2seq 模型就可以学习从事实表示到自然解说词的映射。该方案不是工业级系统的最终形态，而是一个较小规模但具有解释力的方案验证，说明结构化输入设计可以有效降低生成任务难度，并使轻量级概率模型在受控解说生成中具备可行性。

## 参考文献占位

后续正式论文中可补充以下方向的参考文献：

1. BART 原论文；
2. LoRA 原论文；
3. 条件文本生成与数据到文本生成相关工作；
4. 体育解说生成或体育视频理解相关工作；
5. 电子足球游戏 AI 或体育游戏解说系统相关资料。
