# SFC: Structured Football Commentary with BART

这是一个面向“结构化球场事件序列 -> 英文足球解说词”的最小可运行项目，目标是先跑通一个完整闭环：

- 使用 BART 建模结构化比赛事件到自然语言解说的映射。
- 使用 LoRA 进行参数高效微调，降低实验成本。
- 先用手工构造的小样本验证训练、推理、可视化演示三部分。
- 用 2D 战术板风格 demo 展示关键帧和逐步生成的字幕。

## 设计对应

实现直接对应 `Theory.md` 与 `Design.md` 的核心思路：

- 输入采用“以解说主语为中心”的相对事件描述，而不是直接喂入原始坐标。
- 同一个 `event_id` 可以配多条解说，用来学习多样表达风格。
- 训练脚本、推理脚本、demo 独立，便于后续替换真实数据源。

## 项目结构

```text
SFC/
├── data/sample/
│   ├── train.jsonl
│   ├── valid.jsonl
│   └── scenes/demo_scenes.json
├── src/sfc_commentary/
│   ├── __init__.py
│   ├── data.py
│   ├── demo.py
│   ├── infer.py
│   └── train.py
├── tests/
│   └── test_data.py
├── Design.md
├── Theory.md
├── pyproject.toml
└── requirements.txt
```

## 数据格式

每条训练数据是一行 JSON，至少包含：

- `structured_input`: 一个低语义、物理性的比赛切片
- `target_commentary`: 对应该切片的英文解说词

训练数据不需要包含 `visualization`。`visualization` 只属于 demo 展示文件，不属于模型训练语料。

示例：

```json
{
  "match_id": "demo-match",
  "event_id": "messi-cut-in-01",
  "structured_input": {
    "subject": "Messi",
    "ball_status": "ground",
    "ball_owner": "Messi",
    "time_id": 12,
    "clock": "12'",
    "touch_event": {
      "player": "Messi"
    },
    "nearby_opponent_count": 2,
    "nearby_teammate_count": 1,
    "surrounding_players": [
      {
        "name": "Messi",
        "side": "self",
        "relative_position": "center",
        "movement_direction": "forward-left"
      },
      {
        "name": "Van Dijk",
        "side": "opponent",
        "relative_position": "front-left",
        "movement_direction": "backward"
      }
    ]
  },
  "target_commentary": "Messi glides inside with the ball on the deck, and Van Dijk is right in front of him trying to hold the line."
}
```

## 结构化输入建议

- `subject`: 当前解说员关注的核心球员，也就是这句解说围绕的主语
- `ball_status`: 只记录球是 `ground` 还是 `aerial`
- `ball_owner`: 记录当前控球者，若无人控球则写 `none`
- `time_id`: 第几个时序切片，不强调真实秒数
- `clock`: 比赛分钟粒度时钟，如 `12'`
- `touch_event`: 该切片内唯一一次触球事件，只记录是谁触球
- `nearby_opponent_count`: `subject` 周围一定范围内的对方人数
- `nearby_teammate_count`: `subject` 周围一定范围内的己方人数
- `surrounding_players`: 一个列表，记录每个人相对 `subject` 的方位和运动方向，列表中应包含 `subject` 自己

## 训练与 Demo 分层

- 训练集只需要 `structured_input + target_commentary`
- 训练集不需要也不建议手工维护 `visualization`
- demo 场景文件可以额外包含 `visualization`，因为它服务的是评审展示，而不是模型训练
- demo 场景建议使用 `commentator_say` 字段，格式为 `The commentator says: "..."`，字幕展示时只取引号内文本

## 设计原则

- 不要求上游先做语义理解，不使用 `phase`、`action`、`counter attack` 这类高层标签
- 不直接依赖复杂战术语义，只保留可从检测与跟踪结果中近似抽出的物理事实
- 相对位置统一以 `subject` 为参考系，避免全局坐标直接暴露给语言模型
- 单个切片只保留一次触球，先忽略极少数同时触球的特殊情况
- 同一个物理切片仍可对应多条解说，用于学习表达多样性

## 快速开始

### 1. 安装依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. 训练

```bash
PYTHONPATH=src python3 -m sfc_commentary.train \
  --train-file data/sample/train.jsonl \
  --valid-file data/sample/valid.jsonl \
  --output-dir outputs/bart-commentary
```

默认使用 `facebook/bart-base`。训练结束后会输出：

- `outputs/bart-commentary/`: 训练过程与 adapter 权重
- `outputs/bart-commentary/merged/`: 合并 LoRA 后便于直接推理的模型

### 3. 单条推理

```bash
PYTHONPATH=src python3 -m sfc_commentary.infer \
  --model-path outputs/bart-commentary/merged \
  --input-json data/sample/valid.jsonl
```

也支持直接传入一条 JSON：

```bash
PYTHONPATH=src python3 -m sfc_commentary.infer \
  --model-path outputs/bart-commentary/merged \
  --inline-json '{"structured_input":{"subject":"Messi","ball_status":"ground","ball_owner":"Messi","time_id":12,"clock":"12'\\''","touch_event":{"player":"Messi"},"nearby_opponent_count":2,"nearby_teammate_count":1,"surrounding_players":[{"name":"Messi","side":"self","relative_position":"center","movement_direction":"forward-left"},{"name":"Van Dijk","side":"opponent","relative_position":"front-left","movement_direction":"backward"}]}}'
```

### 4. 启动 demo

```bash
PYTHONPATH=src python3 -m sfc_commentary.demo \
  --scenes-file data/sample/scenes/demo_scenes.json \
  --model-path outputs/bart-commentary/merged
```

如果暂时没有训练好的模型，可以不传 `--model-path`，demo 会回退使用场景文件中的 `commentator_say`。

## 训练策略

默认方案如下：

- 模型：`facebook/bart-base`
- 任务：Seq2Seq 条件生成
- 微调：LoRA 注入注意力投影层
- 输入模板：固定任务前缀 + 简洁物理结构串
- 数据组织：允许相同 `event_id` 对应多条解说

## 下一步扩展

- 将输入窗口扩展为最近 3 到 5 个切片的局部时序上下文
- 研究如何从连续跟踪数据稳定抽取 `surrounding_players` 与运动方向
- 接入真实事件抽取或仿真数据生成器替换手工样本
- 在 demo 中增加逐 token 流式字幕和 TTS
