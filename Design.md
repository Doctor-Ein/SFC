具体而言，首先的任务是确定结构化数据和解说词的基本格式。解说词生成语言设定为英文。结构化数据不直接使用复杂语义标签，也尽量不直接使用全局坐标，而是采用“以当前解说员关注的核心球员为中心”的简洁物理描述。

这里的核心球员 `Subject` 可以理解为即将生成的这一句解说的主语。结构化切片只保留以下字段：

- `subject`：当前解说员关注的核心球员
- `ball_status`：球状态，`ground` 或 `aerial`
- `ball_owner`：当前控球人，或者 `none`
- `time_id`：这是第几个时间切片
- `clock`：分钟粒度比赛时钟，例如 `12'`
- `touch_event`：当前切片内唯一一次触球，只记录谁触球
- `nearby_opponent_count`：`subject` 周围一定范围内的对方人数
- `nearby_teammate_count`：`subject` 周围一定范围内的己方人数
- `surrounding_players`：列表形式记录 `subject` 周围相关球员，每个元素只包含：
  - `name`
  - `side`：`self` / `teammate` / `opponent`
  - `relative_position`：以 `subject` 为参考的相对方位
  - `movement_direction`：该球员当前运动方向

一个示例切片可以写成：

```json
{
  "subject": "Messi",
  "ball_status": "ground",
  "ball_owner": "Messi",
  "time_id": 12,
  "clock": "12'",
  "touch_event": { "player": "Messi" },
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
    },
    {
      "name": "Alba",
      "side": "teammate",
      "relative_position": "left",
      "movement_direction": "forward"
    }
  ]
}
```

像这样的结构化切片可以对应解说词：

`Messi moves inside with the ball on the floor, and Van Dijk is backpedalling while Alba races on the outside.`

同一个场景仍然可以对应多条不同风格的解说词，这一点不变；变化的是输入结构现在严格限制在“低语义、物理可抽取”的信息层。

其次就是通过 Hugging Face 等成熟工具链迅速完成模型搭建和测试训练。

这里还需要明确区分训练数据与 demo 数据：

- 训练数据只需要 `structured_input + target_commentary`
- 训练数据不需要 `visualization`，因为这部分信息主要服务展示，而且手工构造成本高
- demo 阶段先手动制作一个视觉上自然的战术板片段，再反向手工编写与之对应的 `structured_input`
- 然后将这个 `structured_input` 输入训练好的模型，由模型生成解说文本

为了让从“结构化输入”切换到“解说员说话”这一步更自然，demo 场景文件中的参考文本建议不用裸句子，而是写成：

`The commentator says: "Messi moves inside with the ball on the floor."`

真正显示为字幕时，只展示引号中的内容即可。

最终效果仍然保持不变：有一个简单的 2D 战术板动画来可视化结构化数据，动画随着时序切片推进，在关键帧位置逐步生成贴近真实风格的英文解说字幕。

数据生成部分可以先缓一缓，先按照上述标准手工编写少量比赛片段和对应解说词，优先验证 schema 与训练闭环。
