# loop 层

loop 层是整个 Agent 的编排核心：把"调用模型 → 解析输出 → 执行工具 → 更新上下文"组织成一个可流式输出的多轮循环。对应 `main.py` 第 278–293 行，核心是 `loop` 函数。

## 1. 核心签名

```python
MAX_ROUNDS = 10  # main.py:248

async def loop(model: str, messages: list[dict], stream: bool, tools: Optional[list] = None):
```

- `model`：模型名，由接口层固定为 `deepseek-v4.1-flash-1017`。
- `messages`：对话消息列表，**原地修改**（追加 assistant 与 tool 消息）。它来自 `sessions[session_id]`，因此工具结果会持久化到会话上下文中。
- `stream`：是否流式，接口层固定为 `True`。
- `tools`：工具规格列表，由接口层传入 `registry.specs`。

`loop` 是一个**异步生成器**：通过 `yield` 向外输出 SSE 字符串，供 FastAPI 的 `StreamingResponse` 逐块发送。

## 2. 单轮流程

每一轮（`for _ in range(MAX_ROUNDS)`）依次做：

1. **调用并解析模型输出**

```python
turn = None
async for event in parse_model_stream(await call_model(model, messages, stream, tools)):
    if isinstance(event, TurnEnd):
        turn = event
    else:
        yield render_event(event)
```

- 流式过程中，`ContentDelta` / `ReasoningDelta` 事件被立即渲染为 SSE 并 yield 出去。
- `TurnEnd` 不渲染，只保存下来用于后续处理。

2. **把 assistant 消息落回上下文**

```python
messages.append(assistant_message(turn))
```

无论是否调用工具，模型这一轮的回复（含文本与可能的 `tool_calls`）都会写入 `messages`。

3. **判断是否继续**

```python
if turn.finish_reason != "tool_calls" or not turn.tool_calls:
    break
```

仅当 `finish_reason == "tool_calls"` 且确有工具调用时，才进入工具执行阶段；否则结束循环。

4. **执行工具并落回结果**

```python
async for result in execute_tool_calls(turn.tool_calls, registry):
    messages.append(tool_message(result))
    yield render_event(result)
```

每个工具结果既作为 `role: tool` 消息追加到上下文（供下一轮模型理解执行结果），又作为 `tool` 类型的 SSE 事件推送给客户端。

5. **进入下一轮**：带着更新后的 `messages` 再次调用模型，形成"模型 → 工具 → 模型"的闭环。

## 3. 时序示意

```
轮次 1:
  call_model(messages)
    ├─ ContentDelta  ──SSE──▶ 客户端
    ├─ ReasoningDelta ─SSE──▶ 客户端
    └─ TurnEnd(tool_calls=[...])
  messages += assistant_message(turn)
  execute_tool_calls(...)
    └─ ToolResult ──SSE──▶ 客户端；messages += tool_message(result)

轮次 2:
  call_model(messages + 工具结果)
    └─ TurnEnd(finish_reason="stop")
  messages += assistant_message(turn)
  break
```

## 4. 关键约束

- **最多 10 轮**：`MAX_ROUNDS` 限制防止模型与工具互相触发导致无限循环；达到上限后循环自然退出（此时最后一条消息是 assistant 的 tool_calls 回复，可能没有最终文本总结）。
- **上下文原地增长**：`messages` 是引用传递，所有追加对调用方（`sessions`）可见。
- **串行工具执行**：多个 tool_calls 按顺序执行，前一个结果落回后才执行下一个。
- **错误不中断**：工具层的错误以字符串结果返回，`loop` 仍会把错误作为 tool 消息喂给模型，让模型自行决定如何回复。
