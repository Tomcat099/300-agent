# 300-agent

> 用 300 行 Python，写一个会流式输出、能调用工具的 Agent 编排服务。

`main.py` 共 **297 行**，实现了一个完整可用的 Agent：

- 对接 OpenAI 兼容接口（阿里云 DashScope），支持流式输出
- 声明式工具注册：Python 函数 + 类型注解 → 自动生成工具 JSON Schema
- 自动多轮编排：**模型 → 工具 → 模型**，最多 10 轮
- SSE 实时推送正文、推理过程与工具执行结果
- FastAPI 提供会话管理与 HTTP 接口

没有框架、没有复杂抽象，所有逻辑都摊在一个文件里，适合逐行读懂 Agent 是怎么跑起来的。

## 特性

- **极简实现**：单文件 300 行，核心编排循环不到 15 行。
- **全链路流式**：模型输出逐块解析、逐块推送，工具结果也以事件形式实时返回。
- **声明式工具**：用 `@registry.tool(description=...)` 装饰异步函数，从签名自动生成 Pydantic 参数模型与 OpenAI tools 规格。
- **错误隔离**：工具不存在、参数错误、执行异常都转成字符串结果回喂给模型，不会中断循环。
- **进程安全**：内置 `bash` 工具支持超时终止进程组、输出截断、非交互限制。

## 架构

```
客户端
  │  POST /chat {message, session_id}
  ▼
┌─────────────────────────────────────────────┐
│ 接口层   FastAPI 路由 / 会话管理 / SSE 响应   │
└───────────────────┬─────────────────────────┘
                    ▼
┌─────────────────────────────────────────────┐
│ loop 层  最多 10 轮：模型 → 工具 → 模型        │
└───────┬───────────────────────┬─────────────┘
        ▼                       ▼
┌───────────────────┐   ┌──────────────────────┐
│ 模型层            │   │ 工具层               │
│ 调用 / 流式解析   │   │ 注册器 / 参数校验     │
│ SSE 渲染 / 落回   │   │ 执行 / bash 工具      │
└───────────────────┘   └──────────────────────┘
```

各层的详细说明见 [`300-agent/`](300-agent/) 目录：

- [概述](300-agent/概述.md)
- [模型层](300-agent/模型层.md)
- [工具层](300-agent/工具层.md)
- [loop 层](300-agent/loop层.md)
- [接口层](300-agent/接口层.md)

## 快速开始

```bash
uv sync
uv run python main.py
```

服务监听 `0.0.0.0:8000`。

## API

创建会话：

```bash
curl localhost:8000/create_session
# {"session_id": "9f1c..."}
```

发送消息（流式返回）：

```bash
curl -N -X POST localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"<上一步的 session_id>","message":"查看当前目录有哪些文件"}'
```

响应为 SSE 流，示例：

```
data: {"event": "content", "content": "我来帮你看看。"}

data: {"event": "tool", "function": {"name": "bash", "arguments": "{\"command\":\"ls -la\"}", "result": "..."}}

data: {"event": "content", "content": "当前目录有这些文件：..."}

```

## SSE 事件协议

| event | 字段 | 说明 |
| --- | --- | --- |
| `content` | `content` | 模型正文增量 |
| `reasoning` | `reasoning` | 模型推理过程增量 |
| `tool` | `function.name` / `arguments` / `result` | 工具调用与执行结果 |

## 核心：不到 15 行的编排循环

整个 Agent 的灵魂就是这个函数（`main.py:280-293`）：

```python
async def loop(model, messages, stream, tools=None):
    for _ in range(MAX_ROUNDS):
        turn = None
        async for event in parse_model_stream(await call_model(model, messages, stream, tools)):
            if isinstance(event, TurnEnd):
                turn = event
            else:
                yield render_event(event)
        messages.append(assistant_message(turn))
        if turn.finish_reason != "tool_calls" or not turn.tool_calls:
            break
        async for result in execute_tool_calls(turn.tool_calls, registry):
            messages.append(tool_message(result))
            yield render_event(result)
```

调用模型、解析流式事件、落回消息、判断是否需要工具、执行工具并回喂上下文——一个循环全部搞定。

注册一个工具也同样简单：

```python
@registry.tool(description="在项目目录中执行 shell 命令")
async def bash(command: Annotated[str, Field(description="要执行的命令")]) -> str:
    ...
```

## 项目结构

```
300-agent/
├── main.py              # 全部实现（297 行）
├── README.md            # 本文件
├── 300-agent/           # 分层设计文档
│   ├── 概述.md
│   ├── 模型层.md
│   ├── 工具层.md
│   ├── loop层.md
│   └── 接口层.md
├── pyproject.toml
└── uv.lock
```

## 依赖

- Python >= 3.14
- fastapi、openai、uvicorn（详见 `pyproject.toml`）

## 注意

这是一个教学/实验性质的极简实现，生产使用前建议：

- 把硬编码的 `API_KEY` 和模型名改为环境变量或配置注入
- 会话存储从内存字典换成持久化存储，并加上过期清理
- 为 `/chat` 增加鉴权，避免 `session_id` 泄露导致会话被读写
- 限制 `bash` 工具的暴露范围（它会真实执行 shell 命令）
