import asyncio, json, os, signal, uuid
from dataclasses import dataclass
from inspect import signature
from pathlib import Path
from typing import Annotated, Any, Awaitable, Callable, Optional, get_type_hints

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError, create_model

# ---------- 数据结构 ----------

@dataclass
class ToolCallSpec:
    id: str
    name: str
    arguments: str

@dataclass
class ContentDelta:
    text: str

@dataclass
class ReasoningDelta:
    text: str

@dataclass
class ToolResult:
    tool_call_id: str
    name: str
    arguments: str
    result: str

@dataclass
class TurnEnd:
    text: str
    reasoning: str
    tool_calls: list[ToolCallSpec]
    finish_reason: str | None

# ---------- 模型流解析 ----------

async def parse_model_stream(stream):
    text_parts: list[str] = []
    reason_parts: list[str] = []
    slots: dict[int, ToolCallSpec] = {}
    finish_reason = None
    async for chunk in stream:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.finish_reason:
            finish_reason = choice.finish_reason
        delta = choice.delta
        if delta.content:
            text_parts.append(delta.content)
            yield ContentDelta(delta.content)
        if r := getattr(delta, "reasoning_content", None):
            reason_parts.append(r)
            yield ReasoningDelta(r)
        for tc in delta.tool_calls or []:
            idx = getattr(tc, "index", 0) or 0
            slot = slots.setdefault(idx, ToolCallSpec("", "", ""))
            if tc.id:
                slot.id = tc.id
            if tc.function:
                slot.name += tc.function.name or ""
                slot.arguments += tc.function.arguments or ""
    yield TurnEnd("".join(text_parts), "".join(reason_parts), [slots[i] for i in sorted(slots)], finish_reason)

# ---------- SSE 渲染 ----------

def sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def render_event(event) -> str:
    match event:
        case ContentDelta(text=t): return sse({"event": "content", "content": t})
        case ReasoningDelta(text=r): return sse({"event": "reasoning", "reasoning": r})
        case ToolResult(name=n, arguments=a, result=res): return sse({"event": "tool", "function": {"name": n, "arguments": a, "result": res}})
    raise TypeError(type(event))


# ---------- 消息落回 ----------

def assistant_message(turn: TurnEnd) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": turn.text}
    if turn.tool_calls:
        msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in turn.tool_calls]
    return msg


def tool_message(result: ToolResult) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": result.tool_call_id, "content": result.result}


# ---------- 注册器 ----------

class ToolRegistry:
    def __init__(self) -> None:
        self._handlers: dict[str, Callable[..., Awaitable[Any]]] = {}
        self._models: dict[str, type[BaseModel]] = {}
        self._specs: list[dict[str, Any]] = []

    def tool(self, description: str):
        def deco(fn):
            name = fn.__name__
            hints = get_type_hints(fn, include_extras=True)
            for pname, p in signature(fn).parameters.items():
                if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                    raise TypeError(f"{name} 不支持 *args/**kwargs: {pname}")
                if p.kind is p.POSITIONAL_ONLY:
                    raise TypeError(f"{name} 不支持仅位置参数: {pname}")
                if pname not in hints:
                    raise TypeError(f"{name} 的参数 {pname} 缺少类型注解")
            fields = {pname: (hints[pname], ... if p.default is p.empty else p.default) for pname, p in signature(fn).parameters.items()}
            args_model = create_model(f"{name}Args", **fields)
            self._handlers[name] = fn
            self._models[name] = args_model
            parameters = args_model.model_json_schema()
            parameters.pop("title", None)
            self._specs.append({"type": "function", "function": {"name": name, "description": description, "parameters": parameters}})
            return fn
        return deco

    @property
    def specs(self) -> list[dict[str, Any]]:
        return self._specs

    async def execute(self, name: str, arguments: str) -> str:
        print(f"执行工具: {name} , 参数: {arguments}")
        fn = self._handlers.get(name)
        if fn is None:
            return f"未知工具: {name}"
        try:
            args = self._models[name].model_validate_json(arguments or "{}")
        except (ValidationError, TypeError, ValueError) as e:
            return f"参数错误: {e}"
        try:
            return str(await fn(**args.model_dump(mode="json")))
        except Exception as e:
            return f"工具执行失败: {type(e).__name__}: {e}"


# ---------- 批量执行 ----------

async def execute_tool_calls(calls, registry: ToolRegistry):
    for call in calls:
        result = await registry.execute(call.name, call.arguments)
        yield ToolResult(call.id, call.name, call.arguments, result)

# ---------- 工具基础设施 ----------

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return (p if p.is_absolute() else BASE_DIR / p).resolve()


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class _Buffer:
    def __init__(self, cap: int):
        self.parts: list[bytes] = []
        self.total = 0
        self.cap = cap
        self.truncated = False

    def feed(self, chunk: bytes) -> None:
        if self.truncated:
            return
        room = self.cap - self.total
        if room <= 0:
            self.truncated = True
            return
        if len(chunk) > room:
            self.parts.append(chunk[:room])
            self.total += room
            self.truncated = True
        else:
            self.parts.append(chunk)
            self.total += len(chunk)

    def text(self) -> str:
        s = b"".join(self.parts).decode("utf-8", errors="replace")
        return s + ("\n...[截断]" if self.truncated else "")


# ---------- 工具定义 ----------

registry = ToolRegistry()

@registry.tool(description="在项目目录中执行 shell 命令（可以完成文件查看、编辑等操作，以及shell命令的其他功能），同步等待完成，返回退出码、stdout 和 stderr。适用于运行命令行工具、脚本、管道与重定向，以及查看系统或项目状态。注意：命令会真实产生副作用；默认 60 秒超时，超时会终止整个进程组；stdout/stderr 各自超过 max_output 字符会被截断；不支持需要交互输入的程序。")
async def bash(
    command: Annotated[str, Field(description="要执行的 shell 命令")],
    cwd: Annotated[str, Field(description="工作目录，相对路径基于项目根目录；默认项目根目录")] = "",
    timeout: Annotated[int, Field(description="超时秒数")] = 60,
    max_output: Annotated[int, Field(description="stdout/stderr 各最多返回的字符数")] = 10000,
) -> str:
    command = command.strip()
    if not command:
        return "命令为空"
    work_dir = _resolve(cwd) if cwd else BASE_DIR
    if not work_dir.is_dir():
        return f"工作目录不存在: {work_dir}"
    proc = await asyncio.create_subprocess_shell(command, cwd=str(work_dir), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, start_new_session=True)
    out_buf, err_buf = _Buffer(max_output * 4), _Buffer(max_output * 4)
    async def pump(stream, buf):
        while True:
            chunk = await stream.read(4096)
            if not chunk:
                break
            buf.feed(chunk)
    tasks = [asyncio.create_task(pump(proc.stdout, out_buf)), asyncio.create_task(pump(proc.stderr, err_buf))]
    timed_out = False
    try:
        await asyncio.wait_for(proc.wait(), timeout=timeout)
        try:
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=2)
        except asyncio.TimeoutError:
            _kill_group(proc.pid)
            await asyncio.gather(*tasks, return_exceptions=True)
    except asyncio.TimeoutError:
        timed_out = True
        _kill_group(proc.pid)
        await asyncio.gather(*tasks, return_exceptions=True)
    except asyncio.CancelledError:
        _kill_group(proc.pid)
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    header = f"[超时 {timeout}s，已终止整个进程组]" if timed_out else f"returncode={proc.returncode}"
    return f"{header}\nstdout:\n{out_buf.text()}\nstderr:\n{err_buf.text()}"

# ---------- HTTP 接口 ----------

app = FastAPI()
sessions: dict[str, list[dict[str, Any]]] = {}
API_KEY = "xxxx"
MAX_ROUNDS = 10

class ChatRequest(BaseModel):
    message: str
    session_id: str

@app.get("/create_session")
async def create_session():
    sid = str(uuid.uuid4())
    sessions[sid] = [{"role": "system", "content": "你是个乐于助人的助手！"}]
    return {"session_id": sid}

@app.post("/chat")
async def chat(req: ChatRequest):
    messages = sessions.get(req.session_id)
    if messages is None:
        return {"error": "session_id is not found"}
    messages.append({"role": "user", "content": req.message})
    return StreamingResponse(loop("deepseek-v4.1-flash-1017", messages=messages, stream=True, tools=registry.specs), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

async def call_model(model: str, messages: list[dict[str, Any]], stream: bool, tools: Optional[list] = None) -> Any:
    client = AsyncOpenAI(api_key=API_KEY, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
    kwargs: dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
    if tools:
        kwargs["tools"] = tools
    if stream:
        kwargs["stream_options"] = {"include_usage": True}
    print("模型调用入参: ", kwargs)
    return await client.chat.completions.create(**kwargs)

# ---------- 编排 ----------

async def loop(model: str, messages: list[dict[str, Any]], stream: bool, tools: Optional[list] = None):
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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
