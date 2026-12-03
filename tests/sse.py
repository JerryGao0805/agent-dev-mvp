"""用「真实 SDK + 假服务器」做测试：不发真实请求，不花钱。

FakeClient（test_agent.py）只能测我们自己写的循环；阶段 2 的循环在 SDK 里面，
所以这里换一种做法：构造一个真实的 anthropic.Anthropic，把它的 HTTP 传输层换成
httpx2.MockTransport（SDK 2.x 用的是 httpx2），由 FakeAPI 按顺序返回手写的 SSE 流。
这样 SDK 的 runner、thread helper、流式解析都是真实代码在跑。
"""

import itertools
import json
from types import SimpleNamespace

import anthropic
import httpx2

_ids = itertools.count(1)


# ---------- 构造 content block：(开始时的块, [增量...]) ----------

def text(t: str):
    return {"type": "text", "text": ""}, [{"type": "text_delta", "text": t}]


def thinking(t: str):
    return ({"type": "thinking", "thinking": "", "signature": ""},
            [{"type": "thinking_delta", "thinking": t}, {"type": "signature_delta", "signature": "SIG"}])


def tool_use(id: str, name: str, tool_input: dict):
    return ({"type": "tool_use", "id": id, "name": name, "input": {}},
            [{"type": "input_json_delta", "partial_json": json.dumps(tool_input, ensure_ascii=False)}])


def sse_reply(stop_reason: str, *blocks, model: str = "claude-haiku-5-5", input_tokens: int = 100,
              output_tokens: int = 20, cache_read: int = 0, cache_write: int = 0) -> str:
    """一条完整回复的 SSE 文本。和真实 API 一样，输入和缓存用量在 message_start 里，输出数在 message_delta 里。"""
    events = [{"type": "message_start", "message": {
        "id": f"msg_{next(_ids)}", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "cache_read_input_tokens": cache_read,
                  "cache_creation_input_tokens": cache_write, "output_tokens": 1}}}]
    for i, (start, deltas) in enumerate(blocks):
        events.append({"type": "content_block_start", "index": i, "content_block": start})
        events += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": i})
    events += [{"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": output_tokens}},
               {"type": "message_stop"}]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events)


class FakeAPI:
    """假服务器：按顺序返回预设回复（SSE 文本，或一个 httpx2.Response 用来模拟 HTTP 错误），并记录每次请求。"""

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests = []

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(SimpleNamespace(body=json.loads(request.content), headers=dict(request.headers)))
        reply = self._replies.pop(0)
        if isinstance(reply, httpx2.Response):
            return reply
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=reply.encode())

    def client(self) -> anthropic.Anthropic:
        return anthropic.Anthropic(
            api_key="test",
            max_retries=0,  # 模拟的错误不要让 SDK 自动重试
            http_client=httpx2.Client(transport=httpx2.MockTransport(self._handle)),
        )


def server_error() -> httpx2.Response:
    return httpx2.Response(500, json={"type": "error", "error": {"type": "api_error", "message": "boom"}})


# ==================== 阶段 3：假的 Managed Agents 服务端 ====================

def _sse(events: list[dict]) -> str:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events)


def _event(type_: str, id: str | None = None, **fields) -> dict:
    return {"type": type_, "id": id or f"sevt_{next(_ids)}", "processed_at": "2026-12-02T08:00:00Z", **fields}


def agent_message(text: str, id: str | None = None) -> dict:
    return _event("agent.message", id, content=[{"type": "text", "text": text}])


def message_preview(event_id: str, *pieces: str) -> list[dict]:
    """event_start + 若干 event_delta：agent.message 的逐字预览（不持久化，没有自己的 id）。"""
    events = [{"type": "event_start", "event": {"type": "agent.message", "id": event_id}}]
    events += [{"type": "event_delta", "event_id": event_id,
                "delta": {"type": "content_delta", "index": 0, "content": {"type": "text", "text": p}}}
               for p in pieces]
    return events


def thinking_started(event_id: str = "sevt_think") -> dict:
    return {"type": "event_start", "event": {"type": "agent.thinking", "id": event_id}}


def custom_tool_use(id: str, name: str, tool_input: dict) -> dict:
    return _event("agent.custom_tool_use", id, name=name, input=tool_input)


def model_request_end() -> dict:
    return _event("span.model_request_end")


def usage_snapshot(input_tokens: int = 0, output_tokens: int = 0, cache_read: int = 0,
                   write_5m: int = 0, active_seconds: float = 0.0) -> dict:
    """session.usage：整个 session 到目前为止的累计用量。"""
    return _event("session.usage", usage={
        "input_tokens": input_tokens, "output_tokens": output_tokens, "cache_read_input_tokens": cache_read,
        "cache_creation": {"ephemeral_5m_input_tokens": write_5m, "ephemeral_1h_input_tokens": 0},
        "active_seconds": active_seconds, "list_cost": {"amount": "0", "currency": "USD"}})


def idle(reason: str = "end_turn", event_ids: list[str] | None = None, refusal: bool = False) -> dict:
    stop_reason = {"type": reason}
    if reason == "requires_action":
        stop_reason["event_ids"] = event_ids or []
    fields = {"stop_reason": stop_reason}
    if refusal:
        fields["stop_details"] = {"type": "refusal", "category": "general_harms"}
    return _event("session.status_idle", **fields)


def session_error(message: str) -> dict:
    return _event("session.error", error={"type": "unknown_error", "message": message})


def _session(id: str, agent_version: int, status: str = "idle", usage: dict | None = None) -> dict:
    return {"id": id, "type": "session", "status": status, "environment_id": "env_1",
            "agent": {"id": "agent_1", "type": "agent", "version": agent_version, "name": "记账助手"},
            "usage": usage or {}}


class FakeManagedAPI:
    """假的 Managed Agents 服务端：按「方法 + 路径」分发，并记录每个请求。

    streams 是按顺序打开的事件流，每个是一组预先写好的事件（一轮对话，或者中断后的等待）。
    预先写好意味着流的内容不依赖我们发了什么——测试检查的是我们「发出去的请求」对不对。
    """

    def __init__(self, streams=(), *, agent_version: int = 1, sessions: dict | None = None,
                 history: list[dict] | None = None):
        self.streams = [list(s) for s in streams]
        self.agent_version = agent_version  # create / update 返回的版本号
        self.sessions = dict(sessions or {})  # 服务端已有的 session：id → session 对象
        self.history = list(history or [])  # events.list 返回的事件
        self.requests = []
        self._session_ids = itertools.count(len(self.sessions) + 1)

    def _json(self, data, status: int = 200) -> httpx2.Response:
        return httpx2.Response(status, json=data)

    def _not_found(self) -> httpx2.Response:
        return self._json({"type": "error", "error": {"type": "not_found_error", "message": "not found"}}, 404)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content) if request.content else None
        path, method = request.url.path, request.method
        self.requests.append(SimpleNamespace(method=method, path=path, body=body, headers=dict(request.headers),
                                             query=list(request.url.params.multi_items())))
        parts = path.strip("/").split("/")  # ["v1", "sessions", id, "events", "stream"]

        if parts[1] == "environments":
            return self._json({"id": "env_1", "type": "environment", "name": body["name"]})
        if parts[1] == "agents":
            if len(parts) == 3 and parts[2] not in ("agent_1",):
                return self._not_found()
            return self._json({"id": "agent_1", "type": "agent", "version": self.agent_version, **body})
        if parts[1] == "sessions" and len(parts) == 2:  # 创建 session
            sid = f"sesn_{next(self._session_ids)}"
            self.sessions[sid] = _session(sid, body["agent"]["version"])
            return self._json(self.sessions[sid])

        sid = parts[2]
        if sid not in self.sessions:
            return self._not_found()
        if len(parts) == 3:
            if method == "DELETE":
                del self.sessions[sid]
                return self._json({"id": sid, "type": "session_deleted"})
            return self._json(self.sessions[sid])
        if parts[-1] == "stream":
            return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                                   content=_sse(self.streams.pop(0)).encode())
        if method == "POST":  # 发送事件
            # 真实服务端的规则（见 SDK 的 system message 类型说明，2026-12 实测 400）：最多一个，
            # 必须是最后一个事件，并且紧跟在它附带的 user.message / 工具结果后面
            kinds = [e["type"] for e in body["events"]]
            accompanies = ("user.message", "user.tool_result", "user.custom_tool_result")
            if "system.message" in kinds[:-1] or (
                    kinds[-1] == "system.message" and (len(kinds) < 2 or kinds[-2] not in accompanies)):
                i = kinds.index("system.message")
                msg = (f"Invalid `system.message` event at events[{i}]: "
                       "`system.message` must be the last event in the request")
                return self._json({"type": "error", "error": {"type": "invalid_request_error", "message": msg}}, 400)
            return self._json({"data": []})
        # 列出事件：支持 types 过滤和 order=desc
        types = request.url.params.get_list("types[]") or request.url.params.get_list("types")
        events = [e for e in self.history if not types or e["type"] in types]
        if request.url.params.get("order") == "desc":
            events.reverse()
        if limit := request.url.params.get("limit"):
            events = events[:int(limit)]
        return self._json({"data": events, "next_page": None})

    def client(self) -> anthropic.Anthropic:
        return anthropic.Anthropic(
            api_key="test", max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(self._handle)),
        )

    # ---------- 测试里查看「我们发了什么」 ----------

    def calls(self, method: str, path_suffix: str) -> list:
        return [r for r in self.requests if r.method == method and r.path.endswith(path_suffix)]

    def sent(self) -> list[list[dict]]:
        """每次 events.send 发出的事件列表。"""
        return [r.body["events"] for r in self.calls("POST", "/events")]
