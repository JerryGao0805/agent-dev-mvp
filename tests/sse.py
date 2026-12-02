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
