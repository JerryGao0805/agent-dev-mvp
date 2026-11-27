"""agent 循环的单元测试：用一个假的 client 代替真实 API，不花钱。

假 client 按顺序返回预先写好的「模型回复」，我们检查循环有没有正确地
执行工具、配对 tool_use_id、追加历史，以及在异常情况下撤销本轮。
"""

from itertools import repeat
from types import SimpleNamespace as NS

import pytest

from ledger_agent import agent
from ledger_agent.tools import TOOL_SCHEMAS, execute_tool


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path / "test.db"))


class FakeClient:
    """模拟 anthropic.Anthropic()：client.beta.messages.create(**kwargs) 依次返回预设回复。"""

    def __init__(self, responses):
        self._responses = iter(responses)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        # messages 列表之后会被继续修改，这里存一份快照
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        response = next(self._responses)
        if isinstance(response, Exception):
            raise response
        return response


def text(t):
    return NS(type="text", text=t)


def tool_use(id, name, tool_input):
    return NS(type="tool_use", id=id, name=name, input=tool_input)


def reply(stop_reason, *content):
    return NS(stop_reason=stop_reason, content=list(content))


LUNCH = {"amount": 35, "category": "餐饮", "note": "午饭", "date": "2026-11-20"}
TAXI = {"amount": 28, "category": "交通", "note": "打车", "date": "2026-11-20"}


def test_parallel_tool_calls_round_trip():
    client = FakeClient([
        reply("tool_use", text("我来记两笔。"),
              tool_use("toolu_1", "add_expense", LUNCH),
              tool_use("toolu_2", "add_expense", TAXI)),
        reply("end_turn", text("已记录：午饭 35 元、打车 28 元。")),
    ])
    messages = []
    agent.run_turn(client, messages, "午饭35，打车28", system="sys")

    # 历史结构：user → assistant(tool_use×2) → user(tool_result×2) → assistant(最终回答)
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]

    results = messages[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_1", "toolu_2"]  # 一一配对
    assert all(r["type"] == "tool_result" and not r["is_error"] for r in results)

    # 第二次请求必须带上工具结果，模型才能基于结果回答
    assert len(client.requests) == 2
    assert client.requests[1]["messages"][-1]["content"] == results
    assert client.requests[0]["tools"] is TOOL_SCHEMAS
    assert client.requests[0]["fallbacks"] == "default"

    # 工具真的写进了数据库
    content, _ = execute_tool("query_expenses", {})
    assert '"count": 2' in content


def test_tool_error_is_sent_back_to_model():
    client = FakeClient([
        reply("tool_use", tool_use("toolu_1", "add_expense", {**LUNCH, "amount": -50})),
        reply("end_turn", text("金额必须大于 0，请确认一下。")),
    ])
    messages = []
    agent.run_turn(client, messages, "记一笔 -50", system="sys")

    result = messages[2]["content"][0]
    assert result["is_error"] is True
    assert "amount" in result["content"]


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens", "model_context_window_exceeded"])
def test_abnormal_stop_rolls_back_turn(stop_reason):
    history = [{"role": "user", "content": "之前的问题"}, {"role": "assistant", "content": "之前的回答"}]
    messages = list(history)
    agent.run_turn(FakeClient([reply(stop_reason)]), messages, "新问题", system="sys")
    assert messages == history


def test_api_error_rolls_back_and_propagates():
    messages = []
    client = FakeClient([
        reply("tool_use", tool_use("toolu_1", "add_expense", LUNCH)),
        RuntimeError("network down"),
    ])
    with pytest.raises(RuntimeError):
        agent.run_turn(client, messages, "午饭35", system="sys")
    assert messages == []


def test_stops_after_max_tool_rounds():
    endless = repeat(reply("tool_use", tool_use("toolu_x", "query_expenses", {})))
    client = FakeClient(endless)
    messages = []
    agent.run_turn(client, messages, "查一下", system="sys")
    assert len(client.requests) == agent.MAX_TOOL_ROUNDS
    assert messages == []


def test_system_prompt_contains_today():
    from datetime import date
    prompt = agent.build_system_prompt(date(2026, 11, 27))
    assert "2026-11-27（星期五）" in prompt
