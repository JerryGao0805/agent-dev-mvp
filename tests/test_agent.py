"""agent 循环的单元测试：用一个假的 client 代替真实 API，不花钱。

假 client 按顺序返回预先写好的「模型回复」，并把每条回复拆成流式事件推送出来，
就像真实的 client.beta.messages.stream 那样。我们检查循环有没有正确地执行工具、
配对 tool_use_id、追加历史、过确认门、统计用量，以及在异常情况下撤销本轮。
"""

import json
from itertools import repeat
from types import SimpleNamespace as NS

import pytest

from ledger_agent import agent, db
from ledger_agent.tools import TOOL_SCHEMAS, execute_tool
from ledger_agent.usage import UsageTracker


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path / "test.db"))


# ---------- 假的流式 client ----------

def _block_events(index, block):
    """把一个完整的 content block 拆成流式事件：start → delta → stop。

    和真实 SDK 一样，每个底层 delta 后面还跟着一个 SDK 派生的便利事件（text / thinking /
    input_json）——循环如果把这些也打印出来，测试就会发现文字重复了。
    """
    if block.type == "text":
        yield NS(type="content_block_start", index=index, content_block=NS(type="text", text=""))
        yield NS(type="content_block_delta", index=index, delta=NS(type="text_delta", text=block.text))
        yield NS(type="text", text=block.text, snapshot=block.text)
    elif block.type == "thinking":
        yield NS(type="content_block_start", index=index, content_block=NS(type="thinking", thinking=""))
        yield NS(type="content_block_delta", index=index, delta=NS(type="thinking_delta", thinking=block.thinking))
        yield NS(type="thinking", thinking=block.thinking, snapshot=block.thinking)
        yield NS(type="content_block_delta", index=index, delta=NS(type="signature_delta", signature="sig"))
    elif block.type == "tool_use":
        start = NS(type="tool_use", id=block.id, name=block.name, input={})
        partial = json.dumps(block.input, ensure_ascii=False)
        yield NS(type="content_block_start", index=index, content_block=start)
        yield NS(type="content_block_delta", index=index, delta=NS(type="input_json_delta", partial_json=partial))
        yield NS(type="input_json", partial_json=partial, snapshot=block.input)
    else:
        yield NS(type="content_block_start", index=index, content_block=block)
    yield NS(type="content_block_stop", index=index, content_block=block)


class FakeStream:
    def __init__(self, response):
        self._response = response

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        yield NS(type="message_start", message=NS(model=self._response.model))
        for i, block in enumerate(self._response.content):
            yield from _block_events(i, block)
        yield NS(type="message_delta", delta=NS(stop_reason=self._response.stop_reason))
        yield NS(type="message_stop")

    def get_final_message(self):
        return self._response


class BrokenStream(FakeStream):
    """stream 已经开始（收到 message_start、打印了半句话）之后，在迭代途中抛出 exc。"""

    def __init__(self, exc):
        super().__init__(reply("end_turn", text("说到一半")))
        self._exc = exc

    def __iter__(self):
        yield NS(type="message_start", message=NS(model=agent.MODEL))
        yield NS(type="content_block_start", index=0, content_block=NS(type="text", text=""))
        yield NS(type="content_block_delta", index=0, delta=NS(type="text_delta", text="说到一半"))
        raise self._exc

    def get_final_message(self):
        raise AssertionError("中途失败的 stream 不应该被读取最终消息")


class FakeClient:
    """模拟 anthropic.Anthropic()：client.beta.messages.stream(**kwargs) 依次返回预设回复。

    预设项可以是：一条回复（正常推送）、一个 BrokenStream（推送到一半失败）、
    或一个异常（建立 stream 时就失败，比如 401 / 断网）。
    """

    def __init__(self, responses):
        self._responses = iter(responses)
        self.requests = []
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **kwargs):
        # messages 列表之后会被继续修改，这里存一份快照
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        item = next(self._responses)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, BrokenStream):
            return item
        return FakeStream(item)


def text(t):
    return NS(type="text", text=t)


def thinking(t):
    return NS(type="thinking", thinking=t, signature="sig")


def tool_use(id, name, tool_input):
    return NS(type="tool_use", id=id, name=name, input=tool_input)


def fallback(from_model, to_model):
    return NS(type="fallback", from_=NS(model=from_model), to=NS(model=to_model))


def usage_of(input_tokens=100, output_tokens=20, thinking_tokens=5, iterations=None):
    return NS(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        output_tokens_details=NS(thinking_tokens=thinking_tokens),
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        iterations=iterations,
    )


def reply(stop_reason, *content, model=agent.MODEL, usage=None):
    return NS(stop_reason=stop_reason, content=list(content), model=model, usage=usage or usage_of())


def no_confirm(preview):
    pytest.fail(f"这个测试不应该请求确认，却收到了：{preview}")


def run(client, messages, user_input, *, confirm=no_confirm, usage=None):
    usage = usage if usage is not None else UsageTracker()
    usage.start_turn()
    agent.run_turn(client, messages, user_input, system="sys", confirm=confirm, usage=usage)
    return usage


LUNCH = {"amount": 35, "category": "餐饮", "note": "午饭", "date": "2026-11-20"}
TAXI = {"amount": 28, "category": "交通", "note": "打车", "date": "2026-11-20"}


# ---------- 基本循环 ----------

def test_parallel_tool_calls_round_trip():
    client = FakeClient([
        reply("tool_use", text("我来记两笔。"),
              tool_use("toolu_1", "add_expense", LUNCH),
              tool_use("toolu_2", "add_expense", TAXI)),
        reply("end_turn", text("已记录：午饭 35 元、打车 28 元。")),
    ])
    messages = []
    run(client, messages, "午饭35，打车28")

    # 历史结构：user → assistant(tool_use×2) → user(tool_result×2) → assistant(最终回答)
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]

    results = messages[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_1", "toolu_2"]  # 一一配对
    assert all(r["type"] == "tool_result" and not r["is_error"] for r in results)

    # 第二次请求必须带上工具结果，模型才能基于结果回答
    assert len(client.requests) == 2
    assert client.requests[1]["messages"][-1]["content"] == results
    assert client.requests[0]["tools"] is TOOL_SCHEMAS

    # 工具真的写进了数据库
    content, _ = execute_tool("query_expenses", {})
    assert '"count": 2' in content


def test_tool_error_is_sent_back_to_model():
    client = FakeClient([
        reply("tool_use", tool_use("toolu_1", "add_expense", {**LUNCH, "amount": -50})),
        reply("end_turn", text("金额必须大于 0，请确认一下。")),
    ])
    messages = []
    run(client, messages, "记一笔 -50")

    result = messages[2]["content"][0]
    assert result["is_error"] is True
    assert "amount" in result["content"]


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens", "model_context_window_exceeded"])
def test_abnormal_stop_rolls_back_turn(stop_reason):
    history = [{"role": "user", "content": "之前的问题"}, {"role": "assistant", "content": "之前的回答"}]
    messages = list(history)
    run(FakeClient([reply(stop_reason)]), messages, "新问题")
    assert messages == history


def test_max_tokens_never_runs_truncated_tool_call():
    """被截断的 tool_use 参数可能是残缺的，绝不能执行。

    用一份「看起来完整合法」的参数：截断的参数常常也能解析成合法对象，校验拦不住，只能靠 stop_reason。
    """
    client = FakeClient([reply("max_tokens", tool_use("toolu_1", "add_expense", LUNCH))])
    messages = []
    run(client, messages, "午饭35")
    assert messages == []
    assert db.query_expenses()["count"] == 0


def test_api_error_rolls_back_and_propagates():
    messages = []
    client = FakeClient([
        reply("tool_use", tool_use("toolu_1", "add_expense", LUNCH)),
        RuntimeError("network down"),
    ])
    with pytest.raises(RuntimeError):
        run(client, messages, "午饭35")
    assert messages == []


def test_stops_after_max_tool_rounds():
    endless = repeat(reply("tool_use", tool_use("toolu_x", "query_expenses", {})))
    client = FakeClient(endless)
    messages = []
    run(client, messages, "查一下")
    assert len(client.requests) == agent.MAX_TOOL_ROUNDS
    assert messages == []


def test_every_request_enables_automatic_caching():
    """自动缓存：只在请求顶层加 cache_control，system 和 messages 原样发送，历史里不留任何标记。"""
    client = FakeClient([
        reply("tool_use", tool_use("toolu_1", "query_expenses", {})),
        reply("end_turn", text("还没有记录。")),
    ])
    messages = []
    run(client, messages, "今天记了什么")

    assert len(client.requests) == 2
    for request in client.requests:
        assert request["cache_control"] == {"type": "ephemeral", "ttl": agent.CACHE_TTL}
        assert request["system"] == "sys"  # system 不需要改成带标记的块列表
    assert "cache_control" not in repr(messages)


@pytest.mark.parametrize("model, sends_fallbacks", [("claude-haiku-5-5", False), ("claude-opus-5-5", True)])
def test_fallbacks_only_sent_to_models_that_have_them(monkeypatch, model, sends_fallbacks):
    """Haiku 5.5 没有服务端回退，不发 fallbacks；换回 Opus 5.5 时自动带上。"""
    monkeypatch.setattr(agent, "MODEL", model)
    client = FakeClient([reply("end_turn", text("你好。"), model=model)])
    run(client, [], "你好")

    request = client.requests[0]
    assert request["model"] == model
    assert ("fallbacks" in request) is sends_fallbacks
    assert ("betas" in request) is sends_fallbacks
    if sends_fallbacks:
        assert request["fallbacks"] == "default" and request["betas"] == [agent.FALLBACK_BETA]


def test_system_prompt_contains_today():
    from datetime import date
    prompt = agent.build_system_prompt(date(2026, 11, 27))
    assert "2026-11-27（星期五）" in prompt


def test_stage_3_prompt_is_the_same_rules_without_the_date():
    """阶段 3 把 system prompt 存进服务端的 agent 配置，日期另外发送；其余内容必须和阶段 1、2 一致。"""
    from datetime import date
    with_date = agent.build_system_prompt(date(2026, 11, 27))
    date_line = agent.date_context(date(2026, 11, 27))
    assert with_date.replace(f"{date_line}\n\n", "") == agent.build_system_prompt_without_date()
    assert "今天是" not in agent.build_system_prompt_without_date()


# ---------- 流式输出 ----------

def test_stream_prints_every_piece_exactly_once(capsys):
    client = FakeClient([
        reply("tool_use", thinking("用户要记一笔午饭"), text("我来记一笔。"),
              tool_use("toolu_1", "add_expense", LUNCH)),
        reply("end_turn", text("已记录。")),
    ])
    run(client, [], "午饭35")
    out = capsys.readouterr().out

    # SDK 派生的 text / thinking / input_json 事件不能再打印一遍
    assert out.count("我来记一笔。") == 1
    assert out.count("用户要记一笔午饭") == 1
    assert "💭 用户要记一笔午饭" in out
    assert '🔧 add_expense({"amount": 35' in out
    assert "sig" not in out  # signature_delta 不是给人看的


def test_json_error_mid_stream_is_retried():
    """SDK 解析不了工具参数 JSON 时会在迭代中抛 ValueError：重新请求，并且这次请求要计为未完成。"""
    client = FakeClient([BrokenStream(ValueError("bad json")), reply("end_turn", text("好的。"))])
    messages = []
    usage = run(client, messages, "午饭35")

    assert len(client.requests) == 2
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert usage.unfinished == 1 and len(usage.requests) == 1


def test_repeated_json_errors_roll_back_without_raising():
    client = FakeClient([BrokenStream(ValueError("bad json")) for _ in range(agent.MAX_JSON_RETRIES + 1)])
    messages = []
    run(client, messages, "午饭35")  # 不抛异常，REPL 不会崩
    assert messages == []
    assert len(client.requests) == agent.MAX_JSON_RETRIES + 1


def test_failure_mid_stream_rolls_back_and_counts_unfinished():
    client = FakeClient([BrokenStream(ConnectionError("connection dropped"))])
    messages = []
    usage = UsageTracker()
    with pytest.raises(ConnectionError):
        run(client, messages, "午饭35", usage=usage)
    assert messages == []
    assert usage.unfinished == 1


def test_mid_output_fallback_drops_blocks_before_boundary():
    """中途回退：fallback 之前被拒绝那次尝试的 thinking / tool_use 不进历史，也不执行。"""
    client = FakeClient([
        reply("tool_use",
              thinking("被拒绝那次的思考"),
              tool_use("toolu_old", "add_expense", LUNCH),
              fallback("claude-opus-5-5", "claude-opus-5"),
              tool_use("toolu_new", "add_expense", TAXI),
              model="claude-opus-5"),
        reply("end_turn", text("已记录打车。"), model="claude-opus-5"),
    ])
    messages = []
    run(client, messages, "打车28")

    assert [b.type for b in messages[1]["content"]] == ["fallback", "tool_use"]
    assert [r["tool_use_id"] for r in messages[2]["content"]] == ["toolu_new"]
    assert [r["note"] for r in db.query_expenses()["records"]] == ["打车"]


# ---------- 危险操作确认 ----------

@pytest.fixture
def lunch_id():
    return db.add_expense(3500, "餐饮", "午饭", "2026-11-27")["id"]


def delete_then_answer(expense_id):
    return FakeClient([
        reply("tool_use", tool_use("toolu_1", "delete_expense", {"id": expense_id})),
        reply("end_turn", text("好的。")),
    ])


def test_approved_delete_runs(lunch_id):
    previews = []
    messages = []
    run(delete_then_answer(lunch_id), messages, "删掉午饭",
        confirm=lambda p: previews.append(p) or True)

    assert previews == [f"将删除 #{lunch_id}：2026-11-27 餐饮 35.00 元「午饭」"]
    assert messages[2]["content"][0]["is_error"] is False
    assert db.get_expense(lunch_id) is None


def test_rejected_delete_is_reported_to_model(lunch_id):
    messages = []
    run(delete_then_answer(lunch_id), messages, "删掉午饭", confirm=lambda p: False)

    result = messages[2]["content"][0]
    assert result["is_error"] is True and "用户拒绝" in result["content"]
    assert db.get_expense(lunch_id) is not None  # 记录还在
    assert messages[-1]["role"] == "assistant"  # 模型拿到结果后正常作答，这一轮没有被撤销


def test_invalid_dangerous_call_skips_confirmation():
    """记录不存在：不打扰用户（no_confirm 被调用就会让测试失败），直接把错误交给模型。"""
    messages = []
    run(delete_then_answer(999), messages, "删掉 999 号")
    result = messages[2]["content"][0]
    assert result["is_error"] is True and "不存在" in result["content"]


def test_safe_tools_never_ask():
    client = FakeClient([
        reply("tool_use", tool_use("toolu_1", "add_expense", LUNCH)),
        reply("end_turn", text("已记录。")),
    ])
    run(client, [], "午饭35")  # confirm 默认是 no_confirm


# ---------- 用量统计 ----------

def test_usage_recorded_per_request():
    client = FakeClient([
        reply("tool_use", tool_use("toolu_1", "query_expenses", {}), usage=usage_of(1000, 50)),
        reply("end_turn", text("没有记录。"), usage=usage_of(1200, 30)),
    ])
    usage = run(client, [], "今天记了什么")
    assert [r.input_tokens for r in usage.requests] == [1000, 1200]
    assert "本轮 2 次请求" in usage.turn_line()


def test_rolled_back_turn_still_counts_usage():
    """messages 撤销了，但已经花掉的钱不会退回。"""
    messages = []
    usage = run(FakeClient([reply("refusal")]), messages, "新问题")
    assert messages == []
    assert len(usage.requests) == 1
