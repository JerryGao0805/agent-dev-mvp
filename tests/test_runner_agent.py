"""阶段 2 会话的测试：真实 SDK（runner + thread helper + 流式解析）对着假服务器跑。不调用 API。"""

import anthropic
import pytest

from ledger_agent import db, runner_agent
from ledger_agent.runner_agent import RunnerSession
from ledger_agent.tools import REJECTED_BY_USER
from ledger_agent.usage import UsageTracker
from sse import FakeAPI, server_error, sse_reply, text, thinking, tool_use


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path / "test.db"))


def no_confirm(preview):
    pytest.fail(f"这个测试不应该请求确认，却收到了：{preview}")


def start(api: FakeAPI, confirm=no_confirm):
    usage = UsageTracker()
    return RunnerSession(api.client(), "sys", confirm=confirm, usage=usage), usage


def turn(session, usage, user_input):
    usage.start_turn()
    session.run_turn(user_input)


def roles(messages):
    return [m["role"] for m in messages]


LUNCH = {"amount": 35, "category": "餐饮", "note": "午饭", "date": "2026-11-20"}


# ---------- 线程：第一次 create，之后只发新消息 ----------

def test_tool_round_trip_on_a_thread():
    api = FakeAPI([
        sse_reply("tool_use", thinking("要记午饭"), tool_use("toolu_1", "add_expense", LUNCH)),
        sse_reply("end_turn", text("已记录。")),
    ])
    session, usage = start(api)
    turn(session, usage, "午饭35")

    first, second = api.requests
    # 第一次：创建线程，带完整的 system 和 tools
    assert first.body["thread"] == {"type": "create"}
    assert first.body["system"] == "sys" and len(first.body["tools"]) == 5
    # 第二次：继续线程，只发新消息（工具结果），不再带 system / tools
    assert first.body["thread"] != second.body["thread"]
    assert second.body["thread"]["type"] == "continue" and second.body["thread"]["previous_message_id"]
    assert "system" not in second.body and "tools" not in second.body
    assert roles(second.body["messages"]) == ["user"]
    assert second.body["messages"][0]["content"][0]["tool_use_id"] == "toolu_1"

    assert db.query_expenses()["count"] == 1  # 工具只执行了一次
    assert roles(session.messages) == ["user", "assistant", "user", "assistant"]  # helper 保留完整历史
    assert len(usage.requests) == 2


def test_request_fields_match_stage_1():
    api = FakeAPI([sse_reply("end_turn", text("你好。"))])
    session, usage = start(api)
    turn(session, usage, "你好")

    request = api.requests[0]
    assert request.body["cache_control"] == {"type": "ephemeral", "ttl": runner_agent.CACHE_TTL}
    assert request.body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert "message-threads" in request.headers["anthropic-beta"]
    assert "fallbacks" not in request.body  # Haiku 5.5 没有服务端回退


def test_fallbacks_sent_for_opus(monkeypatch):
    monkeypatch.setattr(runner_agent, "MODEL", "claude-opus-5-5")
    api = FakeAPI([sse_reply("end_turn", text("你好。"), model="claude-opus-5-5")])
    session, usage = start(api)
    turn(session, usage, "你好")
    assert api.requests[0].body["fallbacks"] == "default"
    assert runner_agent.FALLBACK_BETA in api.requests[0].headers["anthropic-beta"]


def test_stream_printed_once(capsys):
    api = FakeAPI([
        sse_reply("tool_use", text("我来记一笔。"), tool_use("toolu_1", "add_expense", LUNCH)),
        sse_reply("end_turn", text("已记录。")),
    ])
    session, usage = start(api)
    turn(session, usage, "午饭35")
    out = capsys.readouterr().out
    assert out.count("我来记一笔。") == 1
    assert '🔧 add_expense({"amount": 35' in out
    assert "↳ {" in out  # 工具结果也显示了


# ---------- 撤销本轮：换回 fork 出来的存档 ----------

def test_refusal_rolls_back_and_next_turn_recreates_thread():
    api = FakeAPI([
        sse_reply("end_turn", text("第一轮。")),
        sse_reply("refusal"),
        sse_reply("end_turn", text("第三轮。")),
    ])
    session, usage = start(api)
    turn(session, usage, "第一轮")
    before = session.messages
    turn(session, usage, "会被拒绝")
    assert session.messages == before

    turn(session, usage, "第三轮")
    third = api.requests[2].body
    # 存档没有 previous_message_id：重新 create 一个线程，并把完整历史上传一次
    assert third["thread"] == {"type": "create"}
    assert roles(third["messages"]) == ["user", "assistant", "user"]
    assert len(usage.requests) == 3  # 被撤销的那轮照样计费


def test_truncated_tool_call_is_never_run():
    """max_tokens 截断的 tool_use 参数可能残缺：既不能由 runner 执行，也不能由我们手动执行。

    用一份「看起来完整合法」的参数：截断的参数常常也能解析成合法对象，校验拦不住，只能靠 stop_reason。
    """
    api = FakeAPI([sse_reply("max_tokens", tool_use("toolu_1", "add_expense", LUNCH))])
    session, usage = start(api)
    turn(session, usage, "午饭35")
    assert session.messages == []
    assert db.query_expenses()["count"] == 0


def test_api_error_rolls_back_and_propagates():
    api = FakeAPI([sse_reply("tool_use", tool_use("toolu_1", "add_expense", LUNCH)), server_error()])
    session, usage = start(api)
    with pytest.raises(anthropic.InternalServerError):
        turn(session, usage, "午饭35")
    assert session.messages == []
    assert db.query_expenses()["count"] == 1  # 和阶段 1 一样：撤销只回滚对话，不回滚数据库


def test_stops_after_max_iterations():
    rounds = runner_agent.MAX_TOOL_ROUNDS
    api = FakeAPI([sse_reply("tool_use", tool_use(f"toolu_{i}", "query_expenses", {})) for i in range(rounds)])
    session, usage = start(api)
    turn(session, usage, "查一下")
    assert len(api.requests) == rounds
    assert session.messages == []


def test_reset_starts_a_new_thread():
    api = FakeAPI([sse_reply("end_turn", text("一。")), sse_reply("end_turn", text("二。"))])
    session, usage = start(api)
    turn(session, usage, "一")
    session.reset()
    assert session.messages == []
    turn(session, usage, "二")
    assert api.requests[1].body["thread"] == {"type": "create"}
    assert roles(api.requests[1].body["messages"]) == ["user"]


# ---------- 确认门（在工具函数里） ----------

def test_rejected_delete_is_reported_to_model():
    lunch_id = db.add_expense(3500, "餐饮", "午饭", "2026-11-27")["id"]
    api = FakeAPI([
        sse_reply("tool_use", tool_use("toolu_1", "delete_expense", {"id": lunch_id})),
        sse_reply("end_turn", text("好的，没有删除。")),
    ])
    session, usage = start(api, confirm=lambda p: False)
    turn(session, usage, "删掉午饭")

    result = api.requests[1].body["messages"][0]["content"][0]
    assert result["is_error"] is True and result["content"] == REJECTED_BY_USER
    assert db.get_expense(lunch_id) is not None
    assert roles(session.messages)[-1] == "assistant"  # 被拒绝不是异常结束，这一轮正常保留
