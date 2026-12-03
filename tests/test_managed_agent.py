"""阶段 3 会话的测试：真实 SDK（sessions / events 的请求与 SSE 解析）对着假的 Managed Agents 服务端跑。不调用 API。

假服务端的事件流是预先写好的，所以这里检查的重点是「我们发出去的请求」：
创建了什么、发了哪些事件、工具结果有没有按 id 回复、中断时有没有先把工具调用回复掉。
"""

import json
from datetime import date

import pytest

from ledger_agent import db, managed_agent
from ledger_agent.agent import EFFORT, MODEL
from ledger_agent.managed_agent import INTERRUPTED_RESULT, STALE_RESULT, ManagedSession, state_path
from ledger_agent.tools import REJECTED_BY_USER, TOOL_SCHEMAS
from ledger_agent.usage import RUNTIME_USD_PER_HOUR, UsageTracker, estimate_cost
from sse import (
    FakeManagedAPI, _session, agent_message, custom_tool_use, idle, message_preview, model_request_end,
    session_error, thinking_started, usage_snapshot,
)


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path / "test.db"))


def no_confirm(preview):
    pytest.fail(f"这个测试不应该请求确认，却收到了：{preview}")


def start(api: FakeManagedAPI, confirm=no_confirm):
    usage = UsageTracker()
    return ManagedSession(api.client(), confirm=confirm, usage=usage), usage


def turn(session, usage, user_input):
    usage.start_turn()
    session.run_turn(user_input)


def save_state(**ids):
    state_path().parent.mkdir(parents=True, exist_ok=True)
    state_path().write_text(json.dumps(ids))


LUNCH = {"amount": 35, "category": "餐饮", "note": "午饭", "date": "2026-11-20"}


def reply(text: str, *, usage=None):
    """一段最普通的回复：一次模型请求，结束本轮。"""
    return [agent_message(text), model_request_end(), usage or usage_snapshot(100, 10), idle("end_turn")]


# ---------- 启动：同步 environment / agent / session ----------

def test_first_start_creates_everything():
    api = FakeManagedAPI()
    session, _ = start(api)

    env, = api.calls("POST", "/v1/environments")
    assert env.body["config"] == managed_agent.ENVIRONMENT_CONFIG
    agent, = api.calls("POST", "/v1/agents")
    assert agent.body["model"] == {"id": MODEL, "effort": EFFORT}
    assert "今天是" not in agent.body["system"]  # 日期不进 agent 配置，否则每天一个新版本
    assert "managed-agents" in agent.headers["anthropic-beta"]  # beta 头由 SDK 自动加上

    # 三个版本给模型看的工具一致：和 TOOL_SCHEMAS 相同，只是格式不同（type=custom、没有 eager）
    tools = agent.body["tools"]
    assert [t["name"] for t in tools] == [s["name"] for s in TOOL_SCHEMAS]
    for tool, schema in zip(tools, TOOL_SCHEMAS):
        assert tool["type"] == "custom" and "eager_input_streaming" not in tool
        assert tool["description"] == schema["description"] and tool["input_schema"] == schema["input_schema"]

    created, = api.calls("POST", "/v1/sessions")
    assert created.body["agent"] == {"type": "agent", "id": "agent_1", "version": 1}
    assert json.loads(state_path().read_text()) == {
        "environment_id": "env_1", "agent_id": "agent_1", "session_id": session.session_id}


def test_restart_updates_agent_and_resumes_session():
    save_state(environment_id="env_1", agent_id="agent_1", session_id="sesn_1")
    api = FakeManagedAPI(sessions={"sesn_1": _session("sesn_1", agent_version=1)})
    session, _ = start(api)

    assert api.calls("POST", "/v1/agents/agent_1")  # 用 update，配置没变时服务端不会生成新版本
    assert not api.calls("POST", "/v1/agents") and not api.calls("POST", "/v1/environments")
    assert not api.calls("POST", "/v1/sessions")  # 接着用原来的 session
    assert session.session_id == "sesn_1"
    assert any("接着上次的对话" in n for n in session.startup_notes)


def test_resumed_session_on_old_agent_version_suggests_reset():
    save_state(environment_id="env_1", agent_id="agent_1", session_id="sesn_1")
    api = FakeManagedAPI(agent_version=2, sessions={"sesn_1": _session("sesn_1", agent_version=1)})
    session, _ = start(api)
    assert any("/reset" in n for n in session.startup_notes)


def test_missing_session_is_recreated():
    save_state(environment_id="env_1", agent_id="agent_1", session_id="sesn_gone")
    api = FakeManagedAPI()
    session, _ = start(api)
    assert api.calls("POST", "/v1/sessions") and session.session_id != "sesn_gone"


def test_resume_settles_calls_left_waiting():
    """上次退出时 session 停在 requires_action：它不接受新消息，所以启动时先把那些调用按「未执行」回复掉。"""
    save_state(environment_id="env_1", agent_id="agent_1", session_id="sesn_1")
    api = FakeManagedAPI(
        streams=[[usage_snapshot(100, 10), idle("end_turn")]],  # 中断后等它停下
        sessions={"sesn_1": _session("sesn_1", agent_version=1)},
        history=[custom_tool_use("sevt_old", "delete_expense", {"id": 1}), idle("requires_action", ["sevt_old"])],
    )
    session, _ = start(api)

    events, = api.sent()
    assert events == [
        {"type": "user.custom_tool_result", "custom_tool_use_id": "sevt_old",
         "content": [{"type": "text", "text": STALE_RESULT}], "is_error": True},
        {"type": "user.interrupt"},
    ]
    assert any("没回复" in n for n in session.startup_notes)


# ---------- 一轮对话 ----------

def test_tool_round_trip():
    api = FakeManagedAPI([[
        thinking_started(), custom_tool_use("sevt_t1", "add_expense", LUNCH), model_request_end(),
        idle("requires_action", ["sevt_t1"]),
        agent_message("已记录。"), model_request_end(), usage_snapshot(300, 30), idle("end_turn"),
    ]])
    session, usage = start(api)
    turn(session, usage, "午饭35")

    first, result = api.sent()
    assert first[0] == {"type": "user.message", "content": [{"type": "text", "text": "午饭35"}]}
    assert result == [{"type": "user.custom_tool_result", "custom_tool_use_id": "sevt_t1",
                       "content": [{"type": "text", "text": result[0]["content"][0]["text"]}], "is_error": False}]
    assert json.loads(result[0]["content"][0]["text"])["amount"] == 35.0
    assert db.query_expenses()["count"] == 1  # 工具只执行了一次
    # 先打开流，再发消息：否则可能错过最早的事件
    kinds = [(r.method, r.path.rsplit("/", 1)[-1]) for r in api.requests]
    assert kinds.index(("GET", "stream")) < kinds.index(("POST", "events"))


def test_date_is_sent_once_per_start():
    api = FakeManagedAPI([reply("一。"), reply("二。")])
    session, usage = start(api)
    turn(session, usage, "一")
    turn(session, usage, "二")

    first, second = api.sent()
    # system.message 必须是请求里的最后一个事件（FakeManagedAPI 和真实服务端一样，放错位置返回 400）
    assert [e["type"] for e in first] == ["user.message", "system.message"]
    assert first[-1]["content"] == [{"type": "text", "text": managed_agent.date_context(date.today())}]
    assert [e["type"] for e in second] == ["user.message"]


def test_stream_requests_previews():
    api = FakeManagedAPI([reply("好。")])
    session, usage = start(api)
    turn(session, usage, "你好")
    stream, = api.calls("GET", "/stream")
    assert sorted(v for k, v in stream.query if k.startswith("event_deltas")) == ["agent.message", "agent.thinking"]


# ---------- 确认门（在本地执行） ----------

@pytest.fixture
def lunch_id():
    return db.add_expense(3500, "餐饮", "午饭", "2026-11-27")["id"]


def tool_turn(name: str, tool_input: dict):
    return [custom_tool_use("sevt_t1", name, tool_input), model_request_end(),
            idle("requires_action", ["sevt_t1"]), *reply("好的。")]


def tool_result(api):
    return api.sent()[1][0]


def test_approved_delete_runs(lunch_id):
    api = FakeManagedAPI([tool_turn("delete_expense", {"id": lunch_id})])
    previews = []
    session, usage = start(api, confirm=lambda p: previews.append(p) or True)
    turn(session, usage, "删掉午饭")
    assert previews == [f"将删除 #{lunch_id}：2026-11-27 餐饮 35.00 元「午饭」"]
    assert db.get_expense(lunch_id) is None
    assert tool_result(api)["is_error"] is False


def test_rejected_update_is_reported_as_error(lunch_id):
    api = FakeManagedAPI([tool_turn("update_expense", {"id": lunch_id, "amount": 38})])
    session, usage = start(api, confirm=lambda p: False)
    turn(session, usage, "午饭改成38")
    result = tool_result(api)
    assert result["is_error"] is True and result["content"][0]["text"] == REJECTED_BY_USER
    assert db.get_expense(lunch_id)["amount"] == 35.0


def test_invalid_dangerous_call_skips_confirmation():
    api = FakeManagedAPI([tool_turn("delete_expense", {"id": 999})])
    session, usage = start(api)  # no_confirm：问了就失败
    turn(session, usage, "删掉 999")
    result = tool_result(api)
    assert result["is_error"] is True and "不存在" in result["content"][0]["text"]


# ---------- 逐字显示：增量完整、只到一半、没有增量，全文都正好打印一次 ----------

@pytest.mark.parametrize("pieces", [
    ("已记录", "一笔午饭。"),  # 增量完整
    ("已记录",),  # 服务端丢掉了后面的增量
    (),  # 没有增量
])
def test_message_printed_exactly_once(capsys, pieces):
    full = "已记录一笔午饭。"
    api = FakeManagedAPI([[*message_preview("sevt_m1", *pieces), agent_message(full, id="sevt_m1"),
                           model_request_end(), usage_snapshot(100, 10), idle("end_turn")]])
    session, usage = start(api)
    capsys.readouterr()
    turn(session, usage, "午饭35")
    out = capsys.readouterr().out
    assert out.count(full) == 1 and out.count("已记录") == 1


def test_thinking_shown_once(capsys):
    api = FakeManagedAPI([[thinking_started("sevt_th"), {"type": "agent.thinking", "id": "sevt_th",
                                                          "processed_at": "2026-12-02T08:00:00Z"},
                           *reply("好。")]])
    session, usage = start(api)
    turn(session, usage, "你好")
    assert capsys.readouterr().out.count("思考中") == 1


# ---------- 用量：累计快照的差值 + 运行时间费 ----------

def test_usage_is_the_difference_between_snapshots():
    api = FakeManagedAPI([
        # 第一轮：两次模型请求，中间停在 requires_action 时也发了一个快照；以最后一个为准
        [custom_tool_use("sevt_t1", "query_expenses", {}), model_request_end(), usage_snapshot(1000, 50),
         idle("requires_action", ["sevt_t1"]),
         agent_message("没有记录。"), model_request_end(),
         usage_snapshot(2000, 80, cache_read=900, write_5m=100, active_seconds=4.5), idle("end_turn")],
        # 第二轮：从上一轮的累计值开始减
        reply("好。", usage=usage_snapshot(2500, 100, cache_read=1800, write_5m=100, active_seconds=6.0)),
    ])
    session, usage = start(api)
    turn(session, usage, "查一下")
    turn(session, usage, "好")

    first, second = usage.requests
    assert (first.input_tokens, first.output_tokens, first.cache_read_tokens, first.cache_write_tokens) == (
        2000, 80, 900, 100)
    assert first.model_requests == 2 and first.runtime_seconds == 4.5
    expected = (2 * estimate_cost(MODEL, 1000, 40, 450, 50) + 4.5 / 3600 * RUNTIME_USD_PER_HOUR)
    assert first.cost == pytest.approx(expected)

    assert (second.input_tokens, second.output_tokens, second.cache_read_tokens) == (500, 20, 900)
    assert second.model_requests == 1 and second.runtime_seconds == pytest.approx(1.5)


def test_resumed_session_counts_from_its_existing_usage():
    save_state(environment_id="env_1", agent_id="agent_1", session_id="sesn_1")
    old = _session("sesn_1", agent_version=1, usage={"input_tokens": 5000, "output_tokens": 300})
    api = FakeManagedAPI([reply("好。", usage=usage_snapshot(5400, 320))], sessions={"sesn_1": old})
    session, usage = start(api)
    turn(session, usage, "你好")
    assert (usage.requests[0].input_tokens, usage.requests[0].output_tokens) == (400, 20)


# ---------- 异常结束：不撤销，只提示 ----------

@pytest.mark.parametrize("events, message", [
    ([idle("end_turn", refusal=True)], "拒绝"),
    ([idle("retries_exhausted")], "重试"),
    ([session_error("model overloaded"), idle("end_turn")], "model overloaded"),
])
def test_abnormal_endings_only_warn(capsys, events, message):
    api = FakeManagedAPI([events])
    session, usage = start(api)
    turn(session, usage, "你好")
    assert message in capsys.readouterr().out


# ---------- Ctrl+C：先回复没回复的工具调用，再中断 ----------

def test_ctrl_c_during_confirmation(lunch_id):
    def press_ctrl_c(preview):
        raise KeyboardInterrupt

    api = FakeManagedAPI([
        [custom_tool_use("sevt_t1", "delete_expense", {"id": lunch_id}), model_request_end(),
         idle("requires_action", ["sevt_t1"])],
        [usage_snapshot(400, 40, active_seconds=2.0), idle("end_turn")],  # 中断后，新开一个流等它停下
    ])
    session, usage = start(api, confirm=press_ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        turn(session, usage, "删掉午饭")

    # 同一次发送：工具结果（未执行）+ 中断。session 停在 requires_action 时，单发中断之外的新消息会被拒绝
    assert api.sent()[-1] == [
        {"type": "user.custom_tool_result", "custom_tool_use_id": "sevt_t1",
         "content": [{"type": "text", "text": INTERRUPTED_RESULT}], "is_error": True},
        {"type": "user.interrupt"},
    ]
    assert db.get_expense(lunch_id) is not None  # 没有执行
    # 等待用的新流在发送之前打开，所以能收到中断后的 idle；本轮用量照样记上
    streams = [i for i, r in enumerate(api.requests) if r.path.endswith("/stream")]
    assert streams[1] < api.requests.index(api.calls("POST", "/events")[-1])
    assert usage.requests[0].input_tokens == 400


# ---------- /reset 和 /messages ----------

def test_reset_deletes_old_session_and_starts_a_new_one():
    api = FakeManagedAPI([reply("一。"), reply("二。")])
    session, usage = start(api)
    turn(session, usage, "一")
    old = session.session_id
    session.reset()

    assert api.calls("DELETE", f"/v1/sessions/{old}")
    assert session.session_id != old
    assert json.loads(state_path().read_text())["session_id"] == session.session_id
    turn(session, usage, "二")
    assert api.sent()[-1][-1]["type"] == "system.message"  # 新 session 要重新告诉它日期


def test_messages_come_from_the_event_history():
    save_state(environment_id="env_1", agent_id="agent_1", session_id="sesn_1")
    api = FakeManagedAPI(sessions={"sesn_1": _session("sesn_1", agent_version=1)}, history=[
        {"type": "user.message", "id": "sevt_1", "processed_at": "2026-12-02T08:00:00Z",
         "content": [{"type": "text", "text": "午饭35"}]},
        custom_tool_use("sevt_t1", "add_expense", LUNCH),
        {"type": "user.custom_tool_result", "id": "sevt_2", "processed_at": "2026-12-02T08:00:01Z",
         "custom_tool_use_id": "sevt_t1", "content": [{"type": "text", "text": "{}"}], "is_error": False},
        model_request_end(),
        agent_message("已记录。"),
        idle("end_turn"),
    ])
    session, _ = start(api)
    assert [m["role"] for m in session.messages] == ["user", "assistant", "user", "assistant"]
