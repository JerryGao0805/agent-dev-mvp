"""工具层 + 存储层的单元测试。不调用 API，不花钱。

直接调用 execute_tool —— 也就是模拟「模型发来一个 tool_use」，检查返回给模型的内容。
"""

import json
from datetime import date

import pytest

from ledger_agent import db
from ledger_agent.tools import TOOL_SCHEMAS, describe_action, execute_tool, requires_confirmation


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """每个测试使用独立的临时数据库，互不干扰，也不会碰到真实账本。"""
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path / "test.db"))


def call(name: str, **tool_input):
    """调用工具并断言成功，返回解析后的 JSON。"""
    content, is_error = execute_tool(name, tool_input)
    assert not is_error, content
    return json.loads(content)


def call_error(name: str, **tool_input) -> str:
    """调用工具并断言失败，返回错误信息。"""
    content, is_error = execute_tool(name, tool_input)
    assert is_error, content
    return content


# ---------- add_expense ----------

def test_add_expense_returns_record():
    record = call("add_expense", amount=35, category="餐饮", note="午饭", date="2026-11-20")
    assert record == {"id": 1, "date": "2026-11-20", "category": "餐饮", "amount": 35.0, "note": "午饭"}


def test_add_expense_defaults_to_today():
    record = call("add_expense", amount=12.5, category="交通", note="地铁")
    assert record["date"] == date.today().isoformat()


@pytest.mark.parametrize("amount", [-50, 0, "35", True, None])
def test_add_expense_rejects_bad_amount(amount):
    call_error("add_expense", amount=amount, category="餐饮", note="x")


def test_add_expense_rejects_unknown_category():
    msg = call_error("add_expense", amount=10, category="零食", note="薯片")
    assert "category" in msg


def test_add_expense_rejects_bad_date():
    call_error("add_expense", amount=10, category="餐饮", note="x", date="11/20")


@pytest.mark.parametrize("note", [123, ["午饭"], None])
def test_add_expense_requires_string_note(note):
    """开了 eager_input_streaming 后服务端不再校验参数，类型错误要在这里拦下，不能 str() 强转。"""
    call_error("add_expense", amount=10, category="餐饮", note=note)


def test_non_object_input_is_rejected():
    content, is_error = execute_tool("add_expense", ["not", "a", "dict"])
    assert is_error and "JSON 对象" in content


# ---------- 金额精度 ----------

def test_amounts_sum_exactly():
    """0.1 + 0.2 在浮点数里不等于 0.3；存整数分可以保证统计精确。"""
    call("add_expense", amount=0.1, category="其他", note="a", date="2026-11-01")
    call("add_expense", amount=0.2, category="其他", note="b", date="2026-11-01")
    summary = call("summarize_expenses", start_date="2026-11-01", end_date="2026-11-30", group_by="category")
    assert summary["total"] == 0.3


# ---------- query_expenses ----------

@pytest.fixture
def sample_data():
    call("add_expense", amount=35, category="餐饮", note="午饭", date="2026-11-20")
    call("add_expense", amount=28, category="交通", note="打车", date="2026-11-20")
    call("add_expense", amount=18, category="餐饮", note="咖啡", date="2026-11-21")
    call("add_expense", amount=199, category="购物", note="耳机", date="2026-10-05")


def test_query_all_sorted_newest_first(sample_data):
    result = call("query_expenses")
    assert result["count"] == 4
    assert result["total"] == 280.0
    assert [r["note"] for r in result["records"]] == ["咖啡", "打车", "午饭", "耳机"]


def test_query_filters(sample_data):
    assert call("query_expenses", category="餐饮")["total"] == 53.0
    assert call("query_expenses", keyword="咖啡")["count"] == 1
    in_nov = call("query_expenses", start_date="2026-11-01", end_date="2026-11-30")
    assert in_nov["count"] == 3


def test_query_limit_keeps_accurate_totals(sample_data):
    """明细被 limit 截断时，count / total 仍然统计全部匹配记录。"""
    result = call("query_expenses", limit=2)
    assert len(result["records"]) == 2
    assert result["count"] == 4
    assert result["total"] == 280.0
    assert result["truncated"] is True


def test_query_rejects_reversed_range():
    call_error("query_expenses", start_date="2026-11-30", end_date="2026-11-01")


# ---------- summarize_expenses ----------

def test_summarize_by_category_sorted_by_total(sample_data):
    s = call("summarize_expenses", start_date="2026-11-01", end_date="2026-11-30", group_by="category")
    assert s["groups"] == [
        {"group": "餐饮", "total": 53.0, "count": 2},
        {"group": "交通", "total": 28.0, "count": 1},
    ]
    assert s["total"] == 81.0
    assert s["count"] == 3


def test_summarize_by_day(sample_data):
    s = call("summarize_expenses", start_date="2026-11-20", end_date="2026-11-21", group_by="day")
    assert [(g["group"], g["total"]) for g in s["groups"]] == [("2026-11-20", 63.0), ("2026-11-21", 18.0)]


def test_summarize_by_month(sample_data):
    s = call("summarize_expenses", start_date="2026-10-01", end_date="2026-11-30", group_by="month")
    assert [(g["group"], g["total"]) for g in s["groups"]] == [("2026-10", 199.0), ("2026-11", 81.0)]


def test_summarize_empty_range():
    s = call("summarize_expenses", start_date="2026-01-01", end_date="2026-01-31", group_by="category")
    assert s["groups"] == [] and s["total"] == 0


def test_summarize_requires_dates():
    call_error("summarize_expenses", group_by="category")


def test_summarize_rejects_bad_group_by():
    call_error("summarize_expenses", start_date="2026-11-01", end_date="2026-11-30", group_by="week")


# ---------- delete_expense / update_expense ----------

@pytest.fixture
def lunch():
    return call("add_expense", amount=35, category="餐饮", note="午饭", date="2026-11-27")


def test_delete_expense(lunch):
    result = call("delete_expense", id=lunch["id"])
    assert result["deleted"] == lunch
    assert db.get_expense(lunch["id"]) is None


def test_delete_missing_record():
    assert "不存在" in call_error("delete_expense", id=999)


@pytest.mark.parametrize("bad_id", [0, -1, "1", True, None, 1.5])
def test_rejects_bad_id(bad_id):
    call_error("delete_expense", id=bad_id)
    call_error("update_expense", id=bad_id, note="x")


def test_update_expense_returns_before_and_after(lunch):
    result = call("update_expense", id=lunch["id"], amount=38, note="午餐")
    assert result["before"] == lunch
    assert result["after"] == {**lunch, "amount": 38.0, "note": "午餐"}
    assert db.get_expense(lunch["id"])["amount"] == 38.0


def test_update_requires_at_least_one_field(lunch):
    assert "至少" in call_error("update_expense", id=lunch["id"])


def test_update_validates_fields(lunch):
    call_error("update_expense", id=lunch["id"], amount=-5)
    call_error("update_expense", id=lunch["id"], category="零食")
    call_error("update_expense", id=lunch["id"], date="昨天")
    assert db.get_expense(lunch["id"]) == lunch  # 校验失败时什么都没改


# ---------- 确认预览 ----------

def test_only_mutating_tools_require_confirmation():
    assert requires_confirmation("delete_expense")
    assert requires_confirmation("update_expense")
    assert not requires_confirmation("add_expense")
    assert not requires_confirmation("query_expenses")


def test_delete_preview(lunch):
    preview, is_error = describe_action("delete_expense", {"id": lunch["id"]})
    assert not is_error
    assert preview == f"将删除 #{lunch['id']}：2026-11-27 餐饮 35.00 元「午饭」"


def test_update_preview_shows_each_change(lunch):
    preview, is_error = describe_action("update_expense", {"id": lunch["id"], "amount": 38, "note": "午餐"})
    assert not is_error
    assert "金额 35.00 → 38.00" in preview and "备注 午饭 → 午餐" in preview
    assert "分类" not in preview  # 没改的字段不出现


def test_preview_errors_instead_of_raising():
    """参数不合法或记录不存在时，预览返回错误（调用方据此跳过确认，直接告诉模型）。"""
    assert describe_action("delete_expense", {"id": 999})[1] is True
    assert describe_action("update_expense", {"id": 1})[1] is True
    assert describe_action("delete_expense", "garbage")[1] is True


# ---------- 分发 & schema ----------

def test_unknown_tool():
    msg = call_error("delete_everything")
    assert "delete_everything" in msg


def test_every_schema_has_a_handler():
    """TOOL_SCHEMAS（给模型看的）和实际实现必须一一对应。"""
    for schema in TOOL_SCHEMAS:
        content, _ = execute_tool(schema["name"], {})
        assert "不存在名为" not in content, schema["name"]


def test_every_schema_streams_input_eagerly():
    """流式请求带自定义工具时的默认做法：每个工具都开 eager_input_streaming。"""
    assert all(schema.get("eager_input_streaming") is True for schema in TOOL_SCHEMAS)
