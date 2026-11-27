"""工具层 + 存储层的单元测试。不调用 API，不花钱。

直接调用 execute_tool —— 也就是模拟「模型发来一个 tool_use」，检查返回给模型的内容。
"""

import json
from datetime import date

import pytest

from ledger_agent.tools import TOOL_SCHEMAS, execute_tool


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


# ---------- 分发 & schema ----------

def test_unknown_tool():
    msg = call_error("delete_everything")
    assert "delete_everything" in msg


def test_every_schema_has_a_handler():
    """TOOL_SCHEMAS（给模型看的）和实际实现必须一一对应。"""
    for schema in TOOL_SCHEMAS:
        content, _ = execute_tool(schema["name"], {})
        assert "不存在" not in content, schema["name"]
