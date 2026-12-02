"""阶段 2 工具层的测试：@beta_tool 生成的 schema、可读的校验错误、确认门。不调用 API。

tool.call(input) 就是 runner 收到一个 tool_use 后做的事。
"""

import json
import re

import pytest
from anthropic.lib.tools import ToolError

from ledger_agent import db
from ledger_agent.runner_tools import make_runner_tools
from ledger_agent.tools import REJECTED_BY_USER, TOOL_SCHEMAS


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("LEDGER_DB_PATH", str(tmp_path / "test.db"))


def no_confirm(preview):
    pytest.fail(f"这个测试不应该请求确认，却收到了：{preview}")


def tools(confirm=no_confirm) -> dict:
    return {t.name: t for t in make_runner_tools(confirm)}


def call_error(tool, tool_input) -> str:
    with pytest.raises(ToolError) as exc:
        tool.call(tool_input)
    return str(exc.value)


# ---------- 自动生成的 schema ----------

def test_generated_schemas_match_stage_1():
    """两个版本给模型看的工具必须一样，对比才公平：名称、描述、参数、必填项都一致。"""
    def norm(s):
        return re.sub(r"\s+", "", s)  # docstring 解析会调整换行，只比较文字

    stage1 = {s["name"]: s for s in TOOL_SCHEMAS}
    generated = {t.name: t.to_dict() for t in make_runner_tools(no_confirm)}
    assert generated.keys() == stage1.keys()
    for name, d in generated.items():
        s1 = stage1[name]["input_schema"]
        assert norm(d["description"]) == norm(stage1[name]["description"]), name
        assert d["input_schema"]["properties"].keys() == s1["properties"].keys(), name
        assert set(d["input_schema"].get("required", [])) == set(s1["required"]), name


def test_type_hints_become_schema_constraints():
    props = tools()["add_expense"].to_dict()["input_schema"]["properties"]
    assert props["category"]["enum"] == db.CATEGORIES  # Literal → enum
    assert props["amount"]["exclusiveMinimum"] == 0  # Field(gt=0) → exclusiveMinimum
    assert props["amount"]["description"].startswith("金额")  # docstring 的 Args 段 → 参数描述


# ---------- 校验错误要让模型看得懂 ----------

def test_validation_errors_name_the_field():
    msg = call_error(tools()["add_expense"], {"amount": -5, "category": "零食", "note": "x"})
    assert "Invalid arguments" not in msg  # SDK 原本只给这一句
    assert "amount" in msg and "-5" in msg
    assert "category" in msg and "零食" in msg


@pytest.mark.parametrize("amount", ["35", True])
def test_amount_is_strict(amount):
    """宽松模式会把 "35" 和 True（=1.0 元）当成数字，和阶段 1 的行为不一致。"""
    call_error(tools()["add_expense"], {"amount": amount, "category": "餐饮", "note": "x"})


def test_business_rules_come_from_stage_1():
    """类型对了但业务上不合法（日期格式），由阶段 1 的 execute_tool 拦下，同样变成 ToolError。"""
    msg = call_error(tools()["add_expense"], {"amount": 10, "category": "餐饮", "note": "x", "date": "11/20"})
    assert "date" in msg


def test_successful_call_returns_json():
    record = json.loads(tools()["add_expense"].call(
        {"amount": 35, "category": "餐饮", "note": "午饭", "date": "2026-11-27"}))
    assert record["amount"] == 35.0 and record["id"] == 1


def test_optional_none_means_not_provided():
    """模型可能把没用到的可选参数显式传成 null：等同于没传。"""
    tools()["add_expense"].call({"amount": 35, "category": "餐饮", "note": "午饭"})
    result = json.loads(tools()["query_expenses"].call({"category": None, "keyword": None}))
    assert result["count"] == 1


# ---------- 确认门 ----------

@pytest.fixture
def lunch_id():
    return db.add_expense(3500, "餐饮", "午饭", "2026-11-27")["id"]


def test_approved_delete_runs(lunch_id):
    previews = []
    tools(lambda p: previews.append(p) or True)["delete_expense"].call({"id": lunch_id})
    assert previews == [f"将删除 #{lunch_id}：2026-11-27 餐饮 35.00 元「午饭」"]
    assert db.get_expense(lunch_id) is None


def test_rejected_update_raises_tool_error(lunch_id):
    msg = call_error(tools(lambda p: False)["update_expense"], {"id": lunch_id, "amount": 38})
    assert msg == REJECTED_BY_USER
    assert db.get_expense(lunch_id)["amount"] == 35.0


def test_invalid_dangerous_call_skips_confirmation():
    assert "不存在" in call_error(tools()["delete_expense"], {"id": 999})
