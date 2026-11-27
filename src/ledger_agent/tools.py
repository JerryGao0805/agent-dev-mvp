"""工具层：给模型看的工具定义（JSON Schema）+ 真正执行工具的代码。

模型只能看到 TOOL_SCHEMAS 里的 name / description / input_schema，
它完全依靠 description 判断「什么时候该调用哪个工具」，所以描述要写清楚触发条件。

execute_tool 是模型和真实世界之间的边界：模型给出的参数不可信，必须在这里校验。
"""

import json
from datetime import date as _date

from . import db

TOOL_SCHEMAS = [
    {
        "name": "add_expense",
        "description": (
            "记录一笔支出。当用户描述了一笔已经发生的花费时调用，"
            "例如「午饭35」「昨天打车花了28块」。"
            "如果一句话里包含多笔支出，对每一笔分别调用一次。返回新记录（含 id）。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "amount": {
                    "type": "number",
                    "description": "金额，单位：元，必须大于 0，例如 35 或 12.5",
                },
                "category": {
                    "type": "string",
                    "enum": db.CATEGORIES,
                    "description": "支出分类。拿不准时用「其他」",
                },
                "note": {
                    "type": "string",
                    "description": "简短备注，例如「午饭」「打车去公司」",
                },
                "date": {
                    "type": "string",
                    "description": "支出发生的日期，格式 YYYY-MM-DD。省略则默认为今天",
                },
            },
            "required": ["amount", "category", "note"],
        },
    },
    {
        "name": "query_expenses",
        "description": (
            "查询支出明细记录。当用户想看「具体是哪几笔账」时调用，"
            "例如「今天记了什么」「上周买了哪些东西」「找一下和咖啡有关的记录」。"
            "所有参数都是可选的过滤条件。返回匹配的记录（按日期倒序，最多 limit 条），"
            "以及全部匹配记录的总笔数 count 和总金额 total。"
            "如果用户只关心合计数字或分类占比，优先使用 summarize_expenses。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "start_date": {
                    "type": "string",
                    "description": "起始日期（含），格式 YYYY-MM-DD",
                },
                "end_date": {
                    "type": "string",
                    "description": "结束日期（含），格式 YYYY-MM-DD",
                },
                "category": {
                    "type": "string",
                    "enum": db.CATEGORIES,
                    "description": "只看某个分类",
                },
                "keyword": {
                    "type": "string",
                    "description": "在备注中模糊匹配的关键词",
                },
                "limit": {
                    "type": "integer",
                    "description": "最多返回多少条明细，默认 20，最大 200",
                },
            },
            "required": [],
        },
    },
    {
        "name": "summarize_expenses",
        "description": (
            "汇总一段时间内的支出合计，可按分类、按天或按月分组。"
            "当用户问「一共花了多少」「各类占多少」「每天/每月花了多少」时调用；"
            "需要对比两个时间段时，对每个时间段各调用一次。"
            "金额由数据库精确计算，请直接使用返回的数字，不要自己重新计算。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "start_date": {
                    "type": "string",
                    "description": "起始日期（含），格式 YYYY-MM-DD",
                },
                "end_date": {
                    "type": "string",
                    "description": "结束日期（含），格式 YYYY-MM-DD",
                },
                "group_by": {
                    "type": "string",
                    "enum": ["category", "day", "month"],
                    "description": "分组方式：category=按分类，day=按天，month=按月",
                },
            },
            "required": ["start_date", "end_date", "group_by"],
        },
    },
]


class ToolInputError(ValueError):
    """模型传来的参数不合法。错误信息会原样返回给模型，让它自己修正。"""


# ---------- 参数校验 ----------

def _require_date(tool_input: dict, field: str) -> str:
    value = tool_input.get(field)
    if value is None:
        raise ToolInputError(f"缺少必填参数 {field}")
    return _parse_date(value, field)


def _optional_date(tool_input: dict, field: str) -> str | None:
    value = tool_input.get(field)
    return None if value is None else _parse_date(value, field)


def _parse_date(value: object, field: str) -> str:
    try:
        return _date.fromisoformat(str(value)).isoformat()
    except ValueError:
        raise ToolInputError(f"{field} 必须是 YYYY-MM-DD 格式的日期，收到：{value!r}") from None


def _optional_category(tool_input: dict) -> str | None:
    category = tool_input.get("category")
    if category is not None and category not in db.CATEGORIES:
        raise ToolInputError(f"category 必须是 {db.CATEGORIES} 之一，收到：{category!r}")
    return category


# ---------- 工具实现 ----------

def _add_expense(tool_input: dict) -> dict:
    amount = tool_input.get("amount")
    # bool 是 int 的子类，要单独排除
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise ToolInputError(f"amount 必须是数字，收到：{amount!r}")
    if amount <= 0:
        raise ToolInputError(f"amount 必须大于 0，收到：{amount}。本工具只记录支出。")

    category = _optional_category(tool_input)
    if category is None:
        raise ToolInputError("缺少必填参数 category")

    note = str(tool_input.get("note", "")).strip()
    expense_date = _optional_date(tool_input, "date") or _date.today().isoformat()

    return db.add_expense(
        amount_cents=round(amount * 100),
        category=category,
        note=note,
        date=expense_date,
    )


def _query_expenses(tool_input: dict) -> dict:
    start = _optional_date(tool_input, "start_date")
    end = _optional_date(tool_input, "end_date")
    if start and end and start > end:
        raise ToolInputError(f"start_date（{start}）不能晚于 end_date（{end}）")

    limit = tool_input.get("limit", 20)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ToolInputError(f"limit 必须是正整数，收到：{limit!r}")

    return db.query_expenses(
        start_date=start,
        end_date=end,
        category=_optional_category(tool_input),
        keyword=tool_input.get("keyword") or None,
        limit=min(limit, 200),
    )


def _summarize_expenses(tool_input: dict) -> dict:
    start = _require_date(tool_input, "start_date")
    end = _require_date(tool_input, "end_date")
    if start > end:
        raise ToolInputError(f"start_date（{start}）不能晚于 end_date（{end}）")

    group_by = tool_input.get("group_by")
    if group_by not in ("category", "day", "month"):
        raise ToolInputError(f"group_by 必须是 category / day / month 之一，收到：{group_by!r}")

    return db.summarize_expenses(start, end, group_by)


_HANDLERS = {
    "add_expense": _add_expense,
    "query_expenses": _query_expenses,
    "summarize_expenses": _summarize_expenses,
}


def execute_tool(name: str, tool_input: dict) -> tuple[str, bool]:
    """执行一个工具，返回 (给模型看的结果文本, 是否出错)。

    这里永远不抛异常：任何错误都转成文字交给模型（对应 tool_result 的 is_error=True），
    模型看到错误后通常会自己修正参数重试，或者向用户解释。
    """
    handler = _HANDLERS.get(name)
    if handler is None:
        return f"错误：不存在名为 {name!r} 的工具", True
    try:
        result = handler(tool_input)
    except ToolInputError as e:
        return f"参数错误：{e}", True
    except Exception as e:  # 工具自身的 bug 或数据库错误：报告给模型，而不是让整个 agent 崩溃
        return f"工具执行失败：{type(e).__name__}: {e}", True
    return json.dumps(result, ensure_ascii=False), False
