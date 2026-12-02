"""阶段 2 的工具：用 @beta_tool 从函数签名生成 schema，交给 Tool Runner 调用。

和阶段 1 的 TOOL_SCHEMAS（手写 JSON Schema）对比：
- schema 不用手写：类型注解 → JSON Schema（Literal → enum，Field(gt=0) → exclusiveMinimum，
  有默认值 → 可选参数），docstring 正文 → 工具的 description，Args 段 → 每个参数的 description。
- 参数由 pydantic 自动校验，但有两处要自己补：
  1. 默认的宽松模式会把字符串 "35" 甚至 True 转成数字 → 数值参数一律 strict=True。
  2. 校验失败时 SDK 只告诉模型「Invalid arguments for function X」，模型不知道哪里错了
     → ReadableErrorsTool 把具体的字段和原因写回去，模型才能自己改对。
- 业务逻辑不重写：函数体全部转给阶段 1 的 execute_tool / describe_action。
  两个版本的差别只在「循环由谁来跑、工具怎么接进循环」。
- 确认门放在工具函数里面：runner 只在你不插手时自动执行工具，函数体就是执行前的最后一道关。
"""

from collections.abc import Callable
from typing import Annotated, Literal

import pydantic
from anthropic.lib.tools import BetaFunctionTool, ToolError
from pydantic import Field

from . import db
from .tools import REJECTED_BY_USER, describe_action, execute_tool, requires_confirmation

Category = Literal[tuple(db.CATEGORIES)]
GroupBy = Literal["category", "day", "month"]
# strict=True：整数和小数都接受，但字符串 "35"、布尔值 True 会被拒绝（宽松模式下 True 会变成 1.0 元）
Amount = Annotated[float, Field(gt=0, strict=True)]
ExpenseId = Annotated[int, Field(ge=1, strict=True)]


# ---------- 把 pydantic 的校验错误还给模型 ----------

def _describe_validation_error(err: pydantic.ValidationError) -> str:
    parts = []
    for item in err.errors():
        field = ".".join(str(x) for x in item["loc"]) or "参数"
        detail = f"{field}：{item['msg']}"
        if not item["type"].startswith("missing"):  # 缺参数时 input 是整个参数对象，不用再打印一遍
            detail += f"（收到 {item['input']!r}）"
        parts.append(detail)
    return "参数错误：" + "；".join(parts)


class ReadableErrorsTool(BetaFunctionTool):
    """和 @beta_tool 生成的工具一样，只是校验失败时把具体原因交给模型。

    SDK 的 call() 把 pydantic.ValidationError 包成 ValueError("Invalid arguments for function X")，
    原始错误在 __cause__ 里。改成抛 ToolError：runner 会把它的文字原样作为 is_error 结果交给模型，
    也不会像普通异常那样在终端打印一整段堆栈。
    """

    def call(self, input: object):
        try:
            return super().call(input)
        except ValueError as e:
            if isinstance(e.__cause__, pydantic.ValidationError):
                raise ToolError(_describe_validation_error(e.__cause__)) from e
            raise


def ledger_tool(func) -> ReadableErrorsTool:
    """代替 @beta_tool 的装饰器。"""
    return ReadableErrorsTool(func)


# ---------- 转给阶段 1 的业务逻辑 ----------

def _dispatch(name: str, args: dict, confirm: Callable[[str], bool]) -> str:
    """执行一个工具调用，流程和阶段 1 的 _run_tool 相同；预期内的失败一律抛 ToolError。"""
    args = {k: v for k, v in args.items() if v is not None}  # 没传的可选参数（None）不往下传
    if requires_confirmation(name):
        preview, is_error = describe_action(name, args)
        if is_error:
            raise ToolError(preview)  # 参数不合法或记录不存在：不打扰用户
        if not confirm(preview):
            raise ToolError(REJECTED_BY_USER)
    content, is_error = execute_tool(name, args)
    if is_error:
        raise ToolError(content)
    return content


def make_runner_tools(confirm: Callable[[str], bool]) -> list[ReadableErrorsTool]:
    """生成 5 个工具。confirm 通过闭包注入：危险操作执行前问用户，测试时可以换成假的。"""

    @ledger_tool
    def add_expense(amount: Amount, category: Category, note: str, date: str | None = None) -> str:
        """记录一笔支出。当用户描述了一笔已经发生的花费时调用，例如「午饭35」「昨天打车花了28块」。如果一句话里包含多笔支出，对每一笔分别调用一次。返回新记录（含 id）。

        Args:
            amount: 金额，单位：元，必须大于 0，例如 35 或 12.5
            category: 支出分类。拿不准时用「其他」
            note: 简短备注，例如「午饭」「打车去公司」
            date: 支出发生的日期，格式 YYYY-MM-DD。省略则默认为今天
        """
        return _dispatch("add_expense", dict(amount=amount, category=category, note=note, date=date), confirm)

    @ledger_tool
    def query_expenses(
        start_date: str | None = None,
        end_date: str | None = None,
        category: Category | None = None,
        keyword: str | None = None,
        limit: Annotated[int, Field(strict=True)] = 20,
    ) -> str:
        """查询支出明细记录。当用户想看「具体是哪几笔账」时调用，例如「今天记了什么」「上周买了哪些东西」「找一下和咖啡有关的记录」。所有参数都是可选的过滤条件。返回匹配的记录（按日期倒序，最多 limit 条，每条含 id），以及全部匹配记录的总笔数 count 和总金额 total。如果用户只关心合计数字或分类占比，优先使用 summarize_expenses。

        Args:
            start_date: 起始日期（含），格式 YYYY-MM-DD
            end_date: 结束日期（含），格式 YYYY-MM-DD
            category: 只看某个分类
            keyword: 在备注中模糊匹配的关键词
            limit: 最多返回多少条明细，默认 20，最大 200
        """
        args = dict(start_date=start_date, end_date=end_date, category=category, keyword=keyword, limit=limit)
        return _dispatch("query_expenses", args, confirm)

    @ledger_tool
    def summarize_expenses(start_date: str, end_date: str, group_by: GroupBy) -> str:
        """汇总一段时间内的支出合计，可按分类、按天或按月分组。当用户问「一共花了多少」「各类占多少」「每天/每月花了多少」时调用；需要对比两个时间段时，对每个时间段各调用一次。金额由数据库精确计算，请直接使用返回的数字，不要自己重新计算。

        Args:
            start_date: 起始日期（含），格式 YYYY-MM-DD
            end_date: 结束日期（含），格式 YYYY-MM-DD
            group_by: 分组方式：category=按分类，day=按天，month=按月
        """
        args = dict(start_date=start_date, end_date=end_date, group_by=group_by)
        return _dispatch("summarize_expenses", args, confirm)

    @ledger_tool
    def delete_expense(id: ExpenseId) -> str:
        """删除一笔已记录的支出。当用户明确要求删除某笔记录时调用，例如「删掉刚才那笔午饭」「昨天那笔打车记错了，删了吧」。需要记录的 id：如果还不知道 id，先用 query_expenses 查出来；如果有多笔记录都可能匹配，先问用户是哪一笔，不要猜。调用后系统会自动向用户展示这笔记录并请求确认，你不需要在对话里再问一遍「确定吗」。如果结果显示用户拒绝了，告诉用户未执行即可，不要重试。

        Args:
            id: 要删除的记录 id
        """
        return _dispatch("delete_expense", dict(id=id), confirm)

    @ledger_tool
    def update_expense(
        id: ExpenseId,
        amount: Amount | None = None,
        category: Category | None = None,
        note: str | None = None,
        date: str | None = None,
    ) -> str:
        """修改一笔已记录的支出的金额、分类、备注或日期。当用户要求更正某笔记录时调用，例如「把打车那笔改成 30」「午饭那笔的分类应该是娱乐」。只传需要修改的字段，至少传一个。需要记录的 id：如果还不知道 id，先用 query_expenses 查出来；如果有多笔记录都可能匹配，先问用户是哪一笔，不要猜。调用后系统会自动向用户展示这笔记录并请求确认，你不需要在对话里再问一遍「确定吗」。如果结果显示用户拒绝了，告诉用户未执行即可，不要重试。

        Args:
            id: 要修改的记录 id
            amount: 新金额，单位：元，必须大于 0
            category: 新分类
            note: 新备注
            date: 新日期，格式 YYYY-MM-DD
        """
        args = dict(id=id, amount=amount, category=category, note=note, date=date)
        return _dispatch("update_expense", args, confirm)

    return [add_expense, query_expenses, summarize_expenses, delete_expense, update_expense]
