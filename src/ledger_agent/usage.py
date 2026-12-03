"""Token 用量统计与费用估算。

API 是无状态的，每次请求都要重发完整的对话历史，所以输入一轮比一轮大。
prompt caching 让重复的前缀按很低的价格读取——这里把每次请求的用量记下来，
就能看到缓存读了多少、写了多少、比不缓存省了多少。

开了缓存之后，usage.input_tokens 只统计「缓存断点之后」的部分，完整的输入是：
    cache_read_input_tokens + cache_creation_input_tokens + input_tokens

注意：统计和对话历史是两本账。一轮被撤销时 messages 会回滚，但已经花掉的钱不会退回，
所以被撤销的轮次照样计入这里。
"""

import unicodedata
from dataclasses import dataclass

# 每百万 token 的美元价格。来源：https://platform.claude.com/docs/en/about-claude/pricing（2026-12-01 核对）
PRICES_PER_MTOK = {
    "claude-haiku-5-5": {
        "input": 0.10, "output": 0.50,
        "cache_read": 0.01,  # 0.1 倍
        "cache_write_5m": 0.125,  # 1.25 倍
        "cache_write_1h": 0.20,  # 2 倍
        # Haiku 5.5 按提示长度分两档：一个请求的提示（含缓存读和缓存写）超过 100K tokens 时，
        # 这个请求的所有 token（包括输出）都按高一档计价。每个请求单独判断。
        "long_prompt": {
            "threshold": 100_000,
            "input": 0.50, "output": 2.50, "cache_read": 0.05, "cache_write_5m": 0.625, "cache_write_1h": 1.00,
        },
    },
    "claude-opus-5-5": {
        "input": 4.00, "output": 20.00,
        "cache_read": 0.20,  # Opus 5.5 的缓存读取是原价的 0.05 倍（多数模型是 0.1 倍）
        "cache_write_5m": 5.00,  # 1.25 倍
        "cache_write_1h": 8.00,  # 2 倍
    },
    # 以下是 Opus 5.5 的服务端回退（fallbacks="default"）可能换用的模型，回退那次尝试按它们的价格计费
    "claude-opus-5": {
        "input": 5.00, "output": 25.00, "cache_read": 0.50, "cache_write_5m": 6.25, "cache_write_1h": 10.00,
    },
    "claude-opus-4-8": {
        "input": 5.00, "output": 25.00, "cache_read": 0.50, "cache_write_5m": 6.25, "cache_write_1h": 10.00,
    },
}

# 阶段 3（Managed Agents）在 token 之外还按 session 运行时间计费：只算 running 状态，精确到毫秒；
# idle（等你发消息、等你确认工具调用）不计费。来源同上价格页的 Claude Managed Agents pricing 一节。
RUNTIME_USD_PER_HOUR = 0.08


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_5m_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
) -> float | None:
    """按价格表估算一次尝试的美元费用；价格表里没有这个模型时返回 None。"""
    price = PRICES_PER_MTOK.get(model)
    if price is None:
        return None
    long_prompt = price.get("long_prompt")
    prompt_tokens = input_tokens + cache_read_tokens + cache_write_5m_tokens + cache_write_1h_tokens
    if long_prompt and prompt_tokens > long_prompt["threshold"]:
        price = long_prompt
    return (
        input_tokens * price["input"]
        + output_tokens * price["output"]
        + cache_read_tokens * price["cache_read"]
        + cache_write_5m_tokens * price["cache_write_5m"]
        + cache_write_1h_tokens * price["cache_write_1h"]
    ) / 1_000_000


@dataclass
class _Attempt:
    """一次尝试（没有回退时就是整个请求）的用量。"""
    model: str
    uncached: int
    output: int
    cache_read: int
    write_5m: int
    write_1h: int

    @property
    def total_input(self) -> int:
        return self.uncached + self.cache_read + self.write_5m + self.write_1h

    def cost(self) -> float | None:
        return estimate_cost(self.model, self.uncached, self.output, self.cache_read, self.write_5m, self.write_1h)

    def cost_without_cache(self) -> float | None:
        # 同样的 token 如果全部按原价计费要花多少：直接换算，不用真的再跑一次
        return estimate_cost(self.model, self.total_input, self.output)


def _attempt(model: str, u) -> _Attempt:
    """u 是顶层 usage 或 usage.iterations 里的一项，字段名相同。"""
    write_total = getattr(u, "cache_creation_input_tokens", None) or 0
    breakdown = getattr(u, "cache_creation", None)  # 按 TTL 拆分的缓存写入
    write_5m = (breakdown.ephemeral_5m_input_tokens or 0) if breakdown else 0
    write_1h = (breakdown.ephemeral_1h_input_tokens or 0) if breakdown else 0
    if write_5m + write_1h == 0:
        write_5m = write_total  # 没有拆分信息时，按 5 分钟的价格算
    return _Attempt(
        model=model,
        uncached=u.input_tokens or 0,
        output=u.output_tokens or 0,
        cache_read=getattr(u, "cache_read_input_tokens", None) or 0,
        write_5m=write_5m,
        write_1h=write_1h,
    )


def _sum_or_none(values: list[float | None]) -> float | None:
    return None if None in values else sum(values)


@dataclass
class RequestUsage:
    turn: int
    model: str  # 最终产出回复的模型
    input_tokens: int  # 未缓存的输入（缓存断点之后的部分）
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int  # 计费用的总数，已经包含思考 token
    thinking_tokens: int | None  # output_tokens 里思考用掉的部分；API 没给时为 None
    cost: float | None  # None 表示有模型不在价格表里
    cost_without_cache: float | None  # 同样的 token 全部按原价计费时的费用
    fallback: bool  # 这次请求是否经过了服务端回退
    # 阶段 3 拿不到每次请求的用量，只有整个 session 的累计值，所以一条记录是「一轮的合计」：
    model_requests: int = 1  # 这条记录合计了几次模型请求
    runtime_seconds: float = 0.0  # session 运行时间（阶段 3 才有，已经计入 cost）

    @property
    def total_input(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def hit_rate(self) -> float:
        """缓存命中率：完整输入里有多少是从缓存读的。"""
        return self.cache_read_tokens / self.total_input if self.total_input else 0.0


def usage_from_response(response, turn: int, requested_model: str) -> RequestUsage:
    """从一次回复里提取用量并计价。

    发生服务端回退时，顶层 usage 只统计「最终产出回复的那次尝试」，
    每次尝试的真实用量在 usage.iterations 里，要逐项按各自模型的价格计价再求和。
    """
    u = response.usage
    details = getattr(u, "output_tokens_details", None)
    iterations = getattr(u, "iterations", None) or []

    if iterations:
        # type="message" 是原本请求的模型那次尝试，它的 model 字段可能为空
        attempts = [_attempt(getattr(it, "model", None) or requested_model, it) for it in iterations]
    else:
        attempts = [_attempt(response.model, u)]

    return RequestUsage(
        turn=turn,
        model=response.model,
        input_tokens=sum(a.uncached for a in attempts),
        cache_read_tokens=sum(a.cache_read for a in attempts),
        cache_write_tokens=sum(a.write_5m + a.write_1h for a in attempts),
        output_tokens=sum(a.output for a in attempts),
        thinking_tokens=details.thinking_tokens if details else None,
        cost=_sum_or_none([a.cost() for a in attempts]),
        cost_without_cache=_sum_or_none([a.cost_without_cache() for a in attempts]),
        fallback=any(getattr(it, "type", None) == "fallback_message" for it in iterations),
    )


def _delta(cur, prev, field: str) -> float:
    return (getattr(cur, field, None) or 0) - ((getattr(prev, field, None) or 0) if prev else 0)


def _cache_writes(u) -> tuple[int, int]:
    breakdown = getattr(u, "cache_creation", None) if u else None
    if not breakdown:
        return 0, 0
    return breakdown.ephemeral_5m_input_tokens or 0, breakdown.ephemeral_1h_input_tokens or 0


def usage_from_session_delta(prev, cur, turn: int, model: str, model_requests: int) -> RequestUsage:
    """阶段 3：用两次 session.usage 累计快照的差值算出一轮的用量。prev 为 None 表示从零开始。

    累计值里没有每次请求的明细，Haiku 的长提示分档（按单次请求的提示长度判断）只能近似：
    按「每次请求平均大小」判断档位，再乘以请求次数。记账对话的提示只有几千 token，碰不到 100K 的门槛。
    """
    uncached = int(_delta(cur, prev, "input_tokens"))
    output = int(_delta(cur, prev, "output_tokens"))
    read = int(_delta(cur, prev, "cache_read_input_tokens"))
    (w5_cur, w1_cur), (w5_prev, w1_prev) = _cache_writes(cur), _cache_writes(prev)
    write_5m, write_1h = w5_cur - w5_prev, w1_cur - w1_prev
    seconds = _delta(cur, prev, "active_seconds")

    n = max(model_requests, 1)
    tokens_cost = estimate_cost(model, uncached / n, output / n, read / n, write_5m / n, write_1h / n)
    baseline = estimate_cost(model, (uncached + read + write_5m + write_1h) / n, output / n)
    runtime_cost = seconds / 3600 * RUNTIME_USD_PER_HOUR
    return RequestUsage(
        turn=turn,
        model=model,
        input_tokens=uncached,
        cache_read_tokens=read,
        cache_write_tokens=write_5m + write_1h,
        output_tokens=output,
        thinking_tokens=None,  # session 的累计用量里没有思考 token 的拆分
        cost=None if tokens_cost is None else tokens_cost * n + runtime_cost,
        cost_without_cache=None if baseline is None else baseline * n + runtime_cost,
        fallback=False,
        model_requests=model_requests,
        runtime_seconds=seconds,
    )


# ---------- 显示 ----------

def _fmt_tokens(requests: list[RequestUsage]) -> str:
    total = sum(r.total_input for r in requests)
    read = sum(r.cache_read_tokens for r in requests)
    write = sum(r.cache_write_tokens for r in requests)
    text = f"输入 {total:,}"
    if read or write:
        uncached = sum(r.input_tokens for r in requests)
        text += f"（缓存读 {read:,} · 写 {write:,} · 未缓存 {uncached:,}）"
    text += f" · 输出 {sum(r.output_tokens for r in requests):,}"
    thinking = [r.thinking_tokens for r in requests if r.thinking_tokens is not None]
    if thinking:
        text += f"（思考 {sum(thinking):,}）"
    return text


def _fmt_runtime(requests: list[RequestUsage]) -> str:
    seconds = sum(r.runtime_seconds for r in requests)
    if not seconds:
        return ""
    return f" · 运行 {seconds:.1f}s（{_usd(seconds / 3600 * RUNTIME_USD_PER_HOUR)}）"


def _count(requests: list[RequestUsage]) -> int:
    return sum(r.model_requests for r in requests)


def _usd(amount: float) -> str:
    # Haiku 一次请求常常只要零点零几美分，保留 4 位小数会显示成 $0.0000
    if amount == 0:
        return "$0"
    return f"${amount:.4f}" if amount >= 0.01 else f"${amount:.6f}"


def _fmt_cost(requests: list[RequestUsage]) -> str:
    known = sum(r.cost for r in requests if r.cost is not None)
    text = f"≈ {_usd(known)}"
    if any(r.cost is None for r in requests):
        return text + "（部分模型价格未知，未计入）"

    baseline = sum(r.cost_without_cache for r in requests)
    if baseline - known > 1e-12:
        text += f"（不缓存约 {_usd(baseline)}，省 {1 - known / baseline:.0%}）"
    elif known - baseline > 1e-12:
        # 只写不读的时候（比如会话的第一次请求），缓存反而更贵：写入价是原价的 1.25 倍
        text += f"（比不缓存多 {_usd(known - baseline)}：这是缓存写入费，之后读缓存时会省回来）"
    return text


def _display_width(text: str) -> int:
    # 中文字符在终端里占两格，对齐表格时要算进去
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def _rjust(text: str, width: int) -> str:
    return " " * max(0, width - _display_width(text)) + text


_COLUMNS = [("轮次", 4), ("请求", 5), ("总输入", 9), ("缓存读", 9), ("缓存写", 9),
            ("未缓存", 8), ("输出", 7), ("费用", 10), ("命中率", 7)]


def _row(values: list[str]) -> str:
    return " ".join(_rjust(v, w) for v, (_, w) in zip(values, _COLUMNS))


class UsageTracker:
    """记录整个会话里每一次 API 请求的用量。"""

    def __init__(self) -> None:
        self.requests: list[RequestUsage] = []
        self.unfinished = 0  # 已开始计费、但没拿到完整用量的请求（中断、JSON 解析失败）
        self.turn = 0
        self._turn_first_request = 0
        self._turn_first_unfinished = 0

    def start_turn(self) -> None:
        self.turn += 1
        self._turn_first_request = len(self.requests)
        self._turn_first_unfinished = self.unfinished

    def record(self, response, requested_model: str) -> RequestUsage:
        entry = usage_from_response(response, self.turn, requested_model)
        self.requests.append(entry)
        return entry

    def add(self, entry: RequestUsage) -> None:
        """阶段 3：直接追加一条算好的记录（一轮的合计）。"""
        self.requests.append(entry)

    def record_unfinished(self) -> None:
        self.unfinished += 1

    def turn_line(self) -> str | None:
        """本轮的一行摘要；本轮没有发出过计费请求时返回 None。"""
        requests = self.requests[self._turn_first_request:]
        unfinished = self.unfinished - self._turn_first_unfinished
        if not requests and not unfinished:
            return None
        if not requests:
            # 别显示成「输入 0 · $0.0000」：这些请求已经计费，只是拿不到准确用量
            return f"📊 本轮 {unfinished} 次请求都中途失败，已计费但用量未计入"
        line = (f"📊 本轮 {_count(requests)} 次请求 · {_fmt_tokens(requests)}{_fmt_runtime(requests)}"
                f" · {_fmt_cost(requests)}")
        if unfinished:
            line += f"（另有 {unfinished} 次请求中途失败，用量未计入）"
        return line

    def report(self) -> str:
        """/usage 命令：会话累计 + 每次请求的明细。看「命中率」一列怎么随对话变高。"""
        if not self.requests and not self.unfinished:
            return "本会话还没有发出过请求。"
        lines = [
            f"本会话共 {_count(self.requests)} 次请求 · {_fmt_tokens(self.requests)}{_fmt_runtime(self.requests)}"
            f" · {_fmt_cost(self.requests)}",
            "",
            _row([name for name, _ in _COLUMNS]) + "  模型",
        ]
        done = 0  # 已经列出的请求数：阶段 3 一行是一轮的合计，「请求」列显示它覆盖的编号范围
        for r in self.requests:
            first, done = done + 1, done + r.model_requests
            numbers = str(first) if r.model_requests == 1 else f"{first}-{done}" if r.model_requests else "-"
            cost = _usd(r.cost) if r.cost is not None else "未知"
            model = r.model + ("（经回退）" if r.fallback else "")
            if r.runtime_seconds:
                merged = f"{r.model_requests} 次请求合计 · " if r.model_requests != 1 else ""
                model += f"（{merged}运行 {r.runtime_seconds:.1f}s）"
            lines.append(_row([
                str(r.turn), numbers, f"{r.total_input:,}", f"{r.cache_read_tokens:,}",
                f"{r.cache_write_tokens:,}", f"{r.input_tokens:,}", f"{r.output_tokens:,}",
                cost, f"{r.hit_rate:.0%}",
            ]) + f"  {model}")
        if self.unfinished:
            lines.append(f"\n另有 {self.unfinished} 次请求中途失败（中断或 JSON 解析失败），"
                         "已计费但用量未计入，实际花费略高于上面的数字。")
        return "\n".join(lines)
