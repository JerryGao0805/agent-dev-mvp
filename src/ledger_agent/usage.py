"""Token 用量统计与费用估算。

API 是无状态的，每次请求都要重发完整的对话历史，所以 input tokens 会一轮比一轮大。
把每次请求的 usage 记下来，就能亲眼看到这一点——这也是下一步要加 prompt caching 的原因。

注意：统计和对话历史是两本账。一轮被撤销时 messages 会回滚，但已经花掉的钱不会退回，
所以被撤销的轮次照样计入这里。
"""

from dataclasses import dataclass

# 每百万 token 的美元价格。来源：https://platform.claude.com/docs/en/about-claude/pricing（2026-11-29 核对）
# cache_write 按 5 分钟 TTL 的价格计；下一步加 prompt caching 时如果用 1 小时 TTL，需要再细分。
PRICES_PER_MTOK = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00},
    # 以下是服务端回退（fallbacks="default"）可能换用的模型，回退那次尝试按它们的价格计费
    "claude-opus-5": {"input": 5.00, "output": 25.00, "cache_read": 0.50, "cache_write": 6.25},
    "claude-opus-4-8": {"input": 5.00, "output": 25.00, "cache_read": 0.50, "cache_write": 6.25},
}


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float | None:
    """按价格表估算一次尝试的美元费用；价格表里没有这个模型时返回 None。"""
    price = PRICES_PER_MTOK.get(model)
    if price is None:
        return None
    return (
        input_tokens * price["input"]
        + output_tokens * price["output"]
        + cache_read_tokens * price["cache_read"]
        + cache_write_tokens * price["cache_write"]
    ) / 1_000_000


@dataclass
class RequestUsage:
    turn: int
    model: str  # 最终产出回复的模型
    input_tokens: int
    output_tokens: int  # 计费用的总数，已经包含思考 token
    thinking_tokens: int | None  # output_tokens 里思考用掉的部分；API 没给时为 None
    cache_read_tokens: int
    cache_write_tokens: int
    cost: float | None  # None 表示有模型不在价格表里
    fallback: bool  # 这次请求是否经过了服务端回退


def usage_from_response(response, turn: int, requested_model: str) -> RequestUsage:
    """从一次回复里提取用量并计价。

    发生服务端回退时，顶层 usage 只统计「最终产出回复的那次尝试」，
    每次尝试的真实用量在 usage.iterations 里，要逐项按各自模型的价格计价再求和。
    """
    u = response.usage
    details = getattr(u, "output_tokens_details", None)
    iterations = getattr(u, "iterations", None) or []

    if iterations:
        parts = [
            (
                # type="message" 是原本请求的模型那次尝试，它的 model 字段可能为空
                getattr(it, "model", None) or requested_model,
                it.input_tokens,
                it.output_tokens,
                it.cache_read_input_tokens or 0,
                it.cache_creation_input_tokens or 0,
            )
            for it in iterations
        ]
    else:
        parts = [(
            response.model,
            u.input_tokens,
            u.output_tokens,
            u.cache_read_input_tokens or 0,
            u.cache_creation_input_tokens or 0,
        )]

    costs = [estimate_cost(*p) for p in parts]
    return RequestUsage(
        turn=turn,
        model=response.model,
        input_tokens=sum(p[1] for p in parts),
        output_tokens=sum(p[2] for p in parts),
        thinking_tokens=details.thinking_tokens if details else None,
        cache_read_tokens=sum(p[3] for p in parts),
        cache_write_tokens=sum(p[4] for p in parts),
        cost=None if None in costs else sum(costs),
        fallback=any(getattr(it, "type", None) == "fallback_message" for it in iterations),
    )


def _fmt_cost(requests: list[RequestUsage]) -> str:
    known = sum(r.cost for r in requests if r.cost is not None)
    text = f"≈ ${known:.4f}"
    if any(r.cost is None for r in requests):
        text += "（部分模型价格未知，未计入）"
    return text


def _fmt_tokens(requests: list[RequestUsage]) -> str:
    inp = sum(r.input_tokens for r in requests)
    out = sum(r.output_tokens for r in requests)
    text = f"输入 {inp:,} · 输出 {out:,}"
    thinking = [r.thinking_tokens for r in requests if r.thinking_tokens is not None]
    if thinking:
        text += f"（思考 {sum(thinking):,}）"
    cache_read = sum(r.cache_read_tokens for r in requests)
    cache_write = sum(r.cache_write_tokens for r in requests)
    if cache_read or cache_write:
        text += f" · 缓存读 {cache_read:,} / 写 {cache_write:,}"
    return text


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
        line = f"📊 本轮 {len(requests)} 次请求 · {_fmt_tokens(requests)} · {_fmt_cost(requests)}"
        if unfinished:
            line += f"（另有 {unfinished} 次请求中途失败，用量未计入）"
        return line

    def report(self) -> str:
        """/usage 命令：会话累计 + 每次请求的明细。重点看「输入」那一列怎么增长。"""
        if not self.requests and not self.unfinished:
            return "本会话还没有发出过请求。"
        lines = [
            f"本会话共 {len(self.requests)} 次请求 · {_fmt_tokens(self.requests)} · {_fmt_cost(self.requests)}",
            "",
            f"{'轮次':>4} {'请求':>4}  {'输入':>8} {'输出':>7} {'思考':>7} {'费用':>9}  模型",
        ]
        for i, r in enumerate(self.requests, 1):
            thinking = f"{r.thinking_tokens:,}" if r.thinking_tokens is not None else "-"
            cost = f"${r.cost:.4f}" if r.cost is not None else "未知"
            model = r.model + ("（经回退）" if r.fallback else "")
            lines.append(
                f"{r.turn:>6} {i:>6}  {r.input_tokens:>10,} {r.output_tokens:>9,} "
                f"{thinking:>9} {cost:>11}  {model}"
            )
        if self.unfinished:
            lines.append(f"\n另有 {self.unfinished} 次请求中途失败（中断或 JSON 解析失败），"
                         "已计费但用量未计入，实际花费略高于上面的数字。")
        return "\n".join(lines)
