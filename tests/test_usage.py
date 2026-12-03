"""用量统计与计价的单元测试。"""

from types import SimpleNamespace as NS

import pytest

from ledger_agent.usage import (
    RUNTIME_USD_PER_HOUR, UsageTracker, estimate_cost, usage_from_response, usage_from_session_delta,
)


def response(model="claude-opus-5-5", input_tokens=0, output_tokens=0, thinking=None, iterations=None,
             cache_read=None, cache_write=None, write_5m=None, write_1h=None):
    breakdown = None
    if write_5m is not None or write_1h is not None:
        breakdown = NS(ephemeral_5m_input_tokens=write_5m or 0, ephemeral_1h_input_tokens=write_1h or 0)
    return NS(
        model=model,
        usage=NS(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            output_tokens_details=NS(thinking_tokens=thinking) if thinking is not None else None,
            cache_read_input_tokens=cache_read,  # 没开 caching 时这两个字段可能是 None
            cache_creation_input_tokens=cache_write,
            cache_creation=breakdown,
            iterations=iterations,
        ),
    )


def test_opus_5_5_prices():
    assert estimate_cost("claude-opus-5-5", 1_000_000, 0) == pytest.approx(4.00)
    assert estimate_cost("claude-opus-5-5", 0, 1_000_000) == pytest.approx(20.00)
    assert estimate_cost("claude-opus-5-5", 0, 0, cache_read_tokens=1_000_000) == pytest.approx(0.20)


def test_haiku_5_5_prices():
    m = "claude-haiku-5-5"
    # 注意 1M tokens 的提示本身就超过 100K，会落到高一档，所以用 100K 以内的量来核对标准档
    assert estimate_cost(m, 100_000, 0) == pytest.approx(100_000 * 0.10 / 1e6)
    assert estimate_cost(m, 0, 1_000_000) == pytest.approx(0.50)  # 输出不算进提示长度
    assert estimate_cost(m, 0, 0, cache_read_tokens=100_000) == pytest.approx(100_000 * 0.01 / 1e6)
    assert estimate_cost(m, 0, 0, cache_write_5m_tokens=100_000) == pytest.approx(100_000 * 0.125 / 1e6)


def test_haiku_long_prompt_uses_higher_rate_card():
    """提示超过 100K tokens（含缓存读写）时，整个请求按高一档计价，输出也一样。"""
    m = "claude-haiku-5-5"
    assert estimate_cost(m, 100_001, 1000) == pytest.approx((100_001 * 0.50 + 1000 * 2.50) / 1e6)
    # 未缓存的只有 1,000，但缓存读的 100,000 也算进提示长度
    assert estimate_cost(m, 1000, 0, cache_read_tokens=100_000) == pytest.approx(
        (1000 * 0.50 + 100_000 * 0.05) / 1e6)


def test_tiny_costs_are_still_visible():
    """Haiku 一轮常常只要零点零几美分，不能显示成 $0.0000。"""
    t = UsageTracker()
    t.start_turn()
    t.record(response(model="claude-haiku-5-5", input_tokens=2500, output_tokens=100), "claude-haiku-5-5")
    assert "$0.000300" in t.turn_line()  # 2500 × 0.10 + 100 × 0.50 = 300 / 1M


def test_cache_writes_priced_by_ttl():
    assert estimate_cost("claude-opus-5-5", 0, 0, cache_write_5m_tokens=1_000_000) == pytest.approx(5.00)
    assert estimate_cost("claude-opus-5-5", 0, 0, cache_write_1h_tokens=1_000_000) == pytest.approx(8.00)


def test_unknown_model_has_no_price():
    assert estimate_cost("some-future-model", 100, 100) is None
    assert usage_from_response(response(model="some-future-model", input_tokens=10), 1, "x").cost is None


def test_usage_from_plain_response():
    r = usage_from_response(response(input_tokens=2000, output_tokens=500, thinking=300), turn=3,
                            requested_model="claude-opus-5-5")
    assert (r.turn, r.input_tokens, r.output_tokens, r.thinking_tokens) == (3, 2000, 500, 300)
    assert r.cost == pytest.approx((2000 * 4 + 500 * 20) / 1_000_000)
    assert r.fallback is False


def test_fallback_iterations_are_priced_per_model():
    """回退时顶层 usage 只覆盖最后那次尝试；要按 iterations 逐项、按各自模型计价。"""
    iterations = [
        NS(type="message", model=None, input_tokens=1000, output_tokens=100,
           cache_read_input_tokens=0, cache_creation_input_tokens=0),
        NS(type="fallback_message", model="claude-opus-5", input_tokens=1000, output_tokens=200,
           cache_read_input_tokens=0, cache_creation_input_tokens=0),
    ]
    resp = response(model="claude-opus-5", input_tokens=1000, output_tokens=200, iterations=iterations)
    r = usage_from_response(resp, turn=1, requested_model="claude-opus-5-5")

    assert r.fallback is True
    assert (r.input_tokens, r.output_tokens) == (2000, 300)
    expected = (1000 * 4 + 100 * 20) / 1e6 + (1000 * 5 + 200 * 25) / 1e6
    assert r.cost == pytest.approx(expected)


def test_cached_request_breakdown():
    """开了缓存后 input_tokens 只是「未缓存」的部分，完整输入 = 读 + 写 + 未缓存。"""
    r = usage_from_response(
        response(input_tokens=50, output_tokens=22, cache_read=2480, cache_write=172, write_5m=172),
        turn=1, requested_model="claude-opus-5-5")

    assert r.total_input == 50 + 2480 + 172
    assert r.hit_rate == pytest.approx(2480 / 2702)
    assert r.cost == pytest.approx((50 * 4 + 2480 * 0.20 + 172 * 5 + 22 * 20) / 1e6)
    assert r.cost_without_cache == pytest.approx((2702 * 4 + 22 * 20) / 1e6)


def test_cache_write_split_by_ttl():
    r = usage_from_response(response(cache_write=300, write_5m=100, write_1h=200), 1, "claude-opus-5-5")
    assert r.cache_write_tokens == 300
    assert r.cost == pytest.approx((100 * 5 + 200 * 8) / 1e6)


def test_cache_write_without_breakdown_defaults_to_5m():
    r = usage_from_response(response(cache_write=1000), 1, "claude-opus-5-5")
    assert r.cost == pytest.approx(1000 * 5 / 1e6)


def test_turn_line_shows_savings_once_cache_is_read():
    t = UsageTracker()
    t.start_turn()
    t.record(response(input_tokens=10, cache_write=2480, output_tokens=100), "claude-opus-5-5")
    # 只写不读：比不缓存更贵，要如实显示
    assert "比不缓存多" in t.turn_line()

    t.record(response(input_tokens=10, cache_read=2480, cache_write=172, output_tokens=20), "claude-opus-5-5")
    line = t.turn_line()
    assert "缓存读 2,480" in line and "写 2,652" in line and "省" in line
    assert "命中率" in t.report() and "93%" in t.report()  # 2480 / (10 + 2480 + 172)


def test_tracker_turn_line_and_report():
    t = UsageTracker()
    assert t.turn_line() is None and "还没有" in t.report()

    t.start_turn()
    t.record(response(input_tokens=1000, output_tokens=100, thinking=40), "claude-opus-5-5")
    t.record(response(input_tokens=1500, output_tokens=60), "claude-opus-5-5")
    t.record_unfinished()
    line = t.turn_line()
    assert "本轮 2 次请求" in line and "输入 2,500" in line and "思考 40" in line
    assert "1 次请求中途失败" in line

    t.start_turn()
    assert t.turn_line() is None  # 新一轮还没发请求
    t.record_unfinished()
    assert "都中途失败" in t.turn_line() and "$" not in t.turn_line()

    report = t.report()
    assert "共 2 次请求" in report and "1,500" in report and "2 次请求中途失败" in report


# ---------- 阶段 3：session 的累计快照 ----------

def snapshot(input_tokens=0, output_tokens=0, cache_read=0, write_5m=0, active_seconds=0.0):
    return NS(input_tokens=input_tokens, output_tokens=output_tokens, cache_read_input_tokens=cache_read,
              cache_creation=NS(ephemeral_5m_input_tokens=write_5m, ephemeral_1h_input_tokens=0),
              active_seconds=active_seconds)


def test_session_delta_from_nothing():
    """新 session 的第一轮：没有上一个快照，从零开始算。"""
    entry = usage_from_session_delta(None, snapshot(1000, 50, active_seconds=3600), turn=1,
                                     model="claude-haiku-5-5", model_requests=1)
    assert (entry.input_tokens, entry.output_tokens) == (1000, 50)
    tokens = estimate_cost("claude-haiku-5-5", 1000, 50)
    assert entry.cost == pytest.approx(tokens + RUNTIME_USD_PER_HOUR)  # 运行一小时 = $0.08
    assert entry.cost_without_cache == pytest.approx(entry.cost)  # 没有缓存时两者相同


def test_session_delta_turn_line_shows_runtime_and_request_count():
    tracker = UsageTracker()
    tracker.start_turn()
    tracker.add(usage_from_session_delta(snapshot(100, 10, active_seconds=1.0), snapshot(600, 40, active_seconds=4.5),
                                         turn=1, model="claude-haiku-5-5", model_requests=3))
    line = tracker.turn_line()
    assert "本轮 3 次请求" in line and "运行 3.5s" in line
    assert "3 次请求合计" in tracker.report()
