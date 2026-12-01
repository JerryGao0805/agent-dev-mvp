"""用量统计与计价的单元测试。"""

from types import SimpleNamespace as NS

import pytest

from ledger_agent.usage import UsageTracker, estimate_cost, usage_from_response


def response(model="claude-opus-5-5", input_tokens=0, output_tokens=0, thinking=None, iterations=None):
    return NS(
        model=model,
        usage=NS(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            output_tokens_details=NS(thinking_tokens=thinking) if thinking is not None else None,
            cache_read_input_tokens=None,  # 没开 caching 时这两个字段可能是 None
            cache_creation_input_tokens=None,
            iterations=iterations,
        ),
    )


def test_opus_5_5_prices():
    assert estimate_cost("claude-opus-5-5", 1_000_000, 0) == pytest.approx(4.00)
    assert estimate_cost("claude-opus-5-5", 0, 1_000_000) == pytest.approx(20.00)
    assert estimate_cost("claude-opus-5-5", 0, 0, cache_read_tokens=1_000_000) == pytest.approx(0.20)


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
