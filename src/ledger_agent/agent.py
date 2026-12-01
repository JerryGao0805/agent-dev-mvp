"""★ 手写的 agent 循环 —— 阶段 1 的学习重点。

一个 agent 本质上就是这个循环：
    ① 把「完整对话历史 + 工具定义」发给模型（流式接收，边收边打印）
    ② 模型回复；如果 stop_reason == "tool_use"，说明它想调用工具
    ③ 我们执行工具（危险操作先问用户），把结果作为 tool_result 追加进历史
    ④ 回到 ①，直到模型给出最终回答（stop_reason == "end_turn"）

API 本身是无状态的：模型不记得上一次请求，「记忆」完全来自我们每次发送的 messages 列表。
"""

from collections.abc import Callable
from datetime import date

import anthropic

from .tools import TOOL_SCHEMAS, describe_action, execute_tool, requires_confirmation
from .usage import UsageTracker

MODEL = "claude-haiku-5-5"  # 快、便宜；想换回 Opus 就改成 "claude-opus-5-5"
MAX_TOKENS = 16000
MAX_TOOL_ROUNDS = 10  # 一轮用户输入里最多发几次请求，防止死循环
MAX_JSON_RETRIES = 2  # 工具参数 JSON 解析失败时，最多连续重试几次
EFFORT = "medium"  # low / medium / high / xhigh / max：思考深度与 token 花费的权衡

# 服务端拒绝回退：如果模型出于安全策略拒绝请求，API 会自动换一个模型重试。
# 只有部分模型有回退目标；Haiku 5.5 没有——带上 fallbacks="default" 被拒绝的请求也仍然是拒绝，
# 所以只对支持的模型发送。拒绝由循环里的 refusal 分支处理。
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_SERVER_FALLBACK_MODELS = {"claude-opus-5-5"}

# 自动 prompt caching 的有效期。"5m"：写入价 1.25 倍；"1h"：写入价 2 倍，但停顿很久也不会过期。
# 一轮内多次调用工具，请求之间只隔几秒，5 分钟足够，省下的钱大部分来自这里。
CACHE_TTL = "5m"

_WEEKDAYS = "一二三四五六日"


def build_system_prompt(today: date | None = None) -> str:
    """system prompt 在会话开始时生成一次。

    模型不知道「今天」是哪天，所以要告诉它，它才能把「昨天」「上周」换算成具体日期。
    """
    today = today or date.today()
    return f"""你是一个个人记账助手，帮助用户记录和查询日常支出。

今天是 {today.isoformat()}（星期{_WEEKDAYS[today.weekday()]}）。

工作规则：
- 金额单位是人民币元。
- 用户说「昨天」「上周」「这个月」等相对时间时，先换算成具体的 YYYY-MM-DD 日期再调用工具。一周从星期一开始。
- 所有金额统计（合计、分类占比、对比）都必须通过工具获取，不要自己心算或凭记忆回答。
- 分类拿不准时用「其他」，并在回复中告诉用户。
- 用户的输入有歧义（比如没说金额）时，先问清楚，不要猜。
- 删除或修改记录前，先用 query_expenses 找到那笔记录的 id；有多笔都可能匹配时，先问用户是哪一笔。
- 删除和修改会由系统自动请求用户确认。如果工具结果显示用户拒绝了，如实告知未执行，不要重试。
- 记账成功后简短确认即可；查询结果用简洁的列表或一两句话呈现。"""


# ---------- 终端显示（ANSI 颜色，不依赖第三方库） ----------

_DIM, _CYAN, _YELLOW, _RESET = "\033[2m", "\033[36m", "\033[33m", "\033[0m"


def _on_block_start(block) -> None:
    """一个 content block 开始：打印前缀，并切换到对应的颜色。"""
    if block.type == "thinking":
        print(f"{_DIM}💭 ", end="", flush=True)
    elif block.type == "redacted_thinking":
        print(f"{_DIM}💭 [加密的思考内容]", end="", flush=True)
    elif block.type == "tool_use":
        print(f"{_CYAN}🔧 {block.name}(", end="", flush=True)
    elif block.type == "fallback":
        print(f"{_YELLOW}↪ {block.from_.model} 拒绝了请求，已由 {block.to.model} 接手", end="", flush=True)
    # text 块没有前缀，直接打印正文


def _on_delta(delta) -> None:
    """一个增量片段到达：原样打印出来。"""
    if delta.type == "thinking_delta":
        piece = delta.thinking  # display="summarized" 时是推理摘要的片段
    elif delta.type == "text_delta":
        piece = delta.text
    elif delta.type == "input_json_delta":
        piece = delta.partial_json  # 工具参数的 JSON，一段一段地到达
    else:
        return  # signature_delta 等：给 API 校验用的，不是给人看的
    print(piece, end="", flush=True)


def _on_block_stop(block) -> None:
    if block.type == "tool_use":
        print(")", end="")
    print(_RESET)  # 重置颜色并换行


def _show_tool_result(content: str, is_error: bool) -> None:
    preview = content if len(content) <= 300 else content[:300] + "…"
    color = _YELLOW if is_error else _DIM
    print(f"{color}   ↳ {preview}{_RESET}")


def _warn(message: str) -> None:
    print(f"{_YELLOW}⚠ {message}{_RESET}")


# ---------- 一次请求：流式接收 ----------

def _request_params(system: str, messages: list) -> dict:
    """一次请求的全部参数。

    关于 cache_control（自动 prompt caching）：
    - 服务端把「到最后一个块为止的前缀」的计算结果存起来；下次请求只要开头逐字节相同，
      就直接读缓存（Haiku 5.5 收原价的 0.1 倍，Opus 5.5 是 0.05 倍），只计算新增的部分。
    - 断点自动放在最后一个块上，随着对话变长自动往后挪，所以 messages 不用打任何标记。
    - 前缀按 tools → system → messages 拼接，前面任何一处变了，后面的缓存全部失效。
      所以工具定义、system、thinking、effort 在整个会话里都不能变，
      system prompt 里也不能放每次请求都会变的东西（比如精确到秒的时间）。
    """
    params = dict(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=system,
        tools=TOOL_SCHEMAS,
        messages=messages,
        # Haiku 5.5 默认不返回思考内容（thinking 字段为空），要看摘要必须显式要 "summarized"
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": EFFORT},
        cache_control={"type": "ephemeral", "ttl": CACHE_TTL},
    )
    if MODEL in _SERVER_FALLBACK_MODELS:
        params.update(betas=[FALLBACK_BETA], fallbacks="default")
    return params


def _stream_response(client: anthropic.Anthropic, params: dict, usage: UsageTracker):
    """发一次流式请求：边收边打印，最后返回拼好的完整回复（和非流式 create 返回的一样）。

    遍历 stream 时，SDK 除了推送底层事件，还会推送它派生出来的便利事件
    （text / thinking / input_json / signature …）。这里只处理底层的三种 content_block 事件，
    否则同一段文字会打印两遍。
    """
    started = False  # 收到 message_start 后，这次请求就已经开始计费了
    in_block = False
    try:
        with client.beta.messages.stream(**params) as stream:
            for event in stream:
                if event.type == "message_start":
                    started = True
                elif event.type == "content_block_start":
                    in_block = True
                    _on_block_start(event.content_block)
                elif event.type == "content_block_delta":
                    _on_delta(event.delta)
                elif event.type == "content_block_stop":
                    # SDK 在 stop 事件里附上了拼好的完整块（event.content_block）
                    _on_block_stop(event.content_block)
                    in_block = False
            response = stream.get_final_message()
    except BaseException:
        if in_block:
            print(_RESET)  # 打印到一半被打断：重置颜色并换行，免得终端一直是灰色/青色
        if started:
            usage.record_unfinished()
        raise
    usage.record(response, requested_model=MODEL)
    return response


# 中途回退时，最后一个 fallback 块之前的这些块来自被拒绝的那次尝试，不能再发回 API
_PRE_FALLBACK_DROP = {"thinking", "redacted_thinking", "tool_use"}


def _history_content(content: list) -> list:
    """决定把回复里的哪些块追加进历史（也就是哪些 tool_use 会被执行）。

    正常情况原样返回。如果回复中途发生了服务端回退，去掉最后一个 fallback 块之前的
    thinking / tool_use 块——它们来自被拒绝的那次尝试；fallback 块本身必须留在原位，
    API 靠它的位置校验前后的 thinking 块。
    """
    fallback_positions = [i for i, block in enumerate(content) if block.type == "fallback"]
    if not fallback_positions:
        return content
    boundary = fallback_positions[-1]
    return [b for i, b in enumerate(content) if i >= boundary or b.type not in _PRE_FALLBACK_DROP]


# ---------- 执行工具：危险操作先过确认门 ----------

def _run_tool(name: str, tool_input: dict, confirm: Callable[[str], bool]) -> tuple[str, bool]:
    """执行一个工具调用。确认由代码强制执行，而不是靠 prompt 让模型「记得先问」。"""
    if requires_confirmation(name):
        preview, is_error = describe_action(name, tool_input)
        if is_error:
            return preview, True  # 参数不合法或记录不存在：不打扰用户，直接把错误交给模型
        if not confirm(preview):
            return "用户拒绝了此操作，未执行。请告知用户，不要重试。", True
    return execute_tool(name, tool_input)


# ---------- 核心循环 ----------

def run_turn(
    client: anthropic.Anthropic,
    messages: list,
    user_input: str,
    system: str,
    *,
    confirm: Callable[[str], bool],
    usage: UsageTracker,
) -> None:
    """处理一次用户输入：可能包含多轮「模型 → 工具 → 模型」，直到模型给出最终回答。

    messages 会被原地修改。如果这一轮没能正常结束（报错、被截断、被拒绝），
    就把这一轮追加的内容全部撤销，保证 messages 始终是一段合法的对话历史。

    confirm(预览文字) -> bool：危险操作执行前询问用户；usage：记录每次请求的 token 用量。
    两者都由调用方注入，测试时可以换成假的。
    """
    turn_start = len(messages)
    messages.append({"role": "user", "content": user_input})
    json_failures = 0

    try:
        for _ in range(MAX_TOOL_ROUNDS):
            # ① 调用模型：每次都发送完整历史 + 工具定义，流式接收
            try:
                response = _stream_response(client, _request_params(system, messages), usage)
            except ValueError:
                # 开了 eager_input_streaming 后，服务端不再校验工具参数；模型生成的 JSON
                # 如果坏到 SDK 完全解析不了，会在迭代 stream 时抛 ValueError。
                # 此时 tool_use 块还没拼完，没有 tool_use_id 可以回复，只能重新请求。
                # （API 错误不是 ValueError，会直接往上抛。）
                json_failures += 1
                if json_failures > MAX_JSON_RETRIES:
                    _warn(f"工具参数连续 {json_failures} 次无法解析，本轮已撤销。")
                    del messages[turn_start:]
                    return
                _warn(f"模型生成的工具参数不是合法 JSON，重新请求（第 {json_failures} 次）。")
                continue
            json_failures = 0

            # ② 把模型的回复追加进历史 —— 包括 thinking 块和 tool_use 块。
            #    只存文字部分是常见错误：tool_use 丢了，下一条 tool_result 就找不到配对；
            #    thinking 块丢了，模型在多轮工具调用中会丢失之前的推理。
            #    唯一的例外是中途回退，见 _history_content。
            content = _history_content(response.content)
            messages.append({"role": "assistant", "content": content})

            # ③ 根据 stop_reason 决定下一步
            if response.stop_reason == "tool_use":
                # ④ 执行这一轮里的「所有」工具调用（模型可能一次并行请求多个），
                #    每个结果用 tool_use_id 和对应的调用配对，全部放进「同一条」user 消息
                tool_results = []
                for block in content:
                    if block.type != "tool_use":
                        continue
                    result, is_error = _run_tool(block.name, block.input, confirm)
                    _show_tool_result(result, is_error)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                        "is_error": is_error,
                    })
                if not tool_results:
                    _warn("stop_reason 是 tool_use，但回复里没有可执行的工具调用，本轮已撤销。")
                    del messages[turn_start:]
                    return
                messages.append({"role": "user", "content": tool_results})
                continue  # ⑤ 带着工具结果回到 ①，让模型决定下一步

            if response.stop_reason == "end_turn":
                return  # 模型给出了最终回答，这一轮正常结束

            # max_tokens / refusal 时绝不执行工具：被截断的 tool_use 参数可能是残缺的
            if response.stop_reason == "max_tokens":
                _warn("模型输出达到 max_tokens 上限被截断，本轮已撤销。")
            elif response.stop_reason == "refusal":
                _warn("模型拒绝了这个请求，本轮已撤销。")
            else:
                _warn(f"未处理的 stop_reason：{response.stop_reason}，本轮已撤销。")
            del messages[turn_start:]
            return

        _warn(f"一轮内请求超过 {MAX_TOOL_ROUNDS} 次仍未结束，本轮已撤销。")
        del messages[turn_start:]

    except BaseException:
        # API 报错 / Ctrl+C 中断：撤销本轮，再把异常交给上层（main.py）处理
        del messages[turn_start:]
        raise
