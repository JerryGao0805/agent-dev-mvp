"""★ 手写的 agent 循环 —— 阶段 1 的学习重点。

一个 agent 本质上就是这个循环：
    ① 把「完整对话历史 + 工具定义」发给模型
    ② 模型回复；如果 stop_reason == "tool_use"，说明它想调用工具
    ③ 我们执行工具，把结果作为 tool_result 追加进历史
    ④ 回到 ①，直到模型给出最终回答（stop_reason == "end_turn"）

API 本身是无状态的：模型不记得上一次请求，「记忆」完全来自我们每次发送的 messages 列表。
"""

import json
from datetime import date

import anthropic

from .tools import TOOL_SCHEMAS, execute_tool

MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000
MAX_TOOL_ROUNDS = 10  # 一轮用户输入里最多调用几轮工具，防止死循环
EFFORT = "medium"  # low / medium / high / xhigh / max：思考深度与 token 花费的权衡

# 服务端拒绝回退：如果模型出于安全策略拒绝请求，API 会自动换一个模型重试
FALLBACK_BETA = "server-side-fallback-2026-07-01"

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
- 记账成功后简短确认即可；查询结果用简洁的列表或一两句话呈现。"""


# ---------- 终端显示（ANSI 颜色，不依赖第三方库） ----------

_DIM, _CYAN, _YELLOW, _RESET = "\033[2m", "\033[36m", "\033[33m", "\033[0m"


def _show_blocks(content: list) -> None:
    """把模型回复里的各种 content block 打印出来，方便观察 agent 在做什么。"""
    for block in content:
        if block.type == "thinking":
            # display="summarized" 时这里是推理摘要；默认 "omitted" 时为空字符串
            if block.thinking:
                print(f"{_DIM}💭 {block.thinking}{_RESET}")
        elif block.type == "text":
            print(block.text)
        elif block.type == "tool_use":
            args = json.dumps(block.input, ensure_ascii=False)
            print(f"{_CYAN}🔧 {block.name}({args}){_RESET}")
        elif block.type == "fallback":
            print(f"{_YELLOW}↪ {block.from_.model} 拒绝了请求，已由 {block.to.model} 接手{_RESET}")


def _show_tool_result(content: str, is_error: bool) -> None:
    preview = content if len(content) <= 300 else content[:300] + "…"
    color = _YELLOW if is_error else _DIM
    print(f"{color}   ↳ {preview}{_RESET}")


def _warn(message: str) -> None:
    print(f"{_YELLOW}⚠ {message}{_RESET}")


# ---------- 核心循环 ----------

def run_turn(client: anthropic.Anthropic, messages: list, user_input: str, system: str) -> None:
    """处理一次用户输入：可能包含多轮「模型 → 工具 → 模型」，直到模型给出最终回答。

    messages 会被原地修改。如果这一轮没能正常结束（报错、被截断、被拒绝），
    就把这一轮追加的内容全部撤销，保证 messages 始终是一段合法的对话历史。
    """
    turn_start = len(messages)
    messages.append({"role": "user", "content": user_input})

    try:
        for _ in range(MAX_TOOL_ROUNDS):
            # ① 调用模型：每次都发送完整历史 + 工具定义
            response = client.beta.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=system,
                tools=TOOL_SCHEMAS,
                messages=messages,
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": EFFORT},
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )

            # ② 把模型的「完整」回复追加进历史 —— 包括 thinking 块和 tool_use 块。
            #    只存文字部分是常见错误：tool_use 丢了，下一条 tool_result 就找不到配对；
            #    thinking 块丢了，模型在多轮工具调用中会丢失之前的推理。
            messages.append({"role": "assistant", "content": response.content})
            _show_blocks(response.content)

            # ③ 根据 stop_reason 决定下一步
            if response.stop_reason == "tool_use":
                # ④ 执行这一轮里的「所有」工具调用（模型可能一次并行请求多个），
                #    每个结果用 tool_use_id 和对应的调用配对，全部放进「同一条」user 消息
                tool_results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    content, is_error = execute_tool(block.name, block.input)
                    _show_tool_result(content, is_error)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": content,
                        "is_error": is_error,
                    })
                messages.append({"role": "user", "content": tool_results})
                continue  # ⑤ 带着工具结果回到 ①，让模型决定下一步

            if response.stop_reason == "end_turn":
                return  # 模型给出了最终回答，这一轮正常结束

            if response.stop_reason == "max_tokens":
                _warn("模型输出达到 max_tokens 上限被截断，本轮已撤销。")
            elif response.stop_reason == "refusal":
                _warn("模型拒绝了这个请求，本轮已撤销。")
            else:
                _warn(f"未处理的 stop_reason：{response.stop_reason}，本轮已撤销。")
            del messages[turn_start:]
            return

        _warn(f"工具调用超过 {MAX_TOOL_ROUNDS} 轮仍未结束，本轮已撤销。")
        del messages[turn_start:]

    except BaseException:
        # API 报错 / Ctrl+C 中断：撤销本轮，再把异常交给上层（main.py）处理
        del messages[turn_start:]
        raise
