"""★ 阶段 2：用 Tool Runner + 服务端线程（Message Threads）实现和阶段 1 一样的 agent。

和阶段 1（agent.py 的手写循环）对比：
- 循环：不用自己写「发请求 → 看 stop_reason → 执行工具 → 拼 tool_result → 再发」——
  thread.tool_runner() 全包了，模型不再调用工具时自动停止。
- 历史：不用自己维护 messages 列表——服务端线程保存对话。第一次请求 thread=create，
  带完整的 system / tools；之后 thread=continue，只发新增的消息。
- schema：由函数签名自动生成（见 runner_tools.py）。

仍然要自己做的：流式显示、确认门（在工具函数里）、撤销本轮、用量统计、异常结束的判断。
"""

from collections.abc import Callable

import anthropic

from .agent import (
    CACHE_TTL, EFFORT, FALLBACK_BETA, MAX_TOKENS, MAX_TOOL_ROUNDS, MODEL, SERVER_FALLBACK_MODELS,
)
from .display import StreamPrinter, show_tool_result, warn
from .runner_tools import make_runner_tools
from .usage import UsageTracker

_ABNORMAL_END = {
    "max_tokens": "模型输出达到 max_tokens 上限被截断，本轮已撤销。",
    "refusal": "模型拒绝了这个请求，本轮已撤销。",
    "tool_use": f"一轮内请求超过 {MAX_TOOL_ROUNDS} 次仍未结束，本轮已撤销。",  # 达到 max_iterations
}


def _result_text(result: dict) -> str:
    content = result.get("content", "")
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content if isinstance(block, dict))


class RunnerSession:
    """一个 REPL 会话：对外和阶段 1 的 LoopSession 一样，提供 run_turn / reset / messages。"""

    label = "Tool Runner + 服务端线程（阶段 2）"
    startup_notes = ()

    def __init__(
        self,
        client: anthropic.Anthropic,
        system: str,
        *,
        confirm: Callable[[str], bool],
        usage: UsageTracker,
    ) -> None:
        self._client = client
        self._system = system
        self._confirm = confirm
        self._usage = usage
        self.thread = self._new_thread()

    def _new_thread(self):
        """创建线程不发送任何请求。参数和阶段 1 的 _request_params 一致；
        线程里 system、tools、thinking、output_config、cache_control、beta 集合都固定不变。"""
        params = dict(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=self._system,
            tools=make_runner_tools(self._confirm),
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": EFFORT},
            cache_control={"type": "ephemeral", "ttl": CACHE_TTL},
        )
        if MODEL in SERVER_FALLBACK_MODELS:
            params.update(betas=[FALLBACK_BETA], fallbacks="default")
        return self._client.beta.messages.thread(**params)

    @property
    def messages(self) -> list:
        """完整的对话历史（给 /messages 看）。服务端也存了一份，但 helper 在内存里保留着完整副本。"""
        return [m if isinstance(m, dict) else {"role": m.role, "content": m.content} for m in self.thread.messages]

    def reset(self) -> None:
        self.thread = self._new_thread()

    def run_turn(self, user_input: str) -> None:
        # 撤销用的存档。服务端线程只能往后追加，没法删掉最后一轮，所以失败时整体换回这份副本；
        # 副本没有 previous_message_id，下一轮会重新 create 一个线程，把完整历史上传一次。
        checkpoint = self.thread.fork()
        self.thread.append({"role": "user", "content": user_input})
        runner = self.thread.tool_runner(stream=True, max_iterations=MAX_TOOL_ROUNDS)
        last = None
        try:
            for stream in runner:  # 每次迭代 = 一次 API 请求，拿到的是一个流
                last = self._show_reply(stream)
                if last.stop_reason == "tool_use":
                    # 在循环体里主动调用：runner 在这里执行工具（危险操作会在工具函数里问用户），
                    # 并缓存结果；循环体结束后 runner 直接用缓存，不会再执行一遍。
                    # 注意必须自己判断 stop_reason：runner 只在它自己调用时才检查，
                    # 我们手动调用时，被 max_tokens 截断的工具调用也会被执行。
                    response = runner.generate_tool_call_response()
                    for result in (response or {}).get("content", []):
                        show_tool_result(_result_text(result), bool(result.get("is_error")))
        except BaseException:
            # API 报错 / Ctrl+C：换回存档，再把异常交给上层（main.py）处理
            self.thread = checkpoint
            raise
        finally:
            runner.close()

        if last is None or last.stop_reason != "end_turn":
            reason = last.stop_reason if last else None
            warn(_ABNORMAL_END.get(reason, f"未处理的 stop_reason：{reason}，本轮已撤销。"))
            self.thread = checkpoint

    def _show_reply(self, stream):
        """打印一个流，记录用量，返回完整回复。"""
        printer = StreamPrinter()
        try:
            printer.consume(stream)
            message = stream.get_final_message()
        except BaseException:
            if printer.started:
                self._usage.record_unfinished()
            raise
        self._usage.record(message, requested_model=MODEL)
        return message
