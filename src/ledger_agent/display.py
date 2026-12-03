"""终端显示：三个版本共用的颜色和提示，以及两套流式打印。

- StreamPrinter：阶段 1、2 用。Messages API 的流由 content_block_start → content_block_delta × N
  → content_block_stop 组成，自己处理这些底层事件，边收边打印 thinking 摘要、正文和工具参数。
- SessionPrinter：阶段 3 用。Managed Agents 的事件格式完全不同（见类的说明）。
（ANSI 颜色，不依赖第三方库。）
"""

import json

DIM, CYAN, YELLOW, RESET = "\033[2m", "\033[36m", "\033[33m", "\033[0m"


def on_block_start(block) -> None:
    """一个 content block 开始：打印前缀，并切换到对应的颜色。"""
    if block.type == "thinking":
        print(f"{DIM}💭 ", end="", flush=True)
    elif block.type == "redacted_thinking":
        print(f"{DIM}💭 [加密的思考内容]", end="", flush=True)
    elif block.type == "tool_use":
        print(f"{CYAN}🔧 {block.name}(", end="", flush=True)
    elif block.type == "fallback":
        print(f"{YELLOW}↪ {block.from_.model} 拒绝了请求，已由 {block.to.model} 接手", end="", flush=True)
    # text 块没有前缀，直接打印正文


def on_delta(delta) -> None:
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


def on_block_stop(block) -> None:
    if block.type == "tool_use":
        print(")", end="")
    print(RESET)  # 重置颜色并换行


class StreamPrinter:
    """把一个流的事件打印出来，并记住这次请求是否已经开始（开始了就已经在计费）。

    遍历 stream 时，SDK 除了推送底层事件，还会推送它派生出来的便利事件
    （text / thinking / input_json / signature …）。这里只处理底层的三种 content_block 事件，
    否则同一段文字会打印两遍。

    用对象而不是函数：流到一半抛异常时，调用方仍然要知道「已经开始了没有」。
    """

    def __init__(self) -> None:
        self.started = False  # 收到 message_start 后，这次请求就已经开始计费了
        self._in_block = False

    def consume(self, stream) -> None:
        try:
            for event in stream:
                if event.type == "message_start":
                    self.started = True
                elif event.type == "content_block_start":
                    self._in_block = True
                    on_block_start(event.content_block)
                elif event.type == "content_block_delta":
                    on_delta(event.delta)
                elif event.type == "content_block_stop":
                    # SDK 在 stop 事件里附上了拼好的完整块（event.content_block）
                    on_block_stop(event.content_block)
                    self._in_block = False
        except BaseException:
            if self._in_block:
                print(RESET)  # 打印到一半被打断：重置颜色并换行，免得终端一直是灰色/青色
            raise


def show_tool_result(content: str, is_error: bool) -> None:
    preview = content if len(content) <= 300 else content[:300] + "…"
    color = YELLOW if is_error else DIM
    print(f"{color}   ↳ {preview}{RESET}")


def warn(message: str) -> None:
    print(f"{YELLOW}⚠ {message}{RESET}")


# ---------- 阶段 3：Managed Agents 的 session 事件 ----------

class SessionPrinter:
    """把 agent.message 逐字打印出来。

    打开事件流时带上 event_deltas=["agent.message"]，一段回复会先来一个 event_start，
    再来若干 event_delta（文字片段，带 index 表示第几个 content block），最后来完整的 agent.message。
    完整消息才是准的：增量是尽力而为，服务端忙时可能只发前半段就不再发了。

    所以按 (event_id, index) 记下每段已经打印了多少字，完整消息到达时只补打还没打印的部分。
    这样增量完整、只到一半、或者根本没开，全文都正好打印一次。
    （SDK 的 accumulate_managed_agents_event 返回的是拼好的快照，不知道「打印到哪了」，这里用不上。）
    """

    def __init__(self) -> None:
        self._printed: dict[tuple[str, int], int] = {}  # (event_id, index) → 已打印的字符数
        self._current: str | None = None  # 正在打印、还没换行的那条消息
        self._thinking: set[str] = set()  # 已经显示过「思考中」的 agent.thinking 事件

    def _write(self, event_id: str, index: int, text: str) -> None:
        key = (event_id, index)
        if key not in self._printed:
            if self._current == event_id:
                print()  # 同一条消息的下一个 content block：另起一行
            self._printed[key] = 0
            self._current = event_id
        print(text, end="", flush=True)
        self._printed[key] += len(text)

    def on_delta(self, event_id: str, index: int | None, text: str) -> None:
        self._write(event_id, index or 0, text)

    def on_message(self, message) -> None:
        """完整的 agent.message 到达：补打没打印的部分，然后换行。"""
        for index, block in enumerate(message.content):
            if block.type != "text":
                continue
            done = self._printed.get((message.id, index), 0)
            self._write(message.id, index, block.text[done:])
        self.close()

    def close(self) -> None:
        """收尾：换行，清掉记录。span.model_request_end 时也要调用——出错或被中断时完整消息可能永远不来。"""
        self.break_line()
        self._printed.clear()

    def break_line(self) -> None:
        """打印别的东西（工具调用、警告）之前，先把正在打印的那行结束掉。"""
        if self._current is not None:
            print()
            self._current = None

    def thinking(self, event_id: str) -> None:
        """模型开始思考了。预览的 event_start 和完整的 agent.thinking 都会调用，同一段思考只显示一次。

        Managed Agents 不提供思考内容（agent.thinking 只是「开始思考了」的信号），完整记录要去 Console 看。
        """
        if event_id in self._thinking:
            return
        self._thinking.add(event_id)
        self.break_line()
        print(f"{DIM}💭 思考中…{RESET}")


def show_tool_call(name: str, tool_input: dict) -> None:
    print(f"{CYAN}🔧 {name}({json.dumps(tool_input, ensure_ascii=False)}){RESET}")
