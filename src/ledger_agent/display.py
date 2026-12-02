"""终端显示：阶段 1（手写循环）和阶段 2（Tool Runner）共用。

流式回复由一个个事件组成：content_block_start → content_block_delta × N → content_block_stop。
这里自己处理这些底层事件，边收边打印 thinking 摘要、正文和工具参数。
（ANSI 颜色，不依赖第三方库。）
"""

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
