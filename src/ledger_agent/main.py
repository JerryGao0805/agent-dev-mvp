"""终端 REPL：读取用户输入 → 交给 agent 处理 → 循环往复。

两种实现可以切换，界面和命令完全一样：
    uv run ledger            阶段 1：手写的 agent 循环（agent.py）
    uv run ledger --runner   阶段 2：Tool Runner + 服务端线程（runner_agent.py）

对话历史在整个会话期间一直保留，所以 agent 能理解「刚才那笔」之类的上下文。
"""

import argparse
import json
from collections.abc import Callable

import anthropic

from . import db
from .agent import MODEL, build_system_prompt, run_turn
from .display import DIM, RESET, YELLOW
from .runner_agent import RunnerSession
from .usage import UsageTracker

_CREDENTIALS_HELP = """未找到 Anthropic API 凭证。二选一配置：
  1) brew install anthropics/tap/ant && ant auth login   （推荐，SDK 会自动读取）
  2) 在 ~/.zshrc 中加入 export ANTHROPIC_API_KEY=你的密钥，然后重开终端"""

_HELP = "命令：/usage 查看 token 用量  /messages 查看原始对话历史  /reset 清空对话历史  /quit 退出"


class LoopSession:
    """阶段 1 的会话：自己保存 messages 列表，每轮交给手写的 run_turn。"""

    label = "手写循环（阶段 1）"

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
        self.messages: list = []

    def run_turn(self, user_input: str) -> None:
        run_turn(self._client, self.messages, user_input, self._system, confirm=self._confirm, usage=self._usage)

    def reset(self) -> None:
        self.messages.clear()


def _ask_confirm(preview: str) -> bool:
    """危险操作的确认门：由代码直接问用户，不经过模型。"""
    print(f"{YELLOW}⚠ {preview}{RESET}")
    try:
        answer = input(f"{YELLOW}  确认执行？[y/N] {RESET}")
    except EOFError:
        return False  # 输入流关闭（比如管道输入）时一律按拒绝处理
    return answer.strip().lower() in ("y", "yes", "是")


def _to_jsonable(messages: list) -> list:
    """把 messages 转成可打印的 JSON。

    assistant 消息的 content 是 SDK 返回的 Pydantic 对象，需要 .to_dict()；
    thinking 块的 signature 是很长的加密串，截断显示。
    """
    def block_to_dict(block):
        d = block.to_dict() if hasattr(block, "to_dict") else dict(block)
        if isinstance(d.get("signature"), str) and len(d["signature"]) > 40:
            d["signature"] = d["signature"][:40] + "…"
        return d

    out = []
    for msg in messages:
        content = msg["content"]
        if not isinstance(content, str):
            content = [block_to_dict(b) for b in content]
        out.append({"role": msg["role"], "content": content})
    return out


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ledger", description="个人记账 agent")
    parser.add_argument("--runner", action="store_true",
                        help="用阶段 2 的 Tool Runner + 服务端线程实现（默认是阶段 1 的手写循环）")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    client = anthropic.Anthropic()
    usage = UsageTracker()
    session_cls = RunnerSession if args.runner else LoopSession
    session = session_cls(client, build_system_prompt(), confirm=_ask_confirm, usage=usage)

    print(f"💰 记账助手已启动（{session.label}｜模型：{MODEL}｜账本：{db.get_db_path()}）")
    print(_HELP)

    while True:
        try:
            user_input = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input in ("/quit", "/exit"):
            break
        if user_input == "/reset":
            session.reset()
            print("对话历史已清空（账本数据和用量统计不受影响）。")
            continue
        if user_input == "/usage":
            print(usage.report())
            continue
        if user_input == "/messages":
            print(json.dumps(_to_jsonable(session.messages), ensure_ascii=False, indent=2))
            continue
        if user_input.startswith("/"):
            print(_HELP)
            continue

        # 错误按「从具体到宽泛」的顺序捕获：AuthenticationError 和 RateLimitError
        # 都是 APIStatusError 的子类，必须写在它前面，否则永远匹配不到
        usage.start_turn()
        try:
            session.run_turn(user_input)
        except KeyboardInterrupt:
            print("\n已中断本轮。")
        except anthropic.AuthenticationError:
            print("API 凭证无效。\n" + _CREDENTIALS_HELP)
        except anthropic.RateLimitError:
            print("请求太频繁（429），SDK 已自动重试仍失败，请稍后再试。")
        except anthropic.APIStatusError as e:
            print(f"API 错误（HTTP {e.status_code}）：{e.message}")
        except anthropic.APIConnectionError:
            print("网络连接失败，请检查网络后重试。")
        except TypeError as e:
            # 没有任何凭证时，SDK 在发请求前抛出 TypeError（不是 API 错误）
            if "authentication method" not in str(e):
                raise
            print(_CREDENTIALS_HELP)

        # 不管这一轮是正常结束、被撤销还是出错，只要发出过计费请求就显示用量
        if line := usage.turn_line():
            print(f"{DIM}{line}{RESET}")


if __name__ == "__main__":
    main()
