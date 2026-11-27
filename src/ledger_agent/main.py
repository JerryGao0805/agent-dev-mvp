"""终端 REPL：读取用户输入 → 交给 agent 循环处理 → 循环往复。

messages 在整个会话期间一直保留，所以 agent 能理解「刚才那笔」之类的上下文。
"""

import json

import anthropic

from . import db
from .agent import MODEL, build_system_prompt, run_turn

_CREDENTIALS_HELP = """未找到 Anthropic API 凭证。二选一配置：
  1) brew install anthropics/tap/ant && ant auth login   （推荐，SDK 会自动读取）
  2) 在 ~/.zshrc 中加入 export ANTHROPIC_API_KEY=你的密钥，然后重开终端"""

_HELP = "命令：/messages 查看原始对话历史  /reset 清空对话历史  /quit 退出"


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


def main() -> None:
    client = anthropic.Anthropic()
    system = build_system_prompt()
    messages: list = []

    print(f"💰 记账助手已启动（模型：{MODEL}，账本：{db.get_db_path()}）")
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
            messages.clear()
            print("对话历史已清空（账本数据不受影响）。")
            continue
        if user_input == "/messages":
            print(json.dumps(_to_jsonable(messages), ensure_ascii=False, indent=2))
            continue
        if user_input.startswith("/"):
            print(_HELP)
            continue

        # 错误按「从具体到宽泛」的顺序捕获：AuthenticationError 和 RateLimitError
        # 都是 APIStatusError 的子类，必须写在它前面，否则永远匹配不到
        try:
            run_turn(client, messages, user_input, system)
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


if __name__ == "__main__":
    main()
