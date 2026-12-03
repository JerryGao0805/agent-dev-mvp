"""★ 阶段 3：用 Managed Agents 实现和阶段 1、2 一样的 agent。

循环在 Anthropic 的服务端跑。我们的程序不再调用模型，而是和一个 session 互相发事件：
    我们发：user.message（用户说的话）、user.custom_tool_result（工具结果）、user.interrupt（中断）
    我们收：agent.message（回复）、agent.custom_tool_use（模型要调用工具）、session.status_idle（停下了）……

和前两个阶段对比：
- 不用写：循环、对话历史、tool_use_id 配对、max_tokens 截断时不执行工具、缓存参数——都由服务端负责。
- 新问题：
  · agent 和 session 是服务端的长期对象，要管理它们的生命周期（创建、更新版本、删除），ID 存在本地文件里。
  · 没有撤销：session 历史只能往后加。好在撤销原本是为了保证历史合法，这件事现在由服务端负责。
  · session 停在 requires_action（等工具结果）时不接受新消息，所以任何时候退出一轮，都要先把工具调用回复掉。
  · 用量是整个 session 的累计快照，另外按运行时间计费。
- 不变的：工具在我们的进程里执行（账本还在本地 SQLite），确认门照样由代码强制执行。
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

from . import db
from .agent import EFFORT, MODEL, build_system_prompt_without_date, date_context
from .display import SessionPrinter, show_thinking_started, show_tool_call, show_tool_result, warn
from .tools import custom_tool_definitions, run_tool_with_confirmation
from .usage import UsageTracker, usage_from_session_delta

AGENT_NAME = "记账助手"
ENVIRONMENT_NAME = "ledger-agent"
# limited 且不开放任何主机：我们没有给 agent 沙箱里的工具（bash、文件、web），工具都在本地执行
ENVIRONMENT_CONFIG = {"type": "cloud", "networking": {"type": "limited"}}
# 逐字显示回复；agent.thinking 只有「开始思考了」的信号，不带内容
EVENT_DELTAS = ["agent.message", "agent.thinking"]
CONSOLE_SESSIONS_URL = "https://platform.claude.com/sessions"

INTERRUPTED_RESULT = "用户中断了本轮，这个操作未执行。"
STALE_RESULT = "上次运行在等待这个工具结果时被中断，这个操作未执行。"
DRAIN_TIMEOUT = 15  # 中断后等 session 停下来的最长秒数（期间没有任何事件就不等了）


def state_path() -> Path:
    """agent / environment / session 的 ID 存在账本旁边（默认 data/managed.json，不入库）。"""
    return db.get_db_path().parent / "managed.json"


def _load_state() -> dict:
    try:
        return json.loads(state_path().read_text())
    except FileNotFoundError:
        return {}


def _save_state(state: dict) -> None:
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")


def _text(text: str) -> list[dict]:
    return [{"type": "text", "text": text}]


def _tool_result(event_id: str, content: str, is_error: bool) -> dict:
    return {"type": "user.custom_tool_result", "custom_tool_use_id": event_id,
            "content": _text(content), "is_error": is_error}


@dataclass
class _Turn:
    """一轮里需要跨事件记住的东西。"""
    pending: set[str] = field(default_factory=set)  # 收到了、还没回复的工具调用
    answered: set[str] = field(default_factory=set)
    thinking_shown: set[str] = field(default_factory=set)
    model_requests: int = 0
    usage: object = None  # 最新的 session.usage 累计快照


class ManagedSession:
    """一个 REPL 会话：对外和 LoopSession、RunnerSession 一样，提供 run_turn / reset / messages。

    构造时就会访问 API：同步 agent 配置、接着上次的 session（或者新建一个）。
    """

    label = "Managed Agents（阶段 3）"

    def __init__(
        self,
        client: anthropic.Anthropic,
        *,
        confirm: Callable[[str], bool],
        usage: UsageTracker,
    ) -> None:
        self._client = client
        self._confirm = confirm
        self._usage = usage
        self._state = _load_state()
        self._date_sent = False  # 本次启动后还没发过日期
        self.startup_notes: list[str] = []

        self._sync_environment()
        self._sync_agent()
        self._open_session()
        _save_state(self._state)
        self.startup_notes.append(f"完整记录（包括思考过程）可以在 Console 查看：{CONSOLE_SESSIONS_URL}")

    # ---------- 控制面：environment / agent / session 的生命周期 ----------

    def _sync_environment(self) -> None:
        if not self._state.get("environment_id"):
            env = self._client.beta.environments.create(name=ENVIRONMENT_NAME, config=ENVIRONMENT_CONFIG)
            self._state["environment_id"] = env.id
            self.startup_notes.append(f"已创建 environment {env.id}")

    def _sync_agent(self) -> None:
        """agent 是带版本的长期对象：每次启动都用当前配置 update 一次。
        配置没变时服务端不会生成新版本；改了工具描述或 system prompt，就自动变成新版本。"""
        config = dict(
            name=AGENT_NAME,
            model={"id": MODEL, "effort": EFFORT},
            system=build_system_prompt_without_date(),
            tools=custom_tool_definitions(),
        )
        agent = None
        if agent_id := self._state.get("agent_id"):
            try:
                agent = self._client.beta.agents.update(agent_id, **config)
            except anthropic.NotFoundError:
                agent = None  # 在 Console 里被删掉了：重新创建
        if agent is None:
            agent = self._client.beta.agents.create(**config)
            self.startup_notes.append(f"已创建 agent {agent.id}")
        self._state["agent_id"] = agent.id
        self.agent_version = agent.version

    def _open_session(self) -> None:
        session = None
        if session_id := self._state.get("session_id"):
            try:
                session = self._client.beta.sessions.retrieve(session_id)
            except anthropic.NotFoundError:
                session = None
            if session is not None and session.status == "terminated":
                session = None
        if session is None:
            self._create_session()
            self.startup_notes.append(f"新建了 session {self.session_id}（agent 第 {self.agent_version} 版）")
            return

        self.session_id = session.id
        self._usage_base = session.usage
        self.startup_notes.append(f"接着上次的对话：session {session.id}（agent 第 {session.agent.version} 版）")
        if session.agent.version < self.agent_version:
            # session 创建时就固定了 agent 版本，之后改不了 system
            self.startup_notes.append(
                f"这个对话用的是旧版配置（当前是第 {self.agent_version} 版），输入 /reset 可以换成新配置。")
        if session.status == "idle":
            self._settle_stale_calls()

    def _create_session(self) -> None:
        session = self._client.beta.sessions.create(
            agent={"type": "agent", "id": self._state["agent_id"], "version": self.agent_version},
            environment_id=self._state["environment_id"],
            title=AGENT_NAME,
        )
        self.session_id = session.id
        self._usage_base = session.usage
        self._state["session_id"] = session.id

    def _settle_stale_calls(self) -> None:
        """上次退出时 session 如果停在 requires_action（在等工具结果），它不会接受任何新消息。
        把那些调用按「未执行」回复掉，再中断，让 session 回到能接收消息的状态。"""
        page = self._client.beta.sessions.events.list(
            self.session_id, order="desc", types=["session.status_idle"], limit=1)
        last_idle = next(iter(page.data), None)
        if last_idle is None or last_idle.stop_reason.type != "requires_action":
            return
        turn = _Turn(pending=set(last_idle.stop_reason.event_ids))
        self._interrupt(turn, STALE_RESULT)
        self._record_usage(turn)
        self.startup_notes.append(f"上次退出时有 {len(last_idle.stop_reason.event_ids)} 个工具调用没回复，已按「未执行」处理。")

    def reset(self) -> None:
        """删除旧 session（永久删除，服务端的对话记录一起删掉），再新建一个。"""
        old = self.session_id
        self._wait_until_not_running()
        try:
            self._client.beta.sessions.delete(old)
            print(f"已删除 session {old}（服务端的对话记录一起删除了）。")
        except anthropic.APIError as e:
            warn(f"删除 session {old} 失败（{e}），它还留在服务端，可以在 Console 里手动删除。")
        self._create_session()
        _save_state(self._state)
        self._date_sent = False
        print(f"新建了 session {self.session_id}。")

    def _wait_until_not_running(self) -> None:
        # 流里收到 idle 之后，session 的状态可能还要过一会儿才变：这时删除会返回 400
        for _ in range(10):
            if self._client.beta.sessions.retrieve(self.session_id).status != "running":
                return
            time.sleep(0.2)

    # ---------- 数据面：一轮对话 ----------

    def run_turn(self, user_input: str) -> None:
        events = [{"type": "user.message", "content": _text(user_input)}]
        if not self._date_sent:
            # 日期不放在 agent 的 system 里（否则每天一个新版本）。system.message 对「同一请求里的这一轮」
            # 和之后所有轮次都生效，每次启动发一次，隔天接着聊日期也是对的。
            # 服务端要求它必须是请求里的最后一个事件，放在前面会返回 400。
            events.append({"type": "system.message", "content": _text(date_context())})

        turn = _Turn()
        printer = SessionPrinter()
        try:
            # 先打开流再发消息：流只推送打开之后发生的事件
            with self._client.beta.sessions.events.stream(self.session_id, event_deltas=EVENT_DELTAS) as stream:
                self._send(events)
                self._date_sent = True
                try:
                    for event in stream:
                        if self._handle(event, turn, printer):
                            break
                except KeyboardInterrupt:
                    printer.break_line()
                    self._interrupt(turn, INTERRUPTED_RESULT)
                    raise
        finally:
            printer.close()
            self._record_usage(turn)

    def _handle(self, event, turn: _Turn, printer: SessionPrinter) -> bool:
        """处理一个事件；返回 True 表示这一轮结束了。"""
        kind = event.type
        if kind == "event_start":
            if event.event.type == "agent.thinking":
                turn.thinking_shown.add(event.event.id)
                printer.break_line()
                show_thinking_started()
        elif kind == "agent.thinking":
            if event.id not in turn.thinking_shown:  # 没开预览、或预览被丢掉时，完整事件才是第一个信号
                printer.break_line()
                show_thinking_started()
        elif kind == "event_delta":
            text = getattr(event.delta.content, "text", None)
            if text:
                printer.on_delta(event.event_id, event.delta.index, text)
        elif kind == "agent.message":
            printer.on_message(event)
        elif kind == "span.model_request_end":
            turn.model_requests += 1
            printer.close()
        elif kind == "agent.custom_tool_use":
            printer.break_line()
            self._run_custom_tool(event, turn)
        elif kind == "session.usage":
            turn.usage = event.usage
        elif kind == "session.error":
            printer.break_line()
            warn(f"服务端出错：{getattr(event.error, 'message', None) or event.error}")
        elif kind == "session.status_idle":
            return self._on_idle(event, turn)
        elif kind == "session.status_terminated":
            printer.break_line()
            warn("session 已终止，不能再继续。输入 /reset 新建一个。")
            return True
        return False

    def _run_custom_tool(self, event, turn: _Turn) -> None:
        """模型调用了我们的工具：session 停下来等结果。确认门和执行都在本地，复用阶段 1 的代码。"""
        turn.pending.add(event.id)
        show_tool_call(event.name, event.input)
        content, is_error = run_tool_with_confirmation(event.name, dict(event.input), self._confirm)
        self._send([_tool_result(event.id, content, is_error)])
        turn.pending.discard(event.id)
        turn.answered.add(event.id)
        show_tool_result(content, is_error)

    def _on_idle(self, event, turn: _Turn) -> bool:
        reason = event.stop_reason.type
        if reason == "requires_action":
            # 在等工具结果。正常情况下我们收到 custom_tool_use 就已经回复了；
            # 如果有没见过的调用（不该发生），按未执行回复掉，免得 session 一直卡着
            missing = [i for i in event.stop_reason.event_ids if i not in turn.answered]
            if missing:
                self._send([_tool_result(i, INTERRUPTED_RESULT, True) for i in missing])
                turn.answered.update(missing)
            return False
        if reason == "end_turn":
            details = getattr(event, "stop_details", None)
            if details is not None and details.type == "refusal":
                warn("模型拒绝了这个请求。")
        elif reason == "retries_exhausted":
            warn("服务端多次重试后仍然失败，这一轮没有完成。")
        elif reason == "budget_reached":
            warn("session 达到了预算上限，已暂停。")
        else:
            warn(f"未处理的停止原因：{reason}")
        return True

    def _interrupt(self, turn: _Turn, reason: str) -> None:
        """中断这一轮，并等 session 真正停下来。

        session 停在 requires_action 时不接受新消息，所以没回复的工具调用要先回复（按未执行），
        和 user.interrupt 放在同一次发送里。等待用一个新的流：原来那个流可能正是在读取时被 Ctrl+C 打断的，
        已经不能再用。新流要在发送之前打开，否则可能错过 idle 事件。
        """
        events = [_tool_result(i, reason, True) for i in sorted(turn.pending)]
        events.append({"type": "user.interrupt"})
        drain_client = self._client.with_options(timeout=DRAIN_TIMEOUT)
        with drain_client.beta.sessions.events.stream(self.session_id) as stream:
            self._send(events)  # 发送失败照常抛出：session 可能还卡着，要让用户看到
            turn.answered |= turn.pending
            turn.pending.clear()
            try:
                for event in stream:
                    if event.type == "session.usage":
                        turn.usage = event.usage
                    elif event.type == "span.model_request_end":
                        turn.model_requests += 1
                    elif event.type == "agent.custom_tool_use" and event.id not in turn.answered:
                        self._send([_tool_result(event.id, reason, True)])
                        turn.answered.add(event.id)
                    elif event.type == "session.status_terminated" or (
                            event.type == "session.status_idle" and event.stop_reason.type != "requires_action"):
                        break
            except KeyboardInterrupt:
                pass  # 再按一次 Ctrl+C：不等了
            except Exception as e:  # 等待是尽力而为：超时、连接断开都不再等
                warn(f"等待 session 停下时出错（{type(e).__name__}），不再等待。")

    def _send(self, events: list[dict]) -> None:
        self._client.beta.sessions.events.send(self.session_id, events=events)

    def _record_usage(self, turn: _Turn) -> None:
        """本轮用量 = 本轮最后一个累计快照 − 本轮开始时的快照。"""
        current = turn.usage
        if current is None:
            # 没收到 session.usage（比如出错了）：直接查一次 session，拿不到就算进下一轮
            try:
                current = self._client.beta.sessions.retrieve(self.session_id).usage
            except anthropic.APIError:
                return
        entry = usage_from_session_delta(self._usage_base, current, self._usage.turn, MODEL, turn.model_requests)
        self._usage_base = current
        if entry.total_input or entry.output_tokens or entry.runtime_seconds:
            self._usage.add(entry)

    # ---------- /messages：从服务端取回完整历史 ----------

    @property
    def messages(self) -> list:
        """把 session 的事件历史整理成和阶段 1、2 相近的 messages 结构，方便对比。"""
        out = []
        for event in self._client.beta.sessions.events.list(self.session_id, order="asc"):
            entry = _event_to_message(event)
            if entry:
                out.append(entry)
        return out


def _texts(content) -> str:
    return "".join(getattr(b, "text", "") or "" for b in content or [])


def _event_to_message(event) -> dict | None:
    kind = event.type
    if kind == "user.message":
        return {"role": "user", "content": _texts(event.content)}
    if kind == "system.message":
        return {"role": "system", "content": _texts(event.content)}
    if kind == "agent.message":
        return {"role": "assistant", "content": [{"type": "text", "text": _texts(event.content)}]}
    if kind == "agent.thinking":
        return {"role": "assistant", "content": [{"type": "thinking", "thinking": "（Managed Agents 不提供思考内容）"}]}
    if kind == "agent.custom_tool_use":
        return {"role": "assistant",
                "content": [{"type": "tool_use", "id": event.id, "name": event.name, "input": event.input}]}
    if kind == "user.custom_tool_result":
        return {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": event.custom_tool_use_id,
            "content": _texts(event.content), "is_error": bool(getattr(event, "is_error", False))}]}
    return None  # 状态、用量、span 等事件不属于对话内容
