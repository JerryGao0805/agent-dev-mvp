# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目定位

这是一个**学习 agent 开发**的项目：一个个人记账 agent，用自然语言记账、查账、统计，数据存在本地 SQLite。按阶段推进：

1. **阶段 1（当前）**：直接调用 Messages API，**手写 agent 循环**。学习目标是弄懂循环的每一步，所以不要把它替换成 SDK 的 Tool Runner。
2. **阶段 2**：用 Tool Runner（`client.beta.messages.tool_runner` + `@beta_tool`）把同样的功能重写一遍，和阶段 1 对比。两个版本要同时保留，不要覆盖阶段 1。
3. **阶段 3（可选）**：体验 Managed Agents。

阶段 1 的"扎实版"待办：流式输出、危险操作（比如删除）前请用户确认、token 用量统计。

## 常用命令

```bash
uv run ledger                                   # 启动终端 REPL（需要 API 凭证）
uv run pytest                                   # 全部测试（不调 API，不花钱）
uv run pytest tests/test_tools.py::test_query_filters   # 单个测试
LEDGER_DB_PATH=/tmp/x.db uv run ledger          # 换一个数据库文件运行
sqlite3 data/ledger.db "select * from expenses" # 直接查看账本
```

凭证由 SDK 自动解析：`ANTHROPIC_API_KEY` 或 `ant auth login` 保存的 profile 都可以。没有凭证时，SDK 在**发请求时**抛出 `TypeError`（不是 `AuthenticationError`），`main.py` 会单独捕获它。

## 架构

一个请求的数据流：`main.py`（REPL）→ `agent.run_turn()`（循环）→ `client.beta.messages.create()` → 模型返回 `tool_use` → `tools.execute_tool()`（校验参数并分发）→ `db.py`（SQL）→ 结果包装成 `tool_result` → 回到循环再次请求模型。

分层：
- `db.py` 只负责存储，没有 LLM 逻辑。
- `tools.py` 放给模型看的 `TOOL_SCHEMAS`，以及校验和执行代码。
- `agent.py` 只放循环和 system prompt。

### 必须保持的不变量

- **`messages` 始终是合法的对话历史。** 如果 `run_turn` 没有以 `end_turn` 结束（报错、`max_tokens`、`refusal`、超过轮数、Ctrl+C），就执行 `del messages[turn_start:]` 撤销整轮。否则下一次请求会因为缺少配对的 `tool_result`，或者出现空的 assistant 消息而返回 400。
- **要把完整的 `response.content` 追加进历史**，包括 thinking 和 tool_use 块，不能只存文字。
- **同一轮里所有工具的结果放进同一条 user 消息**，每个结果用 `tool_use_id` 和对应的调用配对。
- **`execute_tool` 永远不抛异常。** 参数错误、工具 bug 都返回 `(错误文字, True)`，作为 `is_error` 的结果交给模型，让模型自己修正参数重试。
- **`TOOL_SCHEMAS` 和 `_HANDLERS` 必须一一对应**，`test_every_schema_has_a_handler` 会检查这一点。
- **金额在数据库里存成整数分**（`amount_cents`），对外统一用元。所有统计都在 SQL 里完成，system prompt 也要求模型不要自己算。
- **SQL 只用参数化查询。** `group_by` 通过 `_GROUP_EXPR` 白名单映射成 SQL 表达式，绝不能把模型的输入直接拼进 SQL。

### 测试方式

- `tests/test_tools.py` 直接调用 `execute_tool`，相当于模拟模型发来一个 `tool_use`。
- `tests/test_agent.py` 用 `FakeClient` 按顺序返回预设的回复，测试循环本身。
- 两个文件都用 `monkeypatch.setenv("LEDGER_DB_PATH", tmp_path/...)` 隔离数据库。

## SDK 和模型注意事项（anthropic 2.x + Claude Opus 5.5）

- 用的是 `client.beta.messages.create`，不是 `client.messages.create`。原因是服务端拒绝回退 `fallbacks="default"` 需要 beta 头 `server-side-fallback-2026-07-01`，而非 beta 的 `messages.create` 没有 `fallbacks` 参数。
- Opus 5.5 的 thinking **不能关闭**（`{"type": "disabled"}` 会返回 400），只能用 `output_config.effort` 控制思考深度。这里设置了 `display: "summarized"`，用来在终端显示推理摘要。
- Opus 5.5 **不支持强制调用工具**（`tool_choice` 设为 `any` 或 `tool` 会返回 400）。想让模型调用某个工具，只能靠工具的 description 和 system prompt 引导。
- `stop_reason` 有 8 种取值（见 `anthropic/types/beta/beta_stop_reason.py`），循环里有兜底分支处理其余情况。
- 不确定 SDK 参数时，直接查 `.venv/lib/python3.12/site-packages/anthropic/` 里的类型定义，或者用 `inspect.signature` 检查。2.x 的接口可能和 1.x 的文档不一样。
