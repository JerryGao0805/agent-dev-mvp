# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目定位

这是一个**学习 agent 开发**的项目：一个个人记账 agent，用自然语言记账、查账、统计，数据存在本地 SQLite。按阶段推进：

1. **阶段 1**：直接调用 Messages API，**手写 agent 循环**（`agent.py`）。学习目标是弄懂循环的每一步，所以不要把它替换成 SDK 的 Tool Runner。
   - 最小版：核心循环 + 增 / 查 / 统计三个工具。✅
   - 扎实版：流式输出（自己处理底层事件）、删除 / 修改前由代码请用户确认、token 用量与费用统计。✅
   - Prompt caching：自动缓存（请求顶层 `cache_control`），`/usage` 显示缓存读 / 写、命中率和节省比例。✅
2. **阶段 2**：用 Tool Runner + 服务端线程把同样的功能重写一遍（`runner_agent.py`、`runner_tools.py`），和阶段 1 并存，用 `--runner` 切换。✅ 对比见文末的「阶段 1 和阶段 2 对照」。两个版本要同时保留，不要用一个覆盖另一个。
3. **阶段 3（可选，下一步）**：体验 Managed Agents。

## 常用命令

```bash
uv run ledger                                   # 启动终端 REPL，阶段 1 手写循环（需要 API 凭证，会花钱）
uv run ledger --runner                          # 同一个 REPL，阶段 2：Tool Runner + 服务端线程
uv run pytest                                   # 全部测试（不调 API，不花钱）
uv run pytest tests/test_tools.py::test_query_filters   # 单个测试
LEDGER_DB_PATH=/tmp/x.db uv run ledger          # 换一个数据库文件运行
sqlite3 data/ledger.db "select * from expenses" # 直接查看账本
```

REPL 内命令：`/usage`（token 用量和费用明细）、`/messages`（原始对话历史）、`/reset`（清空对话历史，不影响账本和统计）、`/quit`。

凭证由 SDK 自动解析：`ANTHROPIC_API_KEY`、`ANTHROPIC_AUTH_TOKEN`，或 `ant auth login` 保存的 profile。**注意：`env -u ANTHROPIC_API_KEY uv run ledger` 并不能模拟「没有凭证」，SDK 仍会读到 profile 并发出真实请求，会花钱。** 真正没有凭证时，SDK 在发请求时抛出 `TypeError`（不是 `AuthenticationError`），`main.py` 会单独捕获它。

## 架构

`main.py` 根据 `--runner` 选择 `LoopSession`（阶段 1）或 `RunnerSession`（阶段 2）。两者接口相同：`run_turn(user_input)`、`reset()`、`messages`。REPL 的命令、异常处理、每轮的用量行都共用。

**阶段 1 的数据流**：`LoopSession` → `agent.run_turn()`（手写循环）→ `_stream_response()` 调用 `client.beta.messages.stream()`，交给 `display.StreamPrinter` 边收边打印 → 模型返回 `tool_use` → `_run_tool()`：如果是危险工具，先 `describe_action()` 生成预览，再通过 `confirm()` 问用户 → `tools.execute_tool()`（校验参数并分发）→ `db.py`（SQL）→ 结果包装成 `tool_result` → 回到循环再次请求模型。

**阶段 2 的数据流**：`RunnerSession.run_turn()` → 先 `thread.fork()` 存档 → `thread.append(用户消息)` → `thread.tool_runner(stream=True)` 每次迭代给出一个流 → `StreamPrinter` 打印 → 如果 `stop_reason == "tool_use"`，在循环体里调用 `runner.generate_tool_call_response()`。这时 runner 调用 `runner_tools` 里的工具函数，函数里先过确认门，再转给阶段 1 的 `execute_tool`；结果被缓存，runner 不会再执行一遍。之后 runner 自己把结果发回去。第一次请求是 `thread: create`，带完整的 system 和 tools；之后是 `thread: continue`，只发新增的消息。

两个版本的每次请求都会把 usage 记进 `UsageTracker`。

分层：
- `db.py` 只负责存储，没有 LLM 逻辑。
- `tools.py` 放阶段 1 给模型看的 `TOOL_SCHEMAS`，以及两个版本共用的校验、执行、确认预览（`describe_action`）和 `REJECTED_BY_USER`。
- `agent.py` 放阶段 1 的循环和 system prompt，以及两个版本共用的配置常量（`MODEL`、`EFFORT`、`CACHE_TTL`、`SERVER_FALLBACK_MODELS`……）。
- `runner_agent.py` 放阶段 2 的 `RunnerSession`；`runner_tools.py` 放阶段 2 用 `@beta_tool` 定义的工具。
- `display.py` 放两个版本共用的终端显示（`StreamPrinter`、`show_tool_result`、`warn`）。
- `usage.py` 放价格表和用量统计。
- `main.py` 放 REPL、`LoopSession`，以及注入给两个版本的 `confirm` 回调。

### 必须保持的不变量

- **`messages` 始终是合法的对话历史。** 如果 `run_turn` 没有以 `end_turn` 结束（报错、`max_tokens`、`refusal`、超过轮数、JSON 连续解析失败、Ctrl+C），就执行 `del messages[turn_start:]` 撤销整轮。否则下一次请求会因为缺少配对的 `tool_result`，或者出现空的 assistant 消息而返回 400。撤销只回滚 messages，不回滚数据库。
- **把模型回复经过 `_history_content()` 后完整追加进历史**，包括 thinking（含 signature）和 tool_use 块，不能只存文字。唯一的例外是**中途回退**：最后一个 `fallback` 块之前的 thinking、redacted_thinking、tool_use 要去掉（也不执行），`fallback` 块本身留在原位。
- **同一轮里所有工具的结果放进同一条 user 消息**，每个结果用 `tool_use_id` 和对应的调用配对。
- **`execute_tool` 和 `describe_action` 永远不抛异常。** 参数错误、工具 bug 都返回 `(错误文字, True)`，作为 `is_error` 的结果交给模型，让模型自己修正参数重试。
- **确认由代码强制执行，不靠 prompt。** 有 describer 的工具（`_DESCRIBERS`：`delete_expense`、`update_expense`）在 `_run_tool` 里必须先过 `confirm()`。预览出错时直接把错误交给模型，不询问用户，也不执行。预览和执行共用同一个解析函数（比如 `_parse_update`），保证用户看到的就是会被执行的。工具 description 里告诉模型"系统会自动确认"，避免模型在对话里再问一遍。
- **阶段 1 的所有工具都开了 `eager_input_streaming`，所以服务端不再校验参数。** 校验全靠 `tools.py`：字符串字段不能用 `str()` 强转，非 dict 的输入要拒绝。遇到 `max_tokens` 或 `refusal` 时绝不执行工具。SDK 解析不了 JSON 时会在迭代 stream 时抛 `ValueError`，循环有上限地重新请求；只捕获 `ValueError`，API 错误照常上抛。
- **缓存前缀在整个会话里必须保持不变。** 用的是自动缓存：`_request_params` 在请求顶层加 `cache_control`，服务端把断点放在最后一个块上并自动后移，`messages` 和 `system` 里不打任何标记。前缀按 tools → system → messages 拼接，工具定义、system prompt、thinking 配置、effort 只要在会话中途变了，后面的缓存就全部失效。所以 system prompt 只在启动时生成一次，里面不能放每次请求都会变的内容（比如精确时间）。已知限制：`/reset` 或撤销一轮之后，工具和 system 那部分不会命中缓存，因为只有最后一块写过缓存。如果在意，可以在 system 上再加一个显式断点。
- **用量统计和对话历史是两本账。** 被撤销的轮次照样计入 `UsageTracker`。流已开始但中途失败的请求只计次数（`record_unfinished`），因为拿不到准确用量。
- **`TOOL_SCHEMAS` 和 `_HANDLERS` 必须一一对应**，`test_every_schema_has_a_handler` 会检查这一点。
- **金额在数据库里存成整数分**（`amount_cents`），对外统一用元。所有统计都在 SQL 里完成，system prompt 也要求模型不要自己算。
- **SQL 只用参数化查询。** `group_by` 通过 `_GROUP_EXPR` 白名单映射成 SQL 表达式；`update_expense` 的 SET 列名只能来自 `_UPDATABLE` 白名单。绝不能把模型的输入直接拼进 SQL。

#### 阶段 2 额外的不变量

- **撤销本轮靠 `fork()` 存档。** 服务端线程只能往后追加，所以 `RunnerSession.run_turn` 开始前先 `checkpoint = thread.fork()`。最后一条回复不是 `end_turn`（包括 `max_tokens`、`refusal`、达到 `max_iterations` 时停在 `tool_use`），或者中途出现异常，就执行 `self.thread = checkpoint`。存档没有 `previous_message_id`，所以下一轮会重新 `create` 线程，把完整历史上传一次。
- **只有 `stop_reason == "tool_use"` 时，才在循环体里调用 `runner.generate_tool_call_response()`。** runner 自己调用它之前会检查 stop_reason，但我们手动调用时它不检查：被 `max_tokens` 截断的工具调用也会被执行。截断的参数常常仍然能解析成合法对象，参数校验拦不住。
- **`runner_tools` 里，预期内的失败一律抛 `ToolError`**，包括参数不合法、记录不存在、用户拒绝。runner 会把 `ToolError` 的文字原样作为 `is_error` 结果交给模型；抛其他异常时，SDK 还会用 `log.exception` 在终端打出整段堆栈。pydantic 的校验错误由 `ReadableErrorsTool` 转成具体字段和原因，否则模型只会收到 `Invalid arguments for function X`。
- **数值参数一律 `strict=True`。** pydantic 默认的宽松模式会把字符串 `"35"`，甚至 `True`（等于 1.0 元）当成金额接受，和阶段 1 的行为不一致。
- **两个版本给模型看的工具必须一样**：名称、描述、参数、必填项都一致。改阶段 1 的 `TOOL_SCHEMAS` 时，要同步改 `runner_tools.py` 的 docstring 和函数签名，`test_generated_schemas_match_stage_1` 会检查这一点。工具函数体不写业务逻辑，统一通过 `_dispatch` 转给 `execute_tool`。
- **阶段 2 不开 `eager_input_streaming`。** 开了之后，坏掉的 JSON 会在流式输出中途抛 `ValueError`。runner 里要恢复，就得重跑这一轮，而这一轮里已经执行过的工具会再执行一遍，造成重复记账。关掉之后由服务端校验 JSON；我们的工具参数都很短，用户感觉不到区别。
- **线程里固定不变的字段**：`system`、`tools`、`model`、`thinking`、`output_config`、顶层 `cache_control`、beta 集合。要改其中任何一个，只能新建线程（`_new_thread()`）。

### 测试方式

- `tests/test_tools.py` 直接调用 `execute_tool` / `describe_action`，相当于模拟模型发来一个 `tool_use`。
- `tests/test_agent.py` 的 `FakeClient` 提供 `beta.messages.stream`，把预设回复拆成 start / delta / stop 事件推送，并混入 SDK 派生的 `text` / `thinking` / `input_json` 事件，用来检查不会重复打印。`BrokenStream` 模拟流到一半失败。`confirm` 和 `usage` 由测试注入。
- `tests/test_usage.py` 测计价，包括回退时按 `usage.iterations` 分模型计价。
- **阶段 2 的循环在 SDK 里面，所以用"真实 SDK + 假服务器"来测。** `tests/sse.py` 的 `FakeAPI` 用 `httpx2.MockTransport` 构造一个真实的 `anthropic.Anthropic`（SDK 2.x 用的是 `httpx2`，不是 `httpx`），按顺序返回手写的 SSE 回复，并记录每次请求的请求体和请求头。runner、thread helper、流式解析都是真实代码在跑。`test_runner_tools.py` 直接调用 `tool.call(input)`；`test_runner_agent.py` 测整个会话，包括 create 和 continue 请求的形状、撤销、确认等。
- **测试危险路径时，要用完整合法的参数。** 比如测"被截断的工具调用不执行"，如果给的参数本身就缺字段，工具会因为校验失败而不执行，测试就算去掉了真正的保护也照样通过。
- 所有测试都用 `monkeypatch.setenv("LEDGER_DB_PATH", tmp_path/...)` 隔离数据库。

## SDK 和模型注意事项（anthropic 2.x；当前模型 Claude Haiku 5.5）

模型由 `agent.py` 的 `MODEL` 常量决定，当前是 `claude-haiku-5-5`。想换回 Opus，改成 `claude-opus-5-5` 即可；回退参数和价格表都已经按模型区分。

- 用的是 `client.beta.messages.stream`，不是非 beta 接口。原因是服务端拒绝回退 `fallbacks="default"` 需要 beta 头 `server-side-fallback-2026-07-01`，而非 beta 接口没有 `fallbacks` 参数。**只有 `SERVER_FALLBACK_MODELS` 里的模型（Opus 5.5）才会带上 `fallbacks` 和 beta 头。Haiku 5.5 没有服务端回退**，官方要求不要发这个参数：发 `"default"` 时，被拒绝的请求仍然是拒绝；发模型列表会返回 400。Haiku 的拒绝由循环里的 `refusal` 分支处理。
- **遍历 beta stream 时，SDK 会同时推送底层事件和派生事件**（`text`、`thinking`、`input_json`、`signature` 等）。显示逻辑只处理 `content_block_start` / `content_block_delta` / `content_block_stop`，否则内容会打印两遍。SDK 推送的 `content_block_stop` 带有 `content_block`，也就是拼好的完整块。最终回复用 `stream.get_final_message()` 获取。
- `fallback` 块的属性是 `from_` 和 `to`（`from` 是 Python 关键字）。
- **用量**：`usage.output_tokens` 是计费总数，已经包含思考 token，`output_tokens_details.thinking_tokens` 是其中的拆分，可能为 None。**开了缓存后，`usage.input_tokens` 只统计缓存断点之后的部分**，完整输入 = `cache_read_input_tokens + cache_creation_input_tokens + input_tokens`。缓存写入按 `usage.cache_creation.ephemeral_5m_input_tokens` / `ephemeral_1h_input_tokens` 分别计价。5 分钟写入是原价的 1.25 倍，1 小时写入是 2 倍；缓存读取在 Haiku 5.5 上是 0.1 倍，在 Opus 5.5 上是 0.05 倍。**Haiku 5.5 按提示长度分两档计价**：一个请求的提示（**包括缓存读和缓存写**）超过 100K tokens 时，这个请求的所有 token（包括输出）都按高一档计价（$0.50 / $2.50，标准档是 $0.10 / $0.50）。每个请求单独判断。`PRICES_PER_MTOK` 里用 `long_prompt` 表示这一档。Haiku 一次请求的费用常常不到 $0.001，所以显示时小于 $0.01 的金额保留 6 位小数。流式时，缓存用量在 `message_start` 里。发生回退时，顶层 usage 只统计最后那次尝试，按 `usage.iterations` 逐项计价才准确。价格在 `usage.py` 的 `PRICES_PER_MTOK`，来自官方价格页，改动前要重新核对。
- **thinking**：两个模型都只支持 adaptive thinking，用 `output_config.effort` 控制思考深度，默认都是 `medium`。**Haiku 5.5 默认不返回思考内容**（thinking 块的文字为空，只有 signature），所以必须设置 `display: "summarized"` 才能在终端看到推理摘要。`{"type": "disabled"}` 在 Haiku 5.5 上只有 effort 为 high 或更低时才接受，在 Opus 5.5 上一律返回 400。这里两个都不用。简单请求时模型可能完全不思考（`thinking_tokens` 为 0）。
- **强制调用工具**：Opus 5.5 不支持（`tool_choice` 设为 `any` 或 `tool` 返回 400）。Haiku 5.5 支持，但强制时会跳过 thinking。这里一律用 `auto`，靠工具的 description 和 system prompt 引导。
- **thinking 块和对话前缀绑定在一起**：把 thinking 块发回 API 时，它之前的 `system`、`tools` 和 `messages` 必须和生成它时完全一样，否则可能返回 400。所以对话历史只能在末尾追加，不能修改前面的内容。撤销本轮只删除末尾一整轮，符合这个要求。
- `stop_reason` 有 8 种取值（见 `anthropic/types/beta/beta_stop_reason.py`），循环里有兜底分支处理其余情况。
- **Tool Runner 和线程**（SDK 2.14 的源码在 `anthropic/lib/tools/_beta_runner.py` 和 `anthropic/lib/threads/`）：
  - `client.beta.messages.thread(**create 的参数)` 创建会话对象，创建时不发请求。
  - 会话对象的方法：`append()` 把消息排进下一轮；`tool_runner(stream=, max_iterations=)` 在线程上跑工具循环；`messages` 是完整历史；`fork()` 复制一份，没有 `previous_message_id`。
  - runner 每次迭代先把回复交给调用方，循环体执行完才去执行工具。
  - beta 头 `message-threads-2026-08-12` 由 helper 自动加上。
  - 线程空闲 5 分钟后过期，helper 会自动重发完整历史。
  - 线程不改变计费，也不会自动缓存。
- 不确定 SDK 参数时，直接查 `.venv/lib/python3.12/site-packages/anthropic/` 里的类型定义，或者用 `inspect.signature` 检查。2.x 的接口可能和 1.x 的文档不一样。

## 阶段 1 和阶段 2 对照

| 功能 | 阶段 1：手写循环（`agent.py`） | 阶段 2：Tool Runner + 线程（`runner_agent.py`） |
|---|---|---|
| 循环：发请求、看 stop_reason、执行工具、发回结果 | 自己写 `run_turn` | **SDK 负责**。`thread.tool_runner()`，模型不再调用工具时自动停止 |
| 对话历史 | 自己维护 `messages` 列表，每次请求发送全部 | **SDK 负责**。服务端线程，之后的请求只发新增消息 |
| `tool_use_id` 配对，同一轮的结果放进一条消息 | 自己拼 | **SDK 负责** |
| 工具 schema | 手写 JSON Schema（`TOOL_SCHEMAS`） | **SDK 负责**。根据类型注解和 docstring 生成。要自己补两处：数值参数 `strict=True`；校验错误转成可读文字（`ReadableErrorsTool`） |
| 最多请求几次 | 自己写 `for _ in range(MAX_TOOL_ROUNDS)` | **SDK 负责**。`max_iterations`，但停下后要自己判断这轮没完成 |
| 流式显示 | 自己处理底层事件（`display.StreamPrinter`，两个版本共用） | 一样，自己处理 |
| 危险操作确认 | 放在循环里（`_run_tool`） | 放在工具函数里（`_dispatch`）。手动调用 `generate_tool_call_response()` 时，要自己检查 stop_reason |
| 撤销本轮 | `del messages[turn_start:]` | `fork()` 存档，失败时换回。代价是下一轮要重新上传完整历史 |
| 异常结束（max_tokens / refusal） | 自己判断 | 不执行工具这一点 SDK 负责；撤销仍要自己做 |
| 用量统计、缓存参数 | 自己做 | 一样，自己做 |
| JSON 解析失败的重试（eager 模式） | 只重发失败的那一次请求 | **不开 eager**。在 runner 里重试会让已执行的工具再执行一次 |
| 中途回退：去掉 fallback 之前的块 | `_history_content()` 处理了 | **SDK 不处理，这里也没处理**。只影响 Opus；Haiku 没有回退 |
| 循环部分的代码量 | `agent.py` 约 230 行 | `runner_agent.py` 约 120 行 |

结论：runner 省掉的是"循环 + 历史 + 配对"这些固定流程，代码量大约少一半。确认、撤销、用量、显示这类和具体应用相关的逻辑，两个版本都得自己写，而且在 runner 里有几处要特别注意（上面的阶段 2 不变量）。
