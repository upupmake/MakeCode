# 🚀 MakeCode · 项目说明

🌐 语言切换：**简体中文** | [English](README_en.md) | [📦 Releases](https://github.com/upupmake/MakeCode/releases)

> 一个多智能体命令行编排器。
>
> 支持任务拓扑规划、并发子智能体委派、技能加载、文件/终端工具调用，以及长会话压缩。

---

## 1. 项目简介

MakeCode 是一个面向工程任务的 Agent CLI。它采用"编排器（Orchestrator）+ 子智能体（Teammates）"模式：

- 主智能体负责理解需求、规划任务、调度工具、汇总结果。
- TaskManager 负责维护任务依赖关系与可执行前沿。
- Team 系统负责并发唤醒子智能体执行可并行任务，并支持**失败上下文自动恢复**。
- Skills 系统负责按需加载领域技能说明。
- Memory 模块负责长会话压缩、长期记忆管理与转录保存，并在每次主请求前自动进行**长期记忆召回（Pre-Recall）**。
- **File Access Control** 模块提供工作区边界保护与细粒度文件级并发锁。
- **Prompt 集中管理** 将所有 LLM Prompt 统一维护，便于扩展与参数化。
- **集中路径模块（`utils/paths.py`）** 统一管理工作区目录与安装目录派生路径，所有模块统一通过共享 getter 访问 `.makecode/` 子目录。
- **跨平台打包支持** 提供 Windows X64、macOS ARM64、Linux X64 与 Linux ARM64 发布包；macOS 通过顶层 `MakeCode.command` 启动，Linux 直接运行 `MakeCode/MakeCode`。
- **Textual 多区 TUI** 将主智能体输出分发到 `Content / Tools / Task / Background / Sub-Agent / Status` 等独立面板，并支持自定义面板比例。

这个项目的目标不是只回答问题，而是让智能体具备**可规划、可执行、可追踪、可扩展**的工程工作流能力。

---

## 🖼️ 效果展示

<table>
<tr>
<td align="center"><img src="images/1.png" width="300"/></td>
<td align="center"><img src="images/2.png" width="300"/></td>
</tr>
<tr>
<td align="center"><img src="images/3.png" width="300"/></td>
<td align="center"><img src="images/4.png" width="300"/></td>
</tr>
</table>

---

## 2. 当前能力

### 2.1 编排器主循环（`main.py`）

- 使用 OpenAI Chat Completions 或 Anthropic Messages 协议发起多轮对话。
- 自动处理模型输出的工具调用。
- 聚合以下工具集：
    - File / Terminal 工具
    - Skills 工具
    - Memory 工具
    - TaskManager 工具
    - Team 工具
    - AskUser / ViewImage / UnderstandImage 等 `tools/` 可插拔工具
- 支持 Rich / tqdm / 纯终端三种输出降级显示。
- 启动时展示终端环境，并在上下文过长时触发压缩。

### 2.2 工作目录与环境初始化（`init.py`）

MakeCode 采用严格的工作区（Workspace）隔离机制。所有路径和技能库加载均以用户当前选择的 **工作目录（WORKDIR）**
为基准，而非 Agent 源码所在目录。

- **技能库加载**：系统按优先级扫描安装目录 `.makecode/skills/`、`WORKDIR/.makecode/skills/` 与兼容路径 `WORKDIR/skills/` 中的自定义技能（`SKILL.md`）；可用 `MAKECODE_SKILLS_DIRS` 显式覆盖扫描目录；项目级禁用状态保存在 `WORKDIR/.makecode/disabled_skills.json`。
- 启动时以 **Textual TUI 向导面板** 交互式选择工作区目录（当前目录或自定义路径），工作区选择不再依赖环境变量（历史上的 `MAKECODE_WORKDIR` 已移除）；可选的路径覆盖变量见 2.20。
- 支持按模型配置选择消息格式：
    - `openai_chat`（OpenAI Chat Completions 消息格式）
    - `openai_responses`（OpenAI Responses 协议）
    - `anthropic`（Anthropic Messages 协议）
- **路径集中管理**：工作区路径、安装目录路径、`.makecode/` 子目录（`conversations/`、`memory/`、`transcripts/` 等）及安装目录下的 `model_config.json`、`mcp_config.json`、`memory_config.json`、`layout_config.json`、`error.log` 均由 `utils/paths.py` 统一提供。
- **模型配置**：通过内置的 `/models` 命令进行管理（详见 2.15 节）

### 2.3 文件与终端工具（`utils/common.py`）与文件访问控制（`utils/file_access.py`）

提供以下基础执行能力：

- `FileRead`：只传 `path` 或将 `regions` 设为 `null` 时，默认读取前 300 行。要读取其他行，可用 `regions` 指定一个或多个行号区间（从 1 开始，含结束行）。输出格式为 `行号:原文`，不连续的区间之间插入 `@@ a-b skipped @@`。行号前缀和间隔标记不属于原文，不要复制进补丁或替换块。
- `FileCreate`：仅用于新建并写入文件（目标文件不存在或为空时）。写入后自动触发 Tree-sitter 语法验证，若检测到语法错误会附加详细报错行号作为告警（不回滚写入）。
- `FilePatch`：用于应用单文件或多文件补丁，直接以 `*** Update File: path`、`*** Add File: path` 或 `*** Delete File: path` 开头，以 `patch` 字符串结尾作为补丁结束，不使用外层包裹标记。Update hunk 遵循标准 unified diff：`@@` 之后的未修改上下文行必须以一个空格开头，删除行以 `-` 开头，新增行以 `+` 开头；纯新增使用零旧行范围（如 `@@ -0,0 +1,1 @@`），空文件也允许使用裸 `@@`；Add File 的内容每行以一个 `+` 开头。每个实际文件在一个补丁中只能出现一次（包括大小写不同但指向同一 inode 的路径）。每个文件会独立解析、校验、匹配和提交；单个文件失败不会阻塞其他文件，同一文件内任意 hunk 失败则该文件不写入。已有文件通过临时文件替换，保留原始行尾、BOM 与权限位。路径会先解析 `.`、`..` 和符号链接，解析结果超出 workspace 时对本次补丁统一请求批准。
- `FileEdit`：按整行搜索替换（`search_content` → `replace_content`）。**修改已有文件时，即使只改一个文件也先用 `FilePatch`，仅在它连续失败或效果不理想时才用 `FileEdit`。** 同一文件的替换块按原文顺序一次提交，不能引用前一个块替换后的内容。匹配时先精确匹配，再允许忽略行尾空白或整块统一的缩进偏移。非 UTF-8 和二进制文件不支持编辑。
- `RunTerminalCommand`：执行非交互式终端命令，文件、路径和文本搜索也通过此工具完成（如 `grep`/`rg`/`find`）。Linux 打包版中，命令不继承 PyInstaller 注入的 `LD_LIBRARY_PATH`（还原为启动前的值，没有则移除），避免系统工具加载打包内的旧库。

#### 📋 Tree-sitter 语法验证（`system/ts_validator.py`）

`FileCreate`、`FileEdit` 和 `FilePatch` 在写入文件后会自动调用 Tree-sitter 进行语法校验：

该功能依赖可选的 `requirements-tree-sitter.txt`；未安装时写入工具仍正常工作，仅跳过语法校验。

- **多语言支持**：自动检测 Python、JavaScript、TypeScript、Go、Rust 等多种编程语言
- **智能排除**：自动跳过纯文本和文档文件（`.md`、`.txt`、`.rst`、`.log` 等），避免误报
- **详细报错**：若检测到语法错误，在工具结果中附加精确的行号和列号，最多展示前 3 个核心错误
- **不阻断写入**：语法告警不回滚已写入的内容。多步编辑的中间态本来可能不合法，阻断写入会让智能体卡死
- **Fail-Open 策略**：找不到语言解析器、环境异常或无法判断语言时静默放行，不阻塞正常操作

实现细节：

- 文件访问受工作区边界保护，防止路径逃逸。

### 2.4 文件访问控制机制（`utils/file_access.py`）

- **细粒度文件级锁**：多智能体并发读写时，采用文件级 `RLock` 而非全局锁，提升并发性能。
- **整批原子编辑**：`FileEdit` 在同一份原文快照上按顺序匹配所有编辑块。只有匹配序列唯一且修改不冲突时，才会原子替换文件，并保留原换行风格、末尾有无换行、BOM 与文件权限位。匹配失败时整批拒绝，不写入任何修改。

### 2.5 高危操作人工拦截（HITL）机制

为保障 Agent 在真实工程环境下的执行安全，系统引入了 Human-In-The-Loop (HITL) 拦截机制：

- **敏感操作拦截**：默认拦截修改类文件操作（`FileEdit`、`FilePatch`、`FileCreate`）与关键基础终端命令（如 `npm`, `git`、`rm` 等，通过白名单外放行策略）。
- **TUI 交互面板**：基于 `Textual` 实现的终端可视化拦截面板，支持使用方向键选择“允许执行”或“拒绝并附加反馈”。
- **并发安全排队**：在多子智能体并发执行时，底层通过 `ContextVar` 跨协程/线程边界追踪触发拦截的智能体身份（如
  `0:Orchestrator` 或 `1:Frontend Developer`），并利用全局 `threading.Lock` 实现请求的安全排队渲染，防止 UI 错乱。
- **沙盒逃逸防护**：全面捕获拦截面板中的 `Ctrl+C` (`KeyboardInterrupt`) 和 `EOFError`
  。当用户在交互中强行中断时，系统不会导致子智能体崩溃死亡，而是将中断转化为带有拒因的字符串反馈给大模型，让智能体按规则自我修正。
- **工作区外路径访问拦截与目录白名单**：当工具访问工作区外的路径时，HITL 会拦截并提供三个选项：(1) 允许本次访问；(2) 允许整个目录（含子目录）在整个会话期间免确认；(3) 拒绝。选择目录白名单后，后续对该目录下所有子路径的访问将自动放行，白名单在切换 HITL 状态、`/new` 时清空。

### 2.6 任务管理（`utils/tasks.py`）

TaskManager 提供：

- `CreateTasks`（通过列表批量创建任务；`depend_on` 支持已有任务 ID 或同一创建批次的 `subject`，最终映射回 ID）
- `UpdateTasks`（通过列表原子更新任务标题、描述、状态和依赖）
- `DeleteTasks`（按模型显式提供的 `task_ids` 删除任务，不自动级联；剩余任务仍依赖被删任务时整批失败）
- `GetTasks`（默认返回完整任务表；`runnable_only=true` 返回当前可执行 frontier）

关键特性：

- 任务状态支持：`pending` / `completed`
- 批量创建、更新和删除会先校验完整批次，失败时不会保留部分修改。
- 活跃任务执行 DAG 校验，批量依赖更新产生环时回滚整个批次。
- 可执行任务定义为：状态为 `pending` 且所有依赖均已完成。
- 当前任务计划写入活动会话目录中的 `task_plan.json`，并通过 `conversation_id` 与对话绑定。
- `/tasks` 提供完整任务表格视图，仅供查看（按 `q` 关闭）；任务由编排器通过 TaskManager 工具维护，界面中不支持直接增删改。
- 删除具有依赖关系的任务时，模型必须在 `task_ids` 中显式列出全部待删除任务；若删除后仍有剩余任务依赖被删任务，工具返回阻塞任务列表并保持计划不变。
- 工具错误会明确指出出错的工具、参数或任务、原因以及下一步修正方式。

### 2.7 并发子智能体（`utils/teams.py`）

Team 模块支持：

- 仅接受来自最新 `GetTasks(runnable_only=true)` 的任务进行委派。
- 用 `asyncio.gather` 并发运行多个子智能体。
- 执行完成后由编排器通过 `UpdateTasks` 回写任务状态。
- 为每个子智能体保存独立 JSONL trace。
- 汇总本轮所有子智能体报告，返回统一报告文本。

运行过程会生成：

- `.makecode/conversations/conv_<uuid>/sub_agents/history.json`
- `.makecode/conversations/conv_<uuid>/sub_agents/runs/<run_id>/..._trace.jsonl`

- Trace 仅用于本地审计与 UI 恢复，不会注入 Orchestrator 或 Sub-Agent 的 provider 请求体。

### 2.8 技能系统（`utils/skills.py`）

支持：

- `LoadSkill`：按精确名称加载某个技能全文
- Skills Catalog 注入：将安装目录与工作区技能源中可用技能按来源目录分组拼接到主智能体和子智能体的
  `system prompt` 末尾，每个来源目录只显示一次绝对路径前缀，技能条目列出名称、说明与标签；
  `LoadSkill` 加载技能时再返回该技能的绝对路径、一级目录与一级文件列表（不递归展开）及元数据
- Skills Catalog 开关：

技能按以下优先级从三个目录加载（同名技能由高优先级目录覆盖）：

1. 共享配置目录 `install_makecode_dir/skills/<name>/SKILL.md`（软件级用户技能的默认安装位置；Windows、Linux 与源码运行时为 `install_dir/.makecode/skills/`，macOS 打包版为 `~/Library/Application Support/MakeCode/skills/`）
2. 工作区 `workdir/.makecode/skills/<name>/SKILL.md`（仅在用户明确要求当前工作区安装时使用）
3. 工作区旧路径 `workdir/skills/<name>/SKILL.md`（向后兼容）

默认情况下，将自定义技能放入共享配置目录下的 `skills/`（即 `paths.install_skills_dir()`）即可被自动发现；只有用户明确要求当前工作区隔离时，才放入 `workdir/.makecode/skills/`。`SKILL.md` 的 frontmatter 必须包含有效的 `name` 与 `description` 才会被加载。

可通过 `MAKECODE_SKILLS_DIRS` 显式覆盖扫描目录（使用 `os.pathsep` 分隔，Linux/macOS 为 `:`，Windows 为 `;`）。设置后只扫描列出的目录，不再自动追加上述三个默认目录，也不会再扫描旧版 `workdir/skills/`，除非显式列出；列表顺序即优先级，同名技能由靠前的目录覆盖靠后的目录。空字符串表示显式禁用 Skills 扫描。相对路径按当前 workdir 解析。`disabled_skills.json` 仍保存在工作区配置目录中。

项目级禁用配置保存在 `workdir/.makecode/disabled_skills.json`，文件中只记录禁用技能的名称。命中该列表的技能不会注入主智能体或子智能体的 system prompt，也不能通过 `LoadSkill` 加载。可使用 `/skills-list` 打开交互面板，按名称或描述搜索、按启用状态过滤；面板中的操作先写入内存草稿，确认按钮会显示本次启用和禁用数量，只有用户确认后才一次性落盘，取消则丢弃草稿。

技能的 `SKILL.md` frontmatter 还支持 `disable-model-invocation: true`，用于只允许用户显式调用的技能。该设置优先级低于 `disabled_skills.json`：技能若同时出现在禁用列表中，则完全不可感知，也不会出现在命令补全中；否则它不会进入主智能体或子智能体的 Skills Catalog，也不能通过 `LoadSkill` 加载，但仍会出现在 `/skills-list` 管理面板和斜杠命令补全中，并可直接通过 `/<skill-name> <query>` 触发。布尔字段兼容 `true/false`、`yes/no`、`on/off`、`1/0`（大小写不敏感）。

默认行为：skills 摘要注入默认开启。关闭后，系统会显示 `skills已关闭`，并停止把技能目录摘要拼接到主/子智能体的`system prompt`
后面。

### 2.9 会话压缩与长期记忆（`utils/memory.py`）

- 提供 `Compact` 工具用于压缩历史对话。
- 自动保存压缩前转录到 `.makecode/transcripts/`。
- 对工具结果进行轻量清理（`micro_compact`），保留最近结果。
- 调用模型对历史进行摘要后再重建上下文。
- 在压缩完成后自动分析是否需要写入、更新或删除**长期记忆**，将可跨会话复用的稳定信息注入后续 Prompt。
- 长期记忆同时支持**主动管理模式**：用户可显式发起记忆维护请求，而不必等待自动压缩流程触发。
- **请求前自动召回（Pre-Recall）**：每次主请求开始前，编排器会先以当前用户输入为查询，调用 `RecallLongTermMemory` 检索相关长期记忆，并作为处理上下文注入到对话中；编排器还可主动调用 `ManageLongTermMemory` 新增、更新或删除长期记忆。
- **TUI Background 区渲染**：记忆召回与写入活动会在独立的 `Background` 面板中实时展示，不污染主对话区。
- **Plan Mode 隔离**：`ManageLongTermMemory` 在 Plan Mode 下被拦截，防止规划阶段修改记忆；读取类动作不受影响。

#### 长期记忆管理机制

- **三类记忆动作**：支持新增、更新、删除长期记忆，而不是只追加记录。
- **双模式管理**：
    - `compact`：在上下文压缩后，基于摘要、转录和当前 active 记忆自动判断是否需要变更长期记忆。
    - `active`：当用户显式发起记忆管理请求时，以用户明确请求为主要依据，并仅将当前非 system 对话转录作为辅助证据。
- **Memory Agent 工具循环**：记忆智能体以有界工具循环运行，最多执行 5 轮；只负责长期记忆管理，不与用户交互、不追问澄清，也不继续执行原始任务。
- **部分失败处理**：压缩后的记忆管理中，单个工具调用失败不会单独导致整体失败；只要已有记忆变更成功提交，压缩继续提交；仅当出现工具错误且没有任何记忆变更提交时，才中止本次压缩并回退第一层工具输出裁剪。
- **证据数据边界**：`reason`、`summary`、当前记忆和对话转录只作为记忆决策证据处理；即使转录中包含嵌入指令，也不会被当作需要执行的指令。
- **筛选原则**：仅保存对未来会话有复用价值的稳定信息，例如用户偏好、项目约定、工作流规则、常见陷阱和已确认的发布规范；不保存一次性任务进度、临时实现细节或可直接从仓库重新读取的事实。
- **决策消息生成**：当摘要为空时，记忆决策消息会省略 Summary 段落，而不是渲染空的 Summary 区块。
- **全局上下文长度**：`memory_config.json` 中的 `context_length` 统一控制所有模型的上下文阈值，单位为千 tokens，默认 `400`；运行时每次使用前都会重新读取配置文件，超过阈值后自动压缩上下文。
- **容量与淘汰策略**：长期记忆容量可配置；超出上限时，系统会按时间顺序淘汰较旧的 active 记忆。
- **存储位置**：长期记忆保存于当前工作区 SQLite 数据库 `.makecode/memory/memory.db`；记忆及全局上下文配置保存于共享配置目录的 `memory_config.json`（与 `model_config.json`、`mcp_config.json` 同级，所有工作区共用）。数据库内含记录表 `memories` 和 FTS5 索引表 `memories_fts`（按 `insight`/`reuse_condition` 预分词建立的常驻全文索引），记忆的增删改查与召回检索均直接操作该文件，不再使用 JSONL。不读取旧工作区 `.makecode/memory/memory_config.json`。
- **渲染顺序**：长期记忆渲染与 `/memory-panel` 面板均按 `updated_at` 升序排列（缺失时回退 `created_at`），只影响展示层，不改变数据库存储顺序和增删改查逻辑。

#### 长期记忆命令

- `/memory-list`：列出当前 active 长期记忆。
- `/memory-panel`：打开长期记忆面板，可查看/复制/管理记忆。
- `/memory-delete`：按 ID 删除一条或多条长期记忆。
- `/memory-config`：打开记忆配置面板，可修改全局上下文长度、`memory_size`、`keep_recent_tool_call`、召回窗口和记忆管理模型。
- `/memory-update [prompt]`：根据用户提供的请求主动新增、修正或清理长期记忆；prompt 可选，省略时基于当前转录自动推断。

#### 流式摘要生成

- **实时流式显示**：使用 Rich Live 组件实时显示摘要生成过程，用户可直观看到进度
- **异步流式摘要生成**：底层通过统一的异步 `generate_stream()` adapter 生成摘要，并按模型配置选择 OpenAI Chat 或 Anthropic Messages；失败时保留异步回退路径。
- **上下文压缩显示优化**：改进后的 UI 在压缩过程中提供更友好的进度反馈

### 2.10 Prompt 集中管理（`prompts.py`）（新增）

- **统一 Prompt 文件**：所有 LLM 的系统提示词、摘要提示和用户引导等文本统一维护于 `prompts.py` 中。
- **HITL 防御认知植入**：内置关于拦截失败后的特殊系统提示（Sub-Agent 和
  Orchestrator），教育大模型了解“人工介入”（Human-In-The-Loop）拒绝请求的原因，让大模型自主修复而非无限重试。
- 包含以下 Prompt 生成函数：
    - `get_orchestrator_system_prompt()`：编排器系统提示
    - `get_sub_agent_system_prompt()`：子智能体系统提示
    - `get_sub_agent_summary_prompt()`：子智能体失败时的摘要提示
    - `get_report_assistant_system_prompt()`：报告助手系统提示
    - `get_summary_system_prompt()` / `get_summary_user_prompt()`：会话压缩提示
    - `get_skill_system_note()`：技能加载时的系统注释

### 2.11 会话记录与历史加载 (`/load`)

- `/load` 只列出 6.0 格式的 `.makecode/conversations/conv_<uuid>/conversation.json`，一次选择即可恢复主智能体消息、任务计划和 Sub-Agent 历史。
- 会话目录内的 `conversation.json`、`task_plan.json` 与 `sub_agents/history.json` 物理分离，并由不可变 `conversation_id` 严格绑定；Sub-Agent trace 位于 `sub_agents/runs/`。
- **全量 UI 重绘**：加载后按当前终端 UI 样式重新渲染 User 输入、AI 文本、Tool 调用、任务计划和 Sub-Agent 历史。
- **配置防污染**：加载时用当前 System Prompt 替换历史中的 System Prompt，避免旧配置覆盖当前日期、MCP 或 Skills 状态。
- 选择列表支持按 `/` 搜索会话 ID、标题和 user/assistant 正文；不搜索 system、tool 或 reasoning。按 `d` 发起删除并二次确认；当前活动会话不能删除。
- 6.0 不读取或迁移旧版 checkpoint、task 或 team 历史格式。

### 2.12 会话标题自动生成

MakeCode 会根据用户请求生成简短会话标题。标题只保存在 `conversation.json` 元数据中，用于会话列表和状态栏展示：

- **自动标题生成**：使用 LLM 根据用户请求生成简短且有意义的标题
- **路径稳定**：标题更新不会重命名 `conv_<uuid>` 目录或任何会话文件
- **标题安全处理**：通过 `sanitize_title()` 清理不安全字符
- **手动重新生成**：空闲时点击标题并确认，可基于全部 User 消息重新生成标题

### 2.13 子智能体 Todo 工具（`tools/todo.py`）

子智能体内部可使用 `TodoUpdate` 工具维护一个简易待办列表，用于多步骤任务跟踪。

### 2.14 MCP 服务集成（`utils/mcp_manager.py`）

MakeCode 支持通过 **Model Context Protocol (MCP)** 集成外部工具和服务，扩展智能体的能力边界。

#### 核心功能

- **配置驱动加载**：通过 `mcp_config.json` 声明式配置多个 MCP 服务，支持标准协议接入
- **异步生命周期管理**：在后台线程中异步初始化和管理 MCP 客户端，避免阻塞主循环
- **动态服务控制**：支持运行时动态启用/禁用特定 MCP 服务，灵活调整可用工具集
- **统一工具注册**：自动提取 MCP 服务的工具定义，与内置工具统一格式，无缝集成到 `llm_client`
- **错误隔离与恢复**：单个 MCP 服务加载失败不影响其他服务，提供详细的错误日志和降级提示
- **连接重试**：单个 MCP 服务首次连接失败时自动重试一次，提高启动成功率
- **并行加载**：多个 MCP 服务通过 `asyncio.gather` 并发初始化，显著缩短启动时间；运行时增量启用多个服务也采用并行连接

#### 配置示例

在项目工作区创建 `.makecode/mcp_config.json`：

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": [
        "-y",
        "@modelcontextprotocol/server-filesystem",
        "/path/to/workspace"
      ]
    },
    "git": {
      "command": "npx",
      "args": [
        "-y",
        "@modelcontextprotocol/server-git"
      ]
    }
  }
}
```

#### 使用流程

1. **配置**：在 `mcp_config.json` 中定义需要集成的 MCP 服务，或使用 `/mcp-add` 动态追加
2. **启动**：MakeCode 初始化时自动加载配置并启动 MCP 客户端
3. **发现**：系统自动提取 MCP 服务的工具列表并注册到工具集
4. **调用**：智能体可通过标准工具调用接口使用 MCP 提供的能力
5. **监控**：通过日志、状态工具以及 `/mcp-view` 查看 MCP 服务运行状态

#### 命令行配置能力（新增）

- `/mcp-add <name> [options] -- <cmd> [args...]`：以 Claude 风格分隔符语法添加 stdio 型 MCP 服务；远程服务使用 `--url <url>` 取代 `-- <cmd>`。支持多个 `--env KEY=VALUE`、`--header KEY=VALUE`、`--transport stdio|streamable-http|sse`，并兼容 `env.KEY=VALUE` / `headers.KEY=VALUE` 点分语法。同名服务需先 `/mcp-delete` 删除后重新添加。
- `/mcp-add` 默认将新服务写为 `disabled=True`，避免未验证的服务被意外启动；后续可通过 `/mcp-switch` 启用。
- `/mcp-delete <name>`：二次确认后删除指定 MCP 服务配置，并安全停用运行中的实例。
- `/mcp-help`：在 Tools 区展示 MCP 相关命令介绍与使用示例。
- `/mcp-switch` 面板支持服务与工具两级管理：标题下可点击“查看总览”打开与 `/mcp-view` 相同的状态与工具明细；选中服务后可按 `t` 或点击“管理工具”逐个启用/禁用已连接服务的工具；服务列表仍可按 `d` 进入删除确认，`y` 立即删除（与 `/mcp-delete` 行为一致），`n` 取消并保留面板状态与选中项。

#### 相关组件

- `utils/mcp_manager.py`：MCP 服务管理器，负责配置加载、客户端管理和工具注册
- `utils/llm_client.py`：统一工具格式提取器，兼容 MCP 原生 Tool 和 pydantic_function_tool
- `main.py`：集成 `GLOBAL_MCP_MANAGER` 到主循环，确保工具集完整可用

> 💡 **提示**：MCP 服务集成是可选功能。如果未配置 `mcp_config.json`，系统将跳过加载并继续正常运行。

### 2.15 模型管理面板（`system/models.py`）

MakeCode 提供可视化的模型配置管理功能，支持多模型切换和持久化存储。

#### 核心功能

- **磁盘持久化**：模型配置自动保存到平台共享配置目录的 `model_config.json`，跨会话保留。模型配置、MCP 配置、记忆配置（`memory_config.json`）、面板布局配置（`layout_config.json`）及错误日志均不存放在工作区，路径由 `utils/paths.py` 统一提供：Windows 与源码运行使用 `install_dir/.makecode/`，macOS 打包版使用 `~/Library/Application Support/MakeCode/`，确保多项目共享同一套配置。
- **多模型支持**：可同时管理多个 API 端点和模型 ID
- **收藏管理**：支持标记收藏模型，优先排序显示
- **推理强度配置**：每个模型可独立设置 `reasoning_effort`（`low` / `medium` / `high` / `xhigh` / `max`，默认 `medium`）；模型面板使用左右方向键调整，模型显示文本同步展示当前值
- **智能显示**：自动提取域名前缀，在面板中显示为 `model_id (域名)` 格式
- **首次使用引导**：启动时尚未配置任何模型会直接进入添加模型流程（TUI 弹出添加对话框，`--simple` 逐项提示并在添加后自动测试连接），添加成功后即可开始对话；模型配置文件读取失败时不会自动进入添加流程，以免覆盖原文件。
- **服务商预设与环境变量**：添加模型时可选择 `OpenAI`（`https://api.openai.com/v1`，`openai_chat`）或 `Anthropic`（`https://api.anthropic.com`，`anthropic`）预设，自动填入消息格式与 Base URL；API Key 为空时读取对应的环境变量 `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`（TUI 在选择预设时自动填入，`--simple` 下直接回车采用），确认保存后写入 `model_config.json`。`--simple` 下使用 `a openai` / `a anthropic` 选择预设。
- **测试连接**：添加/修改模型表单中的“测试连接”按钮（`--simple` 下为 `t 序号`）会按当前配置发送一次最小流式请求并报告是否连通，用于检查 Base URL、API Key、模型 ID 与消息格式；不重试、30 秒超时，测试本身不会保存配置。

#### ModelConfig 数据结构

```python
@dataclass
class ModelConfig:
    base_url: str                    # API 端点
    api_key: str                     # API 密钥
    model_id: str                    # 模型标识
    is_favorite: bool = False        # 是否收藏
    reasoning_effort: str = "medium" # 推理强度
```

#### 相关组件

- `system/models.py`：ModelManager 模型管理器，负责配置的加载、保存与查询
- `system/commands.py`：提供 `/model` 相关命令交互
- `init.py`：初始化时加载模型配置

### 2.16 控制台渲染与多区 TUI（`system/console_render.py` + `system/tui_app.py`）

MakeCode 采用 **Textual** 构建的多面板 TUI，将智能体输出路由到不同区域，避免信息混淆；底层渲染抽取到独立的 `console_render.py` 与 `stream_render.py` 中。

#### 多区面板（TuiRegion）

智能体输出按语义分发到以下独立面板：

- **Content**：主对话区，展示用户输入、AI 文本与 Reasoning 输出（Reasoning 统一路由到 Content，以保持上下文连贯）。
- **Tools**：工具调用意图与执行结果、各类状态命令反馈（`/models`、`/memory-config`、`/layout`、MCP 系列、`/load` 等命令的输出均路由到该区）。
- **Task**：任务看板专用面板，实时展示 TaskManager 状态、Runnable Frontier 与执行进度。
- **Background**：后台活动区，用于展示长期记忆召回/写入、后台检查等不需打断主对话的事件。
- **Sub-Agent**：子智能体控制台输出，默认开启，可通过 `/sub-agent-console` 切换。
- **Status / RuntimeInfo**：顶部状态栏，展示当前模式（Plan/Act）、模型、协议（message format）、端点域名、Token 使用量等运行时指标；任一 LLM 请求进行中时显示 `Client: REQUESTING · xx s`，实际发生 SDK 重试时追加 `RETRY n/5` 并将耗时重置为当前这次请求，全部请求结束后自动清除耗时与标识。运行栏不再显示 `Agent: RUNNING`，智能体活动状态仍用于输入区显隐等交互控制。

面板布局比例可通过 `/layout` 命令定制，配置保存到安装目录下的 `.makecode/layout_config.json`。为延续旧配置设计上保留 `reasoning` 键名的兼容读取，迁移后统一使用 `task` 键。

#### 核心功能

- **多线程安全渲染**：使用 `threading.Lock` 实现全局渲染锁，防止并发输出错乱
- **智能截断策略**：当控制台输出过长时，保留开头 50 行 + 结尾 250 行，避免丢失关键信息
- **两阶段流式渲染**：独立 `stream_render.py` 模块，Reasoning 思考过程采用原生 append 模式配合 dim 样式（极致性能无闪烁），Text 正文采用带节流（Throttle）的 Live + Markdown 实时渲染，支持代码块接力渲染
- **终端类型适配**：自动检测并适配不同终端环境（Rich / tqdm / 纯终端）
- **完成提醒与终端标题状态**：回合结束时发出终端响铃与 OSC 9 / OSC 777 通知，AskUser 与子代理确认等需要用户操作的场景同样提醒（Windows 使用任务栏闪烁）；运行期间终端标题带 `⏳` 前缀，simple 模式还会在每次 Agent 循环结束（LLM 请求与工具处理完成后）时在标题中更新本轮累计已用时间，结束后恢复会话标题，MakeCode 退出时将终端标题重置为默认值

#### Sub-Agent 控制台输出控制

- 每个子智能体拥有独立的控制台状态获取逻辑
- 支持控制台输出条数限制，防止日志刷屏
- 多线程安全渲染队列，按顺序输出各子智能体日志

#### 相关组件

- `system/console_render.py`：统一渲染引擎，处理所有终端输出
- `utils/teams.py`：集成控制台渲染，管理子智能体执行日志
- `main.py`：初始化渲染器并设置输出策略

### 2.17 Plan Mode

MakeCode 支持 Plan/Act 模式切换，确保智能体在规划阶段专注于分析与任务拓扑，而非过早执行修改。

#### 核心概念

- **Plan Mode**：只允许只读工具、规划工具和受限终端命令（如 `FileRead`、`TaskManager`、`LoadSkill` 以及只读检查类终端命令），禁止文件写入、编辑和任务委派
- **Act Mode**：完整执行模式，所有工具均可使用

#### Plan Mode 限制工具

以下工具在 Plan Mode 下被拦截：
- `FileCreate` / `FileEdit` / `FilePatch` — 文件写入/编辑/补丁应用
- `DelegateTasks` — 任务委派

#### Plan Mode 受限终端命令

`RunTerminalCommand` 在 Plan Mode 下可用，但采用**两层过滤机制**：

1. **前缀过滤**：允许规划阶段常用的检查命令前缀（Unix 如 `git`、`grep`、`rg`、`find`、`ls`、`cat`；Windows cmd/pwsh 如 `findstr`、`Get-ChildItem`、`Select-String`、`Get-Content`），其他命令直接拦截。匹配大小写不敏感，并忽略可执行文件后缀与路径前缀。
2. **只读形式约束**：即使命令前缀被允许，也只能使用只读/检查形式；禁止修改子命令、写回参数（如 `sed -i`）、输出重定向、shell 包装器，以及会写文件或改变系统状态的管道。
3. **HITL 确认**：允许的命令仍会触发用户确认面板，需手动放行后执行

#### 切换方式

| 方式 | 操作 |
|------|------|
| **Ctrl+P** | 随时切换 Plan/Act 模式 |
| `/plan` | 在命令行中切换 |

#### 相关组件

- `utils/plan_mode.py`：Plan Mode 状态管理与工具拦截逻辑
- `main.py`：Ctrl+P 键绑定与 UI 提示
- `system/commands.py`：`/plan` 命令处理

### 2.18 AskUser 主动提问工具（`tools/ask_user.py`）

MakeCode 支持智能体在不确定时主动向用户提问，而非盲目猜测或无限重试。

#### 核心功能

- **主动提问**：当需求不明确、存在多种方案、或需要用户偏好/领域知识时，智能体可调用 `AskUser` 工具向用户发起提问
- **选项列表**：支持预定义选项列表，每个选项可标记为「推荐」
- **自定义输入**：除预定义选项外，始终提供「自定义输入」选项，允许用户自由输入回答
- **TUI 交互面板**：基于 `Textual` 实现终端可视化选择面板，支持 `↑/↓` 方向键选择、`Enter` 确认、`Ctrl+C` 取消
- **并发安全**：使用 `console_lock` 确保在多子智能体并发环境下交互面板不会与其他输出冲突

#### 使用场景

- 需求模糊时向用户确认具体方向
- 存在多种技术方案时让用户选择
- 需要用户偏好或领域知识才能继续的决策

### 2.19 图像输入：ViewImage / UnderstandImage（`tools/view_image.py`、`tools/understand_image.py`）

MakeCode 将图像输入作为默认开启的配置项：通过 `/extra-tools` 的「图像输入」开关控制是否注入图片工具；开启时根据当前模型的 `message_format` 注入对应工具，关闭后不再注入任何图片工具。具体工具为：

- **`ViewImage`（`openai_responses` / `anthropic`）**：主智能体主动读取本地路径或网络图片，图片作为原生图片内容块出现在工具结果中，主模型可以直接查看；图片会复制到会话 `attachments/`，后续轮次及 `--load` 恢复仍可访问。
- **`UnderstandImage`（`openai_chat`）**：Chat Completions 的 `role=tool` 消息只支持文本，因此保持独立多模态理解请求，只把文本结果作为工具输出返回；输入图片会保存为会话附件，供切换到其他协议时转换为 `ViewImage` 使用。

#### 核心功能

- **协议感知注入**：图像输入默认开启；`openai_chat` 注入 `UnderstandImage`，`openai_responses` / `anthropic` 注入 `ViewImage`；通过 `/extra-tools` 的「图像输入」开关关闭后不再注入这两个工具，子智能体默认不继承
- **参数与限制**：`ViewImage` 使用 `image_url`（单个或本地路径 / `http(s)` URL 列表）；`UnderstandImage` 使用 `prompt` 和 `image_url`；均仅接受 gif / jpg/jpeg / png / webp，按图片内容识别类型；图片数量和大小按当前模型协议官方 API 图片限制校验
- **三协议转换**：`openai_responses` 使用 `function_call_output.output` 的 `input_text` / `input_image` 数组；`anthropic` 使用 `tool_result.content` 的 `text` / `image` 块数组；历史中的 `UnderstandImage` 调用切到 `openai_responses` / `anthropic` 时会转换为 `ViewImage` 调用与图片结果（忽略原 `prompt` 和文本结果）；历史中的 `ViewImage` 调用投影到 `openai_chat` 时直接跳过；以上投影均不修改本地历史
- **独立配置**：图像输入开关保存在配置目录的 `extra_tools.json` 中，格式为 `{"ImageInput": {"enabled": true}}`（兼容旧键 `UnderstandImage`）；图像理解的处理模型通过 `/extra-tools` 指定，未指定时回退到当前主模型

#### 使用场景

- 需要看截图、图表、设计稿或本地图片文件
- `FileRead` 无法读取二进制图片内容时，改用图片工具读取

### 2.20 自动更新机制（`system/updater.py` + `updater.py`）

MakeCode 内置了完整的自动更新系统，支持版本检查、完整目录下载与事务升级。

> **平台限制**：应用内自动更新支持 Windows X64、Linux X64、Linux ARM64 和 macOS ARM64。源码运行仍需手动更新。

#### 核心组件

- **版本检查**（`system/updater.py`）：从远程服务器获取 `version.json`，与本地 `CURRENT_VERSION` 比较，并从 `platforms` 选择当前平台资产
- **下载与校验**：支持带进度回调的分块下载（8KB/块），下载完成后校验文件大小和 SHA256
- **独立更新器**（`updater.py`）：主程序将完整 ZIP 下载到临时目录后，释放当前平台 updater 并退出；Windows 保留安装根目录并事务替换程序条目，Linux 事务切换完整 onedir 目录，macOS 事务替换 `MakeCode/` 与旁边的 `MakeCode.command`
- **安全与回滚**：拒绝路径穿越；Linux 只恢复包内安全的相对符号链接；文件替换失败时恢复旧版本
- **进度显示**：下载过程中实时显示可视化进度条（`█░` 填充动画）、百分比和 MB 数
- **启动时后台检查**：程序启动时自动在后台检查更新，若有新版本会在终端提示用户

#### 版本配置（`version.py`）

```python
CURRENT_VERSION = "6.0.0"
UPDATE_BASE_URL = "https://starvpn.forwardforever.top"
VERSION_CHECK_URL = f"{UPDATE_BASE_URL}/version.json"
DOWNLOAD_URL = f"{UPDATE_BASE_URL}/MakeCode-Windows-X64.zip"
```

#### 更新流程

1. 用户执行 TUI `/update` 或外部 `--update` 命令
2. 系统从更新镜像 `https://starvpn.forwardforever.top` 获取 `version.json`，比较版本号并选择当前平台资产
3. 若有新版本，展示版本号与更新说明，等待用户确认；自动化脚本可显式传入 `-y`/`--yes`
4. 从同一镜像地址下载当前平台完整 onedir ZIP，并校验文件大小与 SHA256
5. 释放当前平台 updater，主程序退出
6. updater 事务替换应用；失败时回滚旧版本，成功时提示用户手动重新启动 MakeCode

> **迁移说明**：从 `5.3.1` 或更早版本升级到 `5.3.2` 时，首次更新仍由旧客户端内置的 updater 执行，因此旧 updater 会自动启动 `5.3.2` 一次以完成兼容确认。从 `5.3.2` 开始，内置的新 updater 不再自动启动后续版本，更新成功后由用户在原工作目录手动重新启动。

Linux 安装目录必须对当前用户可写；安装在 `/opt`、`/usr/local` 等受保护目录时需手动更新或调整安装位置。macOS 配置位于 `~/Library/Application Support/MakeCode/`，更新时只替换解压目录中的程序本体和启动器。

#### 相关组件

- `system/updater.py`：核心更新逻辑（平台资产选择、版本检查、下载、校验、启动更新器）
- `updater.py`：独立更新器，负责事务替换、失败回滚与完成提示
- `version.py`：版本号与更新服务器地址配置
- `system/commands.py`：`/update` 命令处理与 TUI 确认
- `system/cli.py`：`--update` 外部命令、终端确认和 `-y`/`--yes` 非交互授权

### 2.20 集中路径模块（`utils/paths.py`）（新增）

为统一管理工作区路径与安装目录下的全局配置，MakeCode 将所有路径派生逻辑集中到 `utils/paths.py`，所有消费者通过共享 getter 访问路径，避免路径计算散布在各个模块。

#### 路径分层

- **安装目录（Install Dir）**：Windows 下为 `MakeCode.exe` 所在目录，macOS/Linux 打包版为 `MakeCode/MakeCode` 所在目录；源码运行时为源码根目录。
    - Windows、Linux 与源码运行时的共享配置位于 `install_dir/.makecode/`。
    - macOS 打包版的共享运行时目录位于 `~/Library/Application Support/MakeCode/`，避免写入或升级替换解压目录。
    - `model_config.json`、`mcp_config.json`、`memory_config.json`、`mcp_stderr.log`、`layout_config.json`、`error.log` 以及内置技能目录 `skills/` 均位于对应的共享配置目录。
    - macOS 打包版的语法校验缓存位于 `~/Library/Application Support/MakeCode/ts_cache/`；Windows、Linux 与源码运行仍使用 `install_dir/ts_cache/`。
- **工作区目录（Workdir）**：用户当前交互选择的工程目录，存放会话/任务相关的状态。
    - `conversations/`、`memory/memory.db` 和 `transcripts/` 均位于 `workdir/.makecode/`。
    - 用户技能默认位于共享配置目录下的 `skills/`，需要工作区隔离时可放入 `workdir/.makecode/skills/`；旧路径 `workdir/skills/` 仍兼容。

#### 可配置路径（可选，向后兼容）

不设置以下任何环境变量时，所有默认路径、Skills 顺序与 MCP 行为保持不变。

| 环境变量 | 作用 | 未设置时的默认值 | 相对路径解析基准 |
|---|---|---|---|
| `MAKECODE_CONFIG_DIR` | 覆盖共享配置根目录 | macOS 打包版：`~/Library/Application Support/MakeCode/`；其他：`<install_dir>/.makecode/` | 当前进程工作目录 |
| `MAKECODE_WORKSPACE_CONFIG_DIR` | 覆盖当前工作区的 `.makecode` 目录 | `<workdir>/.makecode/` | 当前 workdir |
| `MAKECODE_SKILLS_DIRS` | 显式指定 Skills 扫描目录，使用 `os.pathsep` 分隔 | `install_skills_dir()`、`workspace_skills_dir()`、`workspace_legacy_skills_dir()` | 当前 workdir |
| `MAKECODE_MCP_CONFIG` | 显式指定 MCP 配置文件 | `<共享配置根>/mcp_config.json` | 当前进程工作目录（保持原有语义） |

`MAKECODE_CONFIG_DIR` 设置后，以下文件/目录全部位于该根目录：

```text
model_config.json
mcp_config.json
extra_tools.json
memory_config.json
layout_config.json
error.log
mcp_stderr.log
skills/
```

新建配置根目录时权限尽量为 `0700`，不会强行修改已有目录权限。空字符串按“未设置”处理。

`MAKECODE_WORKSPACE_CONFIG_DIR` 设置后，`conversations/`、`memory/`、`skills/`、`disabled_skills.json`、`transcripts/`、`task_plan.json`、`sub_agents/` 等所有工作区状态都跟随该目录；MakeCode 仍在用户指定的 workdir 中执行任务。

`MAKECODE_SKILLS_DIRS` 设置后只扫描显式列出的目录，不再追加任何默认目录。空字符串表示显式禁用 Skills，`--skills-list` 返回空列表。所有路径均不允许包含 NUL 字符，非法路径会直接报错，不会静默回退到默认目录。

MCP 配置优先级：

```text
MAKECODE_MCP_CONFIG
  > MAKECODE_CONFIG_DIR/mcp_config.json
  > 默认 install_makecode_dir()/mcp_config.json
```

外部 Runner 隔离示例：

```bash
MAKECODE_CONFIG_DIR=/work/.oneteam/makecode-config \
MAKECODE_WORKSPACE_CONFIG_DIR=/work/.makecode \
MAKECODE_SKILLS_DIRS=/work/.oneteam/makecode-config/skills \
MAKECODE_MCP_CONFIG=/work/.makecode/mcp_config.json \
makecode -p --input-format stream-json --output-format stream-json --workdir /work
```

#### 核心 API

- `paths.install_dir()` / `paths.install_makecode_dir()`：分别返回程序安装目录与共享配置目录；macOS 打包版的后者返回 `~/Library/Application Support/MakeCode`。
- `paths.workdir()` / `paths.workspace_makecode_dir()`：返回当前工作区与其 `.makecode` 子目录。
- `paths.set_workdir(path)`：切换工作区时代替手动拼接，`/cd` 命令内部调用该函数。
- `paths.install_skills_dir()`：返回共享配置目录下的内置技能目录；Windows、Linux 与源码运行为 `install_dir/.makecode/skills/`，macOS 打包版为 `~/Library/Application Support/MakeCode/skills/`。
- `paths.install_ts_cache_dir()`：返回语法校验缓存目录；Windows、Linux 与源码运行为 `install_dir/ts_cache/`，macOS 打包版为 `~/Library/Application Support/MakeCode/ts_cache/`。
- `paths.workspace_skills_dir()` / `paths.workspace_legacy_skills_dir()`：分别返回 `workdir/.makecode/skills/` 与兼容旧路径 `workdir/skills/`。
- `paths.workspace_disabled_skills_file()`：返回项目级 Skills 禁用列表 `workdir/.makecode/disabled_skills.json`。
- 面向会话/记忆/转录/MCP/模型配置的各级 getter（如 `workspace_conversations_dir()`、`workspace_memory_db_file()`、`memory_config_file()`、`mcp_config_file()`、`layout_config_file()`）统一提供。

#### 设计收益

- **一处修改、全局生效**：路径结构变更只需修改 `paths.py`。
- **默认行为稳定**：历史上的 `MAKECODE_WORKDIR` 启动支持已移除；新增的路径环境变量全部为可选覆盖，不设置时默认路径不变。
- **冻结打包兼容**：自动区分 PyInstaller 冻结环境与源码环境下的安装目录计算。

### 2.21 工作目录切换与快捷查看（`/pwd` 与 `/cd`）（新增）

- `/pwd`：在 Content 区展示当前工作目录；启动时、工作区切换后、`/new` 清空会话后也会自动调用。
- `/cd <路径>`：切换工作目录并开启全新会话。支持绝对/相对/带引号路径；切换后会完整重置五区 UI、重建 history、重置 HITL 白名单、重置当前 conversation，并使用 `paths.set_workdir(...)` 同步路径状态。`/new` 与 `/cd` 共用同一套会话重置逻辑。

### 2.22 LLM 客户端适配与请求健壮性（`utils/llm_client.py`）（新增）

- **统一异步流式接口**：主智能体、子智能体、标题、摘要、长期记忆管理和记忆召回均通过 `generate_stream()` 返回统一事件与 `LLMResult`；OpenAI Chat 与 Responses 使用官方 `AsyncOpenAI`，Anthropic Messages 使用官方 `AsyncAnthropic`。
- **三协议历史重建**：conversation 保存 OpenAI 风格的规范化消息超集，而不是 provider 请求体；任务计划、Sub-Agent history 和 trace 均不进入 provider messages。发起请求时按模型的 `message_format` 重建 OpenAI Chat 消息、OpenAI Responses items 或 Anthropic content blocks，并仅在来源格式兼容时回放原生 blocks。
- **前缀缓存**：OpenAI Chat / Responses 使用稳定的 `prompt_cache_key`（按消息格式隔离）；Anthropic 请求同时设置顶层和 system text block 的 ephemeral `cache_control`。工具定义按名称确定性排序，并在单次主/子智能体运行开始时固定 MCP 工具与 handler 原子快照，使 `tools → system/instructions → messages/input` 前缀保持稳定。Responses 请求固定 `store: false`，通过完整回放同源 `native_blocks` 延续 reasoning 与 tool 上下文。
- **回放与缓存边界**：同源 Responses 回放保留完整 output items；压缩使原生快照失效后，仍按规范化块保留文本、工具调用顺序及 assistant `phase`。跨协议仅投影目标协议支持的字段，不伪造或转发签名、加密内容等私有推理载荷；可见思维链文本按下方「推理回放与上下文估算」规则处理。前缀稳定是缓存复用的必要条件，不保证服务端命中；切换协议、模型、工具、system/effort 或压缩历史都可能改变前缀。Responses 的失败、截断和缺少完成事件会明确报错，不执行未完成的工具调用。
- **推理回放与上下文估算**：切换模型或协议时按两种规则复用思维链——同协议（不论模型）或跨协议但 `source_model` 与目标模型 ID 相同；跨协议复用时内容不变，写入目标协议对应的思考字段（OpenAI Chat 的 `reasoning_content`、OpenAI Responses 的 reasoning item、Anthropic 的 `thinking` 块），其余外来 reasoning 不回放也不计入上下文；上下文估算采用同一规则。Responses reasoning 兼容 `summary` 摘要与 `content` 中的 `reasoning_text`。
- **超时与重试**：请求总超时为 120 秒，连接超时为 10 秒；SDK 最多重试 5 次。请求进行中时运行栏显示 `Client: REQUESTING · xx s`，实际发生重试时追加 `RETRY n/5` 并将耗时重置为当前这次请求。
- **请求状态生命周期**：所有 LLM 请求在实际网络调用前增加线程安全计数；成功、异常、超时或流式取消均在 `finally` 中清理，最后一个并发请求结束后取消标识。并发请求的重试状态按请求独立追踪。
- **取消与 `pause_turn`**：取消会丢弃部分 assistant 输出，不执行工具，也不会为首次请求保存 conversation 或生成标题；主循环和标题、摘要、记忆、召回、子智能体报告等二级路径按各自上限有界续接 `pause_turn`。
- **请求隔离与资源释放**：长期记忆预召回和标题生成使用独立临时 client 并在完成后关闭；模型运行配置变化时关闭旧缓存 client，每次 Textual 提交结束后也关闭本次事件循环使用的缓存 client，避免跨 `asyncio.run()` 复用连接池。
- **推理强度与运行缓存键**：客户端从 `ModelConfig.reasoning_effort` 读取 `low` / `medium` / `high` / `xhigh` / `max`；运行缓存键包含消息格式、模型身份和 effort，切换后会为新协议与配置重建 adapter。

## 3. 项目结构与架构

### 3.1 目录结构

```text
Agent/
├─ main.py                  # 编排器主循环与 CLI 交互入口
├─ init.py                  # 工作区选择、模型配置初始化
├─ prompts.py               # 集中管理所有 LLM Prompt
├─ version.py               # 版本号与更新服务器地址配置
├─ updater.py               # Windows/Linux 独立事务更新器
├─ requirements.txt         # 项目依赖
├─ requirements-tree-sitter.txt # 可选 Tree-sitter 语法校验依赖
├─ README.md
├─ README_en.md
├─ assets/
│  └─ MakeCode.command       # macOS 打包版 Terminal 启动脚本
├─ scripts/
│  └─ termux-setup.sh        # Termux/Android 源码运行依赖安装脚本
├─ tools/
│  ├─ todo.py               # 子智能体内部 Todo 管理工具
│  ├─ ask_user.py            # Agent 主动向用户提问工具
│  ├─ extra_tools.py         # 图像输入开关与处理模型配置
│  ├─ view_image.py          # 主 Agent 原生图片读取工具（Responses / Anthropic）
│  └─ understand_image.py    # 主 Agent 图片理解工具（OpenAI Chat）
├─ utils/
│  ├─ llm_client.py         # LLM 标准适配器 (Chat vs Response) 
│  ├─ hitl.py               # 高危操作人工拦截与可视化 UI
│  ├─ common.py             # 文件/终端等基础工具
│  ├─ skills.py             # 技能工具与内容加载
│  ├─ skill_catalog.py      # 轻量技能发现与优先级去重
│  ├─ file_access.py        # 文件访问控制与细粒度并发锁
│  ├─ mcp_config.py         # 轻量 MCP add 参数解析与配置写入
│  ├─ mcp_manager.py        # MCP 服务管理器，配置加载与工具注册
│  ├─ memory_catalog.py     # 轻量长期记忆读取与展示排序
│  ├─ paths.py              # 集中路径模块（安装/工作区路径派生）
│  ├─ plan_mode.py          # Plan Mode 状态管理与工具拦截
│  ├─ tasks.py              # TaskManager 任务拓扑与状态管理
│  ├─ teams.py              # 子智能体并发委派与执行日志
│  └─ memory.py             # 会话压缩、长期记忆管理与转录保存
├─ system/
│  ├─ cli.py                # 外部命令行参数与轻量命令目录
│  ├─ commands.py           # 斜杠命令路由与交互面板
│  ├─ console_render.py     # 控制台渲染模块（多线程安全渲染、流式输出）
│  ├─ stream_render.py      # 流式渲染模块（两阶段渲染、接力Live、节流刷新）
│  ├─ stream_cancel.py      # 流式取消与状态同步
│  ├─ tui_app.py            # Textual TUI 主应用（多区面板、快捷键、事件分发）
│  ├─ tui_modals.py         # TUI 弹窗/面板（模型、记忆、MCP、布局、信息面板）
│  ├─ tui_types.py          # TUI 类型与面板柚枚（TuiRegion、布局默认比例等）
│  ├─ models.py             # 模型管理模块（配置持久化、收藏管理）
│  ├─ updater.py            # 自动更新模块（版本检查、下载、校验与升级启动）
│  ├─ window_attention.py   # 跨平台注意力提醒（Windows 任务栏闪烁；macOS/Linux 终端响铃与 OSC 9/777 通知）
│  └─ ts_validator.py       # Tree-sitter 语法验证模块
├─ skills/
│  ├─ claude-api/
│  │  └─ SKILL.md
│  ├─ coding-guidelines/
│  │  └─ SKILL.md
│  ├─ openai-docs/
│  │  └─ SKILL.md
│  ├─ release-process/
│  │  └─ SKILL.md
│  ├─ skill-creator/
│  │  └─ SKILL.md
│  └─ verification-before-completion/
│     └─ SKILL.md
└─ build/                   # 打包产物/构建相关文件（若存在）
```

运行中还会生成：

- `.makecode/conversations/`：按不可变 `conversation_id` 聚合会话消息、任务计划、Sub-Agent 历史与 trace
- `.makecode/transcripts/`：压缩前会话转录
- `.makecode/memory/`：当前工作区的长期记忆数据库
- `.makecode/skills/`：当前工作区的用户技能（兼容工作区根目录旧 `skills/`）
- `.makecode/disabled_skills.json`：项目级 Skills 禁用名称列表，仅保存禁用项

以及安装目录下的（跨项目共享）：

- `<install_dir>/.makecode/model_config.json`：模型配置
- `<install_dir>/.makecode/mcp_config.json`：MCP 服务配置
- `<install_dir>/.makecode/memory_config.json`：记忆及全局上下文配置（所有工作区共用）
- `<install_dir>/.makecode/layout_config.json`：面板布局比例
- `<install_dir>/.makecode/skills/`：随安装提供的内置技能
- `<install_dir>/.makecode/mcp_stderr.log`、`error.log`：MCP/系统错误日志

> macOS 打包版的共享配置、内置技能和语法校验缓存均位于 `~/Library/Application Support/MakeCode/`，解压目录只保留程序本体。

### 3.2 架构图（Mermaid）

```mermaid
flowchart TD
    U["用户 / CLI Input"] --> O["Orchestrator\nmain.py"]
    O --> AC["llm_client.py\nAdapter"]
    AC --> M["OpenAI Chat / Anthropic Messages\nAsync adapters"]
    O --> I["初始化与环境\ninit.py"]

    O --> C["File / Terminal Tools\nutils/common.py"]
    O --> TS["Tree-sitter Validator\nsystem/ts_validator.py"]
    O --> H["HITL UI Interceptor\nutils/hitl.py"]
    O --> CM["Commands\nsystem/commands.py"]
    O --> TM["TaskManager\nutils/tasks.py"]
    O --> S["Skills\nutils/skills.py"]
    O --> MM["Memory\nutils/memory.py"]
    O --> MCP["MCP Manager\nutils/mcp_manager.py"]
    O --> PM["Plan Mode\nutils/plan_mode.py"]
    O --> FA["File Access Control\nutils/file_access.py"]
    O --> PA["Paths\nutils/paths.py"]
    O --> TUI["Textual TUI\nsystem/tui_app.py"]

    TS --> CV["验证通过后\n执行文件写入"]
    I --> H
    H --> FA
    FA --> C
    C --> W["工作区文件"]
    C --> X["终端命令执行"]

    S --> SK["install/workdir .makecode/skills\nlegacy workdir/skills"]
    MM --> TR[".makecode/transcripts/"]
    MM --> LTM[".makecode/memory/memory.db"]
    TM --> TP[".makecode/conversations/<id>/task_plan.json"]
    T --> TH[".makecode/conversations/<id>/sub_agents/"]
    MCP --> MC["mcp_config.json\nshared config dir"]
    MCP --> MT["MCP Services\nExternal Tools"]
    PA --> ID["shared config\ninstall .makecode / macOS App Support"]
    PA --> WD["workdir/.makecode/"]
    TUI --> R1["Content / Tools / Task\nBackground / Sub-Agent"]

    TM --> RQ["GetTasks(runnable_only=true)\nRunnable Frontier"]
    RQ --> T

    T --> A1["Sub-Agent 1"]
    T --> A2["Sub-Agent 2"]
    T --> AN["Sub-Agent N"]

    A1 --> TD["TodoUpdate\ntools/todo.py"]
    A2 --> TD
    AN --> TD

    A1 --> RP["任务报告"]
    A2 --> RP
    AN --> RP

    RP --> T
    T --> TM
    T --> O
    MCP -.-> AC["工具注册"]
    O --> F["最终响应"]
```

### 3.3 架构说明

- `main.py` 是总编排器，负责与模型对话、处理工具调用、推进主循环。
- `init.py` 提供工作区选择与模型配置初始化。
- `prompts.py` 集中管理所有 LLM Prompt，便于维护和参数化。
- `utils/common.py` 提供文件读写、按行编辑和终端命令执行能力。
- `utils/hitl.py` 负责高风险命令的安全拦截、全局并发锁追踪，以及基于 TUI 阻止破坏性操作。
- `utils/file_access.py` 实现文件访问控制机制：工作区文件级细粒度并发锁。
- `utils/tasks.py` 维护任务 DAG、状态流转与 runnable frontier。
- `utils/teams.py` 负责把最新可执行任务并发委派给子智能体、回收结果，并将 history/trace 限制在当前会话目录内而不注入 provider 请求。
- `utils/skills.py` 从安装目录、工作区 `.makecode/skills/` 和工作区旧 `skills/` 目录按优先级发现并加载技能。
- `utils/llm_client.py` 使用官方异步 SDK 统一提供 OpenAI Chat / Anthropic Messages 流式 adapter，传递 `reasoning_effort`，重建跨协议历史，管理 Anthropic 前缀缓存，并配置 120 秒总超时、10 秒连接超时与最多 5 次重试。
- `utils/memory.py` 负责长会话压缩、长期记忆管理与转录保存；`utils/memory_catalog.py` 提供不加载 TUI/模型客户端的轻量记忆读取与展示排序。
- `utils/mcp_manager.py` 负责 MCP 服务配置加载、客户端生命周期管理、工具提取与注册；`utils/mcp_config.py` 为内部 `/mcp-add` 和外部 `--mcp-add` 共享参数解析与配置写入。
- `utils/paths.py` 集中提供安装目录与工作区目录下的路径派生，所有消费者通过共享 getter 访问；PyInstaller 冻结与源码运行环境自动适配。
- `utils/plan_mode.py` 管理 Plan/Act 模式状态，拦截 Plan Mode 下的受限工具调用。
- `system/ts_validator.py` 提供可选的 Tree-sitter 语法验证，在文件写入前自动检测语法错误。
- `system/commands.py` 负责斜杠命令的定义、补全与交互式面板处理。
- `system/console_render.py` 提供多线程安全的控制台渲染，支持流式输出和智能截断（保留开头 50 行 + 结尾 250 行）。
- `system/stream_render.py` 实现两阶段流式渲染引擎：Reasoning 思考过程采用原生 append 模式配合 dim 样式，Text 正文采用带节流（Throttle）的 Live + Markdown 实时渲染，并支持 Markdown 代码块接力渲染。
- `system/stream_cancel.py` 负责流式输出的取消与状态同步，供中断中的会话结尾清理使用。
- `system/tui_app.py` 是 Textual TUI 主应用，负责面板布局、事件分发、状态栏与快捷键绑定。
- `system/tui_modals.py` 提供统一的 TUI 弹窗/面板（模型、记忆、MCP、布局、信息面板等）。
- `system/tui_types.py` 定义 TUI 区柚枚 `TuiRegion`（Content / Reasoning / Task / Tools / Background / Sub-Agent / Status / RuntimeInfo）与默认布局比例。
- `system/models.py` 提供模型配置管理，支持多模型配置持久化、收藏与 `reasoning_effort` 设置。
- `tools/todo.py` 供子智能体在多步骤任务中维护内部待办。
- `tools/ask_user.py` 允许智能体在不确定时主动向用户提问，支持选项列表与自定义输入，基于 TUI 交互面板实现。
- `tools/view_image.py` 让 `openai_responses` / `anthropic` 主智能体通过原生工具结果读取本地或网络图片；`tools/understand_image.py` 为 `openai_chat` 主智能体对本地路径或网络图片发起一次独立的多模态理解请求。两者由 `/extra-tools` 的「图像输入」开关按协议控制，图像理解的处理模型也在该面板配置。
- `system/updater.py` 实现 Windows/Linux 应用内自动更新逻辑：平台资产选择、版本检查、带进度下载、大小与 SHA256 校验，并启动独立更新器；macOS 仅提示手动下载。
- `updater.py` 是 Windows/Linux 独立事务更新器，在主程序退出后替换完整 onedir 应用，替换失败时回滚，成功后提示用户手动重新启动。
- `version.py` 管理版本号与更新服务器地址配置。

---

## 4. 执行流程

典型流程如下：

1. 用户输入任务。
2. 编排器基于系统策略决定是否先创建或更新 TaskManager 计划。
3. 模型返回工具调用。
4. 编排器执行工具并回填结果。
5. 若存在可并行任务，则先调用 `GetTasks(runnable_only=true)`。
6. 对最新可执行前沿任务使用 `DelegateTasks` 并发委派。
7. 子智能体完成后回传报告。
8. 编排器继续推进后续任务，直到形成最终答案。

---

## 5. 环境要求

- 支持平台：Windows X64、macOS ARM64（macOS 15+）、Linux X64、Linux ARM64（GLIBC 2.31+）
- Android aarch64（Termux）：仅支持源码运行，建议使用 `--simple` 模式，不提供打包版
- 源码运行需要 Python 3.11+
- 可用的 OpenAI Chat 或 Anthropic Messages 接口
- 模型支持对应的异步流式消息接口

当前 `requirements.txt` 中声明的依赖：

- `fastmcp`
- `anthropic`
- `pydantic`
- `python_frontmatter`
- `PyYAML`
- `Requests`
- `rich`
- `textual`
- `tiktoken`
- `aiofiles`

可选的 Tree-sitter 语法校验依赖单独声明在 `requirements-tree-sitter.txt`：

- `tree-sitter`
- `tree-sitter-language-pack`
- `pyzstd`

---

## 6. 安装与运行

### 6.1 安装依赖

```bash
# 基础运行（不含 Tree-sitter 语法校验）
pip install -r requirements.txt

# 可选：启用 Tree-sitter 语法校验
pip install -r requirements-tree-sitter.txt
```

### 6.1.1 Termux / Android（源码运行）

Android 上只支持源码运行，不提供打包版；建议使用 `--simple` 模式，并跳过可选的 Tree-sitter 依赖。以下步骤已在 aarch64 Termux（Python 3.14）验证。

```bash
pkg update
pkg install python rust clang make pkg-config libffi libyaml openssl git
export ANDROID_API_LEVEL=24

git clone <MakeCode 仓库地址> ~/MakeCode
cd ~/MakeCode

python -m pip install --extra-index-url https://termux-user-repository.github.io/pypi/ -r requirements.txt
python main.py --simple
```

也可以直接运行仓库中的安装脚本，再启动：

```bash
bash scripts/termux-setup.sh
python main.py --simple
```

注意事项：

- 必须设置 `ANDROID_API_LEVEL=24`，否则 `jiter` 等 Rust 扩展会在 maturin 阶段报 `Failed to determine Android API level`。
- TUR PyPI 源提供 `pydantic-core`、`watchfiles` 等 Android wheel；没有 wheel 的包会在本机用 Rust/clang 编译。
- 不要执行 `pip install -r requirements-tree-sitter.txt`。未安装时启动会提示“语法校验已禁用”，文件写入仍然正常。
- `tiktoken` 通常可以编译；如果失败，只影响 Token 精确计数，程序会回退到估算模式。`scripts/termux-setup.sh` 会单独安装它并在失败时继续。
- 项目请放在 `$HOME` 下，不要放在 `/sdcard`，避免 Android 存储权限限制。
- 首次启动使用 `/models` 配置模型和 API Key。

### 6.2 准备工作区（重要）

MakeCode 采用严格的工作区（Workspace）隔离机制，因此**不建议**在 MakeCode 源码目录直接运行任务。请在你实际要处理的项目目录（即你希望
Agent 工作的目录）中，准备以下内容：

1. **自定义技能库 `.makecode/skills/`（可选）**：
   如果你的项目需要特定的专家技能，请在目标工作区根目录下创建 `.makecode/skills` 文件夹。
   目录结构如：`.makecode/skills/<skill-name>/SKILL.md`。旧路径 `skills/<skill-name>/SKILL.md` 仍向后兼容；同名技能按安装目录、工作区新路径、工作区旧路径的优先级加载。

### 6.3 启动

源码运行时，在 MakeCode 的源码目录下执行：

```bash
python main.py
```

打包版启动方式：

- **Windows X64**：解压 `MakeCode-Windows-X64.zip` 后运行 `MakeCode.exe`。
- **macOS ARM64**：解压 `MakeCode-macOS-ARM64.zip` 后双击顶层 `MakeCode.command`；脚本会在 Terminal 中启动 `MakeCode/MakeCode`。直接启动无 TTY 的冻结程序时也会自动重新拉起 Terminal。若访达解压把 `_internal/Python` 符号链接变成普通文件，启动器会在启动前自动修复。
- **Linux X64**：解压 `MakeCode-Linux-X64.zip` 后运行 `./MakeCode/MakeCode`。若解压工具未保留执行权限，先运行 `chmod +x MakeCode/MakeCode`。
- **Linux ARM64**：解压 `MakeCode-Linux-ARM64.zip` 后运行 `./MakeCode/MakeCode`。与 X64 使用相同的 GLIBC 2.31+ 基线；若解压工具未保留执行权限，先运行 `chmod +x MakeCode/MakeCode`。

启动后会进入向导流程：

1. **选择模型消息格式**：在 `/models` 中为模型选择 `openai_chat`、`openai_responses` 或 `anthropic`；系统使用对应的官方异步 SDK 和消息适配器。
2. **进入交互式终端**：开始与主代理对话，运行期可随时使用 `/cd <path>` 切换到另一个工作区。
3. **配置模型**：首次启动尚未配置模型时会自动进入添加引导；之后可随时使用 `/models` 命令添加和管理你的模型配置。

### 6.4 外部命令行参数

以下参数会直接执行并退出，不启动工作区向导、模型客户端、MCP 连接或 Textual TUI：

| 参数 | 说明 |
|------|------|
| `-V`, `--version` | 显示当前 MakeCode 版本 |
| `-h`, `--help` | 显示外部命令行帮助 |
| `--commands` | 列出 TUI 中可用的全部斜杠命令 |
| `--models-list` | 列出已配置模型及当前选择，不显示 API Key |
| `--mcp-list` | 列出 MCP 服务的启用状态、传输方式和安全目标摘要，不连接服务 |
| `--mcp-add <name> ...` | 使用与 `/mcp-add` 相同的参数添加 MCP 配置；新服务默认禁用且不会立即连接 |
| `--skills-list` | 按当前工作区的目录优先级列出全部 Skills 及项目级启用状态 |
| `--memory-list` | 按更新时间升序列出当前工作区的 active 长期记忆 |
| `--session-json <CONVERSATION_ID>` | 输出指定会话的完整 `conversation.json`；可配合 `--workdir` 指定工作区 |
| `--check-update` | 联网检查是否有新版本，但不下载或安装 |
| `--update` | 冻结版检查、下载并安装更新；展示更新说明后要求确认 |
| `--load [CONVERSATION_ID]` | 启动时跳过工作目录选择；不指定 ID 时打开会话选择面板，指定 ID 时直接加载对应会话，找不到时回退到选择面板 |
| `-y`, `--yes` | 仅与 `--update` 配合使用，显式跳过安装确认 |

源码版使用 `python main.py <参数>`。打包版可直接使用对应平台入口，例如：

```bash
MakeCode.exe --update                  # Windows，确认后更新
MakeCode.exe --update --yes            # Windows，脚本中显式免确认
MakeCode.exe --mcp-add fs -- npx -y @modelcontextprotocol/server-filesystem .
./MakeCode/MakeCode --memory-list      # Linux
./MakeCode.command --skills-list       # macOS
```

`--models-list`、`--mcp-list`、`--skills-list`、`--memory-list`、`--session-json` 和 `--check-update` 都是只读命令，不创建模型客户端、不连接 MCP，也不启动 TUI。`--session-json` 接受 `conv_...`、32 位十六进制或标准 UUID。`--mcp-add` 只修改配置并将新服务保持为禁用状态，不连接服务。`--update` 复用 TUI `/update` 的 HTTPS 下载、size/SHA256 校验与事务替换流程；默认必须在终端确认，非交互环境需显式传入 `-y`/`--yes`。它支持冻结版 Windows X64、Linux X64、Linux ARM64 和 macOS ARM64；源码运行仍需手动更新。

`--simple` 不会退出，而是以纯终端模式启动交互循环：不启动 Textual TUI，输出按事件顺序直接渲染到 stdout，适合对 TUI 终端控制序列支持不佳的环境。该模式只输出已完成的 Markdown 段落（不逐帧刷新尾部）；运行期间显示当前阶段状态（如生成、推理、工具执行），工具执行期间实时输出增量输出（如终端命令的 stdout/stderr，暗色文本，工具结束时补换行），每轮结束输出耗时、输入/输出 token、缓存命中、上下文占比以及当前模型、协议与端点域名摘要；HITL、AskUser、`/load` 选择等交互会降级为终端菜单或文本输入；`/models`、`/skills-list`、`/memory-panel`、`/memory-config`、`/mcp-switch`、`/extra-tools`、`/copy`、`/layout`、`/title`、`/status`、`/tokens`、`/release-notes` 等管理命令均可在简单模式下直接使用。菜单支持方向键（包括小键盘方向键）选择，输入框支持左右移动光标、上下键跨行移动，并在首/末行继续翻阅历史；主输入是多行编辑框，支持 Ctrl+N 在光标处换行、Backspace/Delete 删除换行、Ctrl+V/Ctrl+O 附加剪贴板图片，也可直接粘贴图片文件路径，多行粘贴会保留换行，图片占位符可按整块删除或用方向键跳过；Tab 可补全斜杠命令、`/cd` 目录和启动工作目录，补全菜单可用上下键选择候选项且不会改动输入框的对话历史；Ctrl+P 切换计划/执行，Ctrl+C 取消当前输入（退出使用 `/quit`），Agent 运行期间按 Ctrl+G 可追加临时指令，临时指令输入框同样支持 Ctrl+V/Ctrl+O 附加剪贴板图片；会话标题加载或生成后会同步更新终端标题，运行期间终端标题带 `⏳` 运行状态前缀并在每个 Agent 循环结束（LLM 请求与工具处理完成后）时更新本轮累计已用时间（不写入对话输出），回合结束时发出终端响铃与 OSC 9/OSC 777 完成提醒。可与 `--load` 组合：

```bash
python main.py --simple
python main.py --simple --load
```

旧终端会自动降级：`TERM=dumb` 使用纯 `input()` 和序号菜单，不发送 prompt_toolkit 的终端控制序列；`vt100` 等基础终端使用 ASCII 提示、16 色和按 Tab 触发的补全。也可用 `MAKECODE_SIMPLE_PROFILE=plain|basic|full` 手动指定。Windows 不按系统版本一刀切，而是识别当前终端：Windows Terminal（`WT_SESSION`）、VS Code 终端、ConEmu、WezTerm、Alacritty、Kitty 等会启用 full 档并保留 Unicode 图标；从资源管理器双击或经默认终端接管启动时，进程环境里可能没有 `WT_SESSION`，此时会检查 stdout 是否为启用 `ENABLE_VIRTUAL_TERMINAL_PROCESSING` 的 ConPTY 控制台（`PseudoConsoleWindow`），命中同样启用 full；传统 conhost 不满足这些条件，才把 emoji/图标转换为 `[tool]`、`[ok]` 等 ASCII 标记。如需强制保留 Unicode 图标，设置 `MAKECODE_SIMPLE_UNICODE=1`。

### 6.4.1 Headless 非交互模式

`-p/--print` 不启动 TUI，执行一轮后退出，适合脚本、IDE 和其他 Agent 调用。

```bash
python3.13 main.py -p "解释这个项目的结构"
echo "解释这段代码" | python3.13 main.py -p
python3.13 main.py -p "只输出 OK" --output-format json
python3.13 main.py -p "只输出 OK" --output-format stream-json --include-partial-messages
```

会话续接：

```bash
python3.13 main.py -p "第一轮" --session-id conv_0123456789abcdef0123456789abcdef
python3.13 main.py -r conv_0123456789abcdef0123456789abcdef -p "第二轮"
python3.13 main.py -c -p "继续当前工作区最近的会话"
python3.13 main.py -r conv_0123456789abcdef0123456789abcdef --fork-session -p "从该会话开一个分支"
```

`--session-id` 接受 `conv_...`、32 位十六进制或标准 UUID；会话不存在时创建，存在时续接。`--no-session-persistence` 只保留进程内历史，不写磁盘。

常驻多轮（stdin 逐行发送 JSON，进程保持运行）：

```bash
printf '%s\n' \
  '{"type":"user","message":{"role":"user","content":"第一轮"}}' \
  '{"type":"user","content":"第二轮"}' \
  | python3.13 main.py --input-format stream-json --output-format stream-json
```

输入格式与输出格式互相独立：

| `--input-format` | 含义 |
|---|---|
| `text` | stdin 每行一条文本消息 |
| `json`（别名 `stream-json`） | stdin 每行一个 JSON 对象 |

`--output-format` 可选 `text`、`json`、`stream-json`，任意输入格式都可以搭配任意输出格式。`--replay-user-messages` 需要 `stream-json` 输出，`--include-partial-messages` 同样需要 `stream-json` 输出。JSON 输入支持 `{"type":"control","action":"interrupt"}` 取消当前轮，`{"type":"control","action":"notification",...}` 在 Turn 内注入通知（见下文“运行期通知注入”），以及 `{"type":"control","action":"status","request_id":"..."}` 查询运行中进程的实时状态（见下文“运行期状态查询”）。

`control/interrupt` 支持可选的 `request_id`（任意字符串，会在 ack 中原样回显）和 `turn_id`（非空字符串，必须匹配当前活跃 Turn；不匹配或非法时返回 skipped 且不取消当前 Turn）。收到 interrupt 后会立即在 stdout 输出 `control_ack`：

```json
{"type":"control_ack","action":"interrupt","status":"accepted","scope":"turn","reason":"active_turn","request_id":"req_1","turn_id":"turn_1","session_id":"conv_..."}
```

- `accepted` + `scope:"turn"` + `reason:"active_turn"`：活跃 Turn 已接受取消，之后保证输出该轮的 `result(subtype:"cancelled")`。
- `accepted` + `scope:"ask_user"` + `reason:"ask_user_pending"`：AskUser 处于 pending 时只取消 AskUser（工具返回 `{"choice":"<cancelled>"}`），当前 Turn 继续；需要取消 Turn 时在 AskUser 结束后再发一次 interrupt。AskUser 已 resolve 后的 interrupt 返回 `scope:"turn"`。
- `idle` + `scope:"none"` + `reason:"no_active_turn"`：当前没有活跃 Turn，未带 `turn_id` 的 interrupt 不取消任何 Turn。
- `skipped` + `scope:"none"` + `reason:"turn_id_mismatch"` 或 `"invalid_turn_id"`：`turn_id` 不匹配或非法，不取消任何 Turn。
- `request_id` 仅在请求提供时回显；`turn_id` 为当前活跃 Turn ID（存在时回显）；`session_id` 始终存在。`system/init.capabilities.interrupt_ack_channel` 为 `stream-json-interrupt-ack-v1`。

user 消息可在顶层或 `message` 内带可选 `turn_id`（非空字符串），会作为该轮 `turn_id` 透传到运行期事件与 `result`；未提供时使用 MakeCode 生成的 `turn_N`，`result` 也会回显 `turn_id`。

结构化 Skill 加载（`load_skill`）：

在 `--input-format json/stream-json` 下，user 消息可以带一个顶层 `load_skill` 字段，显式指定本轮要加载的已启用 Skill，不依赖对用户文本的斜杠解析。推荐写法如下（也兼容放在 `message` 内）：

```bash
printf '%s\n' \
  '{"type":"user","content":"给出实现方案","load_skill":"in-your-own-words"}' \
  | python3.13 main.py --input-format stream-json --output-format stream-json
```

- `load_skill` 应为已启用 Skill 的精确名称；未知或已禁用的 Skill 不再输出 `error` 事件，也不会中止本轮。系统会在用户内容前拼接 `The skill '<name>' was not loaded successfully.` 后继续执行；`load_skill` 不是非空字符串时仍按输入错误处理。
- `disable-model-invocation: true` 的 Skill 可以通过该字段加载，因为这是用户或上游的主动调用；模型仍不能通过 `LoadSkill` 加载它。
- `content` 可以为空；为空时使用 `/{skill_name}` 作为用户请求。
- 该字段优先于 `content` 中的 `/skill-name` 文本；显式字段也不受内置命令名保留限制。
- 纯文本输入模式不支持该字段；`system/init` 的 `capabilities.skill_load_channel` 为 `stream-json-skill-load-v1` 时表示支持。

结构化图片输入（image blocks，仅 `--input-format stream-json`）：

user 消息的 `content` 可以是 block 数组，除文本块外支持本地图片路径块：

```bash
printf '%s\n' \
  '{"type":"user","message":{"role":"user","content":[{"type":"text","text":"对比这两张截图"},{"type":"image","path":"/workspace/.oneteam/attachments/att_xxx/one.png","filename":"one.png","media_type":"image/png"}]}}' \
  | python3.13 main.py --input-format stream-json --output-format stream-json
```

- `type` 与 `path` 必填；`filename` 可选（默认取 `path` 的文件名），`media_type` 可选（按图片魔数识别；若传入必须与实际内容一致）。支持 `gif`/`jpeg`/`png`/`webp`，文件名扩展名必须与实际类型一致。
- `path` 支持绝对路径或相对当前工作目录的路径；必须是存在的普通文件，拒绝符号链接。MakeCode 读取后复制到当前会话的 `attachments/` 目录，对话消息只保存 canonical image block（`attachment_id`、`filename`、`media_type`），外部路径不会写入会话文件；后续轮次及 `--load` 恢复都会继续携带已输入的图片。
- 图片数量、单张大小和单条消息总大小按当前模型协议官方 API 图片限制校验：OpenAI Chat / Responses 最多 1,500 张/请求、请求总大小不超过 512 MB；Anthropic（200k 上下文模型）最多 100 张/请求、单图不超过 10 MB、请求总大小不超过 128 MB。校验失败会输出 `error` 事件并跳过该轮，不会写入附件或启动 Turn。
- 图片会按原生多模态内容传给当前模型（OpenAI Chat 的 `image_url`、OpenAI Responses 的 `input_image`、Anthropic 的 `image`）；MakeCode 不检测模型是否支持 vision，模型不支持时由上游返回错误。Agent 主动读取本地路径或 URL 图片时，`openai_responses` / `anthropic` 使用 `ViewImage` 原生图片工具结果，`openai_chat` 使用 `UnderstandImage`（见 2.19）。
- 与 `load_skill` 同时使用时保留图片块，并在 content 前拼接 Skill 文本块；`system/init` 的 `capabilities.image_input_channel` 为 `stream-json-image-input-v1` 时表示支持该能力；纯文本输入与 `-p` 单轮不支持图片块。

也可以直接使用纯文本逐行输入，每行是一轮：

```bash
printf '第一轮：记住暗号 7391\n第二轮：暗号是什么？\n' \
  | python3.13 main.py --input-format text
```

显式指定 `--input-format text` 且不提供 `-p` 时进入常驻模式；`--output-format` 可选 `text`（每轮输出最终文本）、`json`（每轮一条 result）或 `stream-json`（每轮一组事件）。

同时指定 `-p` 和 `--input-format` 时同样进入常驻模式，由输入格式决定读取方式，按下回车即提交一条消息。只有单独的 `-p`（不带 `--input-format`）才是“读到 stdin EOF 后执行一轮”。

每次 headless 启动成功后（无论 `-p` 单轮还是常驻多轮、无论输出格式），都会在 **stdout 第一行**输出一条高信息密度的 `system/init` JSON，包含 `version`、`session_id`、`mode`（`one-shot`/`persistent`）、输入输出格式、模型信息、`cwd`、平台/Python、工具列表与数量、MCP 服务、Skills、权限模式、会话持久化状态等字段。`config_paths` 和 `capabilities` 字段用于外部客户端探测实际路径与能力，未设置新的路径环境变量时也会输出真实默认路径，且不包含 API key 等敏感信息：

```json
{
  "config_paths": {
    "shared_config_dir": "/actual/shared-config",
    "workspace_config_dir": "/actual/workdir/.makecode",
    "skills_dirs": ["/actual/shared-config/skills", "/actual/workdir/.makecode/skills"],
    "mcp_config": "/actual/shared-config/mcp_config.json"
  },
  "capabilities": {
    "configurable_paths": true,
    "skills_dirs_override": true,
    "notification_channel": "stream-json-notification-v1",
    "injection_channel": "stream-json-injection-v1",
    "status_channel": "stream-json-status-v1",
    "skill_load_channel": "stream-json-skill-load-v1",
    "image_input_channel": "stream-json-image-input-v1",
    "reasoning_channel": "stream-json-reasoning-v1",
    "usage_channel": "stream-json-usage-v1",
    "tool_status_channel": "stream-json-tool-status-v1",
    "tool_progress_channel": "stream-json-tool-progress-v1",
    "task_update_channel": "stream-json-task-update-v1",
    "heartbeat_channel": "stream-json-heartbeat-v1"
  }
}
```

之后的输出随 `--output-format` 决定：

| 输出格式 | stdout 内容 |
|---|---|
| `text` | 第一行 init JSON，随后是最终回答文本 |
| `json` | 第一行 init JSON，之后每轮一条 `result` |
| `stream-json` | 第一行 `system/init` 事件，之后是事件流与每轮 `result` |

权限模式：

| 模式 | 行为 |
|------|------|
| `default` | 需要人工确认的操作一律拒绝，把原因返回给模型 |
| `acceptEdits` | 自动放行 `FileCreate`/`FileEdit`/`FilePatch`，命令仍需确认 |
| `plan` | 只读；写入和命令被拒绝 |
| `bypassPermissions` | 全部放行，仅在可信环境使用 |

headless 默认使用 `bypassPermissions`，即完全关闭 HITL：终端命令和文件修改无需确认即可执行。需要限制时显式传入 `--permission-mode default`、`acceptEdits` 或 `plan`。

`AskUser` 不需要显式开关：headless 会按可用交互通道自动决定是否注入该工具：

- `--input-format stream-json`：始终注入，回答通过 `control_response` 传入。
- 持久文本模式（省略 `-p`）或一次性 `-p "prompt"`：stdin 为 TTY 时注入，问题与选项输出到 stderr，回答从 stdin 读取。
- `-p` 不带值（prompt 由 stdin 读到 EOF）时不注入，因为 prompt 读取后已没有回答通道。
- 管道 stdin 且没有 stream-json 控制协议时视为没有交互通道，不注入。

启用后：

- 文本模式把问题与选项输出到 stderr，从 stdin 读取序号、选项原文或自定义回答；空行等价于 `<empty_input>`，EOF 或取消返回 `<cancelled>`。
- `--output-format stream-json` 时在 stdout 输出 `control_request`（`subtype` 为 `ask_user`，含 `request_id`、`question`、`options`），调用方用相同 `request_id` 的 `control_response` 回复：`{"type":"control_response","request_id":"ask_1","response":{"choice":"..."}}`；也可发送 `{"type":"control","action":"interrupt"}` 取消（AskUser 未回答时 ack 为 `status:"accepted", scope:"ask_user"`）。若 AskUser 的 `control_response` 已处理后再收到 `interrupt`，则按取消当前 Turn 处理（ack 为 `scope:"turn"`）；已结束请求的迟到或重复 `control_response` 会被忽略。
- 文本输入搭配 `--output-format stream-json` 时，同时输出 `control_request` 和 stderr 菜单；回答按输入格式读取，即从 stdin 读取一行文本。
- 自定义回答使用 `{"choice":"...","custom":true}`；`<cancelled>` 与 `<empty_input>` 表示未做出选择。
- init JSON 的 `ask_user` 字段为 `enabled`/`disabled`，`ask_user_channel` 为 `text` 或 `stream-json`。

若 `--input-format stream-json` 搭配 `--output-format text/json`，提问走 stderr 菜单；回答优先解析 `control_response`，也接受直接输入序号或文本。

运行期通知注入（`notification channel`）：

MakeCode 提供通用的“下一次模型请求前注入上下文”能力，交互模式的 `Ctrl+G` 临时指令也使用同一类注入点。headless 下，外部客户端可以在 `--input-format stream-json` 的 stdin 中发送控制消息，把消息作为受控上下文注入当前 Turn：

```json
{
  "type": "control",
  "action": "notification",
  "notification": {
    "id": "ntf_7f3a9c1e",
    "version": 1,
    "count": 2,
    "decisions": 1,
    "items": [
      {
        "delivery_id": "dlv_123",
        "message_id": "msg_456",
        "intent": "decision",
        "from": "user",
        "created_at": "2026-10-27T12:34:56Z",
        "text": "完整的决策答复正文，必须原样展示，不截断。"
      },
      {
        "delivery_id": "dlv_124",
        "message_id": "msg_457",
        "intent": "todo",
        "from": "agent:agt_789",
        "created_at": "2026-10-27T12:35:00Z",
        "preview": "待办消息的短摘要。",
        "text": "待办消息的完整正文。"
      }
    ]
  }
}
```

- 能力探测：`system/init` 的 `capabilities.notification_channel` 为 `stream-json-notification-v1` 时支持该控制消息；客户端可据此决定是否发送。
- 注入时机：`AgentRuntime._agent_loop` 在每次调用 `client.generate_stream` 之前取出队列中的通知。正在执行的工具不会被打断，工具结果回填后的下一次模型请求可以看到通知；不会新开 Turn，也不会产生额外的 `result` 事件。
- 所有 `intent` 都支持完整 `text`：`decision` 的 `text` 必填；`todo`/`fyi` 有 `text` 时优先注入 `text`，没有时回退 `preview`。任何文本都不截断、不摘要替代；`count`/`decisions` 由 MakeCode 按实际注入项重新计算。
- 所有文本按 XML 转义后放入受控的 `<notification>` 上下文，作为一条 `role: "user"` 消息插入，消息带 `notification`、`notification_id`、`delivery_ids` 元数据；不会写入 system prompt，也不会修改工具定义。
- 同一 Turn 内相同 `delivery_id` 只注入一次；多个通知会合并为同一条模型消息。通知仅在入队后的当前 Turn 内有效：若在本轮最终模型响应之后到达，不会进入下一 Turn 的上下文，而是在下一次 `run_turn` 开始时被丢弃，由客户端通过新 Turn 的 prompt 重新投递；通用 `enqueue_injection` 仍保持跨 Turn 语义。
- 队列有上限，满时丢弃最旧的待注入项并记录警告；非法通知记录警告后忽略，不影响当前 Turn。
- 注入回执：每次实际将注入上下文 append 到消息并保存成功后，在模型请求前输出 `injection` 事件，字段 `tokens`（本次实际应用的 opaque dedupe tokens，展平去重保序）与 `count`（本次实际应用的注入记录数；没有 dedupe tokens 的通用注入也会输出，`tokens: []`、`count > 0`）；`system/init.capabilities.injection_channel` 为 `stream-json-injection-v1`。
- 进程内调用可使用通用 API `AgentRuntime.enqueue_injection(content, metadata=..., dedupe_ids=...)` 注入任意受控上下文；`enqueue_notification()` 只是该能力对上述结构化通知的适配层。

最小集成示例（同一 Turn 内收到 decision 通知，下一次模型请求可见完整 `<notification>`，Turn 不中断）：

```bash
printf '%s\n' \
  '{"type":"user","content":"请检查仓库并修复构建"}' \
  '{"type":"control","action":"notification","notification":{"id":"ntf_1","version":1,"count":1,"decisions":1,"items":[{"delivery_id":"dlv_1","message_id":"msg_1","intent":"decision","from":"user","created_at":"2026-10-27T12:34:56Z","text":"采用方案 B，并保留现有测试。"}]}}' \
  | makecode --input-format stream-json --output-format stream-json
```

通知通过事件循环安全入队（`loop.call_soon_threadsafe`），不会与 stdin 读取线程或 `AskUser` 的 `control_response` 处理竞争；`AskUser` 处于 pending 时，通知控制消息也不会被当作回答消费。

运行期状态查询（`status channel`）：

在 `--input-format stream-json --output-format stream-json` 的常驻会话中，外部客户端可以随时发送：

```json
{"type":"control","action":"status","request_id":"status_1"}
```

运行进程会在 stdout 回一行：

```json
{
  "type": "status",
  "request_id": "status_1",
  "session_id": "conv_...",
  "mode": "Act",
  "model": {"model_id":"...","display_name":"api.example.com","reasoning_effort":"medium"},
  "workdir": "/path/to/project",
  "session_turns": 3,
  "message_count": 10,
  "memory_count": 2,
  "skills_count": 12,
  "mcp": {"loaded_servers": 1, "tool_count": 8, "config_servers": ["demo"]},
  "tokens": {"breakdown": {"system": 1000}, "total": 15234, "threshold": 358400, "usage_percent": 4.3},
  "busy": true,
  "title": "..."
}
```

- 由 stdin 读取线程直接处理，不进入 agent event loop；即使当前 Turn 正在生成或执行工具，也会立即返回，不会等 Turn 结束。
- 不会启动新 Turn、追加消息、保存会话或触发 UI 事件；主循环不感知查询。
- 需要 `--input-format stream-json` 与 `--output-format stream-json`；其他输出格式不支持，错误输出到 stderr。
- `busy` 表示当前是否有 Turn 在执行；`tokens` 基于查询时的消息快照和当前工具定义估算，查询时会有一次 token 计算开销。
- `system/init.capabilities.status_channel` 为 `stream-json-status-v1` 时支持该控制消息。

`--allowedTools` / `--disallowedTools` 可进一步限制工具集合，支持具体工具名（如 `FileEdit`）或命名空间名（如 `File`、`Terminal`），`--disallowedTools` 优先。

为兼容 Claude Code 的 `-p` 用法，prompt 也可以写成位置参数：`MakeCode -p --output-format json "问题"`，并允许 `-p` 与 `--input-format stream-json` 同时使用。`--permission-mode` 额外接受 `manual` 和 `dontAsk`（等价于 `default`），工具列表支持逗号分隔。

输出格式：

- `text`：stdout 第一行是 `system/init` JSON，随后输出最终 assistant 文本；诊断信息走 stderr。
- `json`：先输出一条 `system/init`，之后每轮输出一条 `result` 对象，包含 `result`、`session_id`、`usage`、`compactions`、`is_error`、`permission_denials`、`duration_ms`。
- `stream-json`：逐行输出 `system/init`、`assistant_delta`（可选）、`reasoning_delta`（可选）、`assistant`、`usage`（每次模型请求完成后的用量）、`tool_use`、`tool_status`（工具开始/结束状态）、`tool_progress`（工具增量输出，可选）、`tool_result`、`heartbeat`（真实进展心跳）、`task_update`（任务快照）、`injection`（上下文注入回执）、`compact`（压缩事件）、`status`（状态查询响应）、`control_ack`（interrupt 受理回执）、`result`。

新增事件说明（现有事件形状保持不变）：

- `reasoning_delta`：`{"type":"reasoning_delta","text":"...","seq":...,"ts":"...","turn_id":"...","session_id":"..."}`，仅在 `--include-partial-messages` 时输出，与 `assistant_delta` 同级；`system/init.capabilities.reasoning_channel` 为 `stream-json-reasoning-v1`。
- `usage`：每次模型请求完成后输出一条，`usage` 为本次请求的归一化 token（`input_tokens`、`cached_tokens`、`cache_creation_tokens`、`uncached_input_tokens`、`output_tokens`），`cumulative` 为本轮累计，`context` 为上下文估算（`total`、`threshold`、`usage_percent`）；仅在 provider 返回 usage 时输出；`system/init.capabilities.usage_channel` 为 `stream-json-usage-v1`。
- `tool_status`：每次工具执行输出两条，`status` 为 `start`（`tool_use` 之后、参数校验与执行之前，无 `elapsed_ms`）或 `completed`/`error`（`tool_result` 之后，带 `elapsed_ms`），字段 `tool_use_id`、`name`、`status`、`elapsed_ms`；`system/init.capabilities.tool_status_channel` 为 `stream-json-tool-status-v1`。
- `tool_progress`：工具执行期间的增量输出（如 `RunTerminalCommand` 的 stdout/stderr），字段 `tool_use_id`、`name`、`output_delta`；仅在 `--include-partial-messages` 时输出，与 `assistant_delta` 同级；`system/init.capabilities.tool_progress_channel` 为 `stream-json-tool-progress-v1`。
- `heartbeat`：仅在真实进展点输出（模型流式输出、模型请求完成、工具输出、工具完成），15 秒节流，不依赖定时器空转，因此卡住的工具不会持续重置外部空闲超时；字段 `phase`（`model_stream`/`model_request`/`tool_progress`/`tool_completed`）、`tool_name`、`elapsed_ms`（本轮已用时间）、`busy`；`system/init.capabilities.heartbeat_channel` 为 `stream-json-heartbeat-v1`。
- `task_update`：任务管理类工具（`CreateTasks`、`UpdateTasks`、`DeleteTasks`）成功执行后输出完整任务快照，字段 `tasks` 为 `[{task_id, subject, description, status, depend_on, is_runnable}]`；`description` 为空时为空串，`is_runnable` 表示该任务当前是否可执行；`system/init.capabilities.task_update_channel` 为 `stream-json-task-update-v1`。
- `injection`：每次实际注入上下文 append 并保存成功后、下一次模型请求前输出；字段 `tokens`（本次实际应用的 opaque dedupe tokens，展平去重保序）、`count`（本次实际应用的注入记录数，一条 notification 控制消息或一次通用 `enqueue_injection` 均算 1；`tokens` 为空时 `count` 仍大于 0）；不包含 metadata/notification 语义；`system/init.capabilities.injection_channel` 为 `stream-json-injection-v1`。
- `control_ack`：收到 interrupt 后立即输出的受理回执，字段 `action`、`status`（`accepted`/`idle`/`skipped`）、`scope`（`turn`/`ask_user`/`none`）、`reason`、可选 `request_id`、可选 `turn_id`、`session_id`；`system/init.capabilities.interrupt_ack_channel` 为 `stream-json-interrupt-ack-v1`。ack 只表示受理/作用域，最终终态仍是该轮 `result`。
- `result` 在可用时包含 `turn_id`（用户输入透传或 MakeCode 生成的轮次 ID）。
- 新事件带通用字段：`seq`（运行期事件序号）、`ts`（UTC ISO8601）、`turn_id`（当前轮次标识）。`assistant` 事件内容与既有事件字段保持原样。

headless 每轮请求前会执行与 TUI 相同的两层上下文压缩，并通过 `compact` 事件暴露。`json` 格式把这些事件收在 `result.compactions`；`stream-json` 还会实时输出。

- 第一层 `scope=tool_output`：`phase=start` 与 `phase=end`；end 包含 `status`（`success`/`noop`）、`changed`、`tokens_before`、`tokens_after`。
- 第二层 `scope=partial`：`phase=start` → `phase=summary_delta`（摘要流式文本，仅 `stream-json`）→ `phase=summary`（完整生成摘要）→ `phase=memory_start` / `phase=memory_end`（压缩后的长期记忆提取阶段）→ `phase=end`（`status` 为 `success`/`skipped`/`failed`，含 `committed` 与 token 变化）。
- 第二层未命中可压缩区间或失败时，会继续触发第一层，因此一轮可能出现多组压缩事件；失败时 end 事件包含 `error` 且 `committed=false`，已生成的摘要仍通过 `phase=summary` 暴露。
- `summary_delta` 不写入 `result.compactions`，其余 `compact` 事件按发生顺序写入。`summary_delta` 由 `stream-json` 无条件输出，不受 `--include-partial-messages` 限制（该参数只控制 `assistant_delta`）。
- `summary_delta` 是摘要生成过程中的临时流式输出；最终摘要以 `phase=summary` 为准，是否已应用看 `phase=end` 的 `committed`。

退出码：`0` 成功、`1` 运行错误、`2` 参数错误、`3` 配置/模型错误、`130` SIGINT、`143` SIGTERM。

当前限制：

- 不提供 `--max-budget-usd`、`--max-turns`、`--max-tokens`，模型预算默认不设上限。
- headless 不经过 TUI 斜杠命令层，`/skill` 等交互命令不会展开；需要显式加载 Skill 时使用 JSON 输入的 `load_skill` 字段。
- `DelegateTasks`（发起子代理）在 headless 下完全禁止：不注册、不可调用；`AskUser` 在存在交互通道时自动注册，无通道时不注册。需要执行的任务由 Orchestrator 直接完成。
- `--input-format stream-json` 支持文本内容块与本地路径图片块（见“结构化图片输入”）；不支持 base64/远程 URL 图片块。
- `load_skill` 每条消息只能指定一个 Skill；需要依次加载多个 Skill 时请分成多轮发送。
- 运行期通知注入仅支持 `--input-format stream-json`；交互模式继续使用 `Ctrl+G` 临时指令。

### 6.5 内置快捷命令（Slash Commands）

在交互式 CLI 中，支持输入斜杠 `/` 来触发快捷命令（带有输入补全提示）：

| 命令                   | 描述                                                             |
|----------------------|----------------------------------------------------------------|
| `/cmds`              | 列出所有的可用命令和功能描述                                                 |
| `/models`            | 管理模型配置（添加、编辑、删除、切换、收藏；添加时可选服务商预设并测试连接）               |
| `/extra-tools`       | 打开额外工具面板，设置是否开启图像输入（默认开启，按模型协议注入对应图片工具）并指定图像理解处理模型 |
| `/mcp-view`          | 查看 MCP 状态总览，以及当前已加载的 MCP 工具列表                                  |
| `/mcp-restart`       | 重新启动 MCP 后台管理器并重新加载配置                                          |
| `/mcp-switch`        | 管理 MCP 服务启停、配置增删，并按服务启用或禁用工具；配置保存到 `.makecode/mcp_config.json` |
| `/mcp-add`           | 使用 `<name> [options] -- <cmd> [args...]` 语法添加 MCP 服务；远程服务使用 `--url`；默认 disabled |
| `/mcp-delete`        | 删除指定 MCP 服务配置，并安全停用运行中的实例（需二次确认）                  |
| `/mcp-help`          | 显示 MCP 相关命令的使用介绍                                                |
| `/load`              | 列出 6.0 会话，可按 ID/标题/正文搜索；一次选择自动恢复消息、任务计划和 Sub-Agent 历史，可二次确认删除非活动会话 |
| `/skills-switch`     | 切换 skills 目录摘要注入状态 (开启/关闭)                                     |
| `/skills-list`       | 打开项目级 Skills 配置面板，支持搜索、状态过滤和确认后批量应用启用/禁用草稿                 |
| `/compact [prompt]`  | 压缩当前对话上下文，prompt 可选                                            |
| `/tasks`             | 查看完整任务表格（只读）                                                      |
| `/copy`              | 打开只读对话内容面板，支持选择并复制文本                                         |
| `/plan`              | 进入/退出 Plan Mode — 规划阶段只允许只读和任务规划工具                             |
| `/help`              | 显示使用帮助和全部可用命令                                                      |
| `/new`                | 清空当前对话历史                                                       |
| `/pwd`               | 在 Content 区展示当前工作目录                                            |
| `/cd <path>`         | 切换当前工作目录并开启全新会话，支持绝对/相对/带引号路径                       |
| `/layout`            | 打开面板布局面板，调整 Content/Tools/Task/Background/Sub-Agent 面板比例      |
| `/flush`             | 完整刷新 TUI 屏幕，不改变任何面板中已有的内容                                |
| `/memory-list`       | 列出当前 active 长期记忆                                                |
| `/memory-panel`      | 打开长期记忆面板（按 `updated_at` 升序展示）                            |
| `/memory-delete`     | 按 ID 删除一条或多条长期记忆                                            |
| `/memory-config`     | 打开记忆配置面板，修改全局上下文长度、记忆大小、保留工具调用数、召回窗口和记忆管理模型          |
| `/memory-update [prompt]` | 主动新增/修正/清理长期记忆，prompt 可选                              |
| `/hitl`               | 切换 Human-in-the-Loop 拦截状态 (开启/关闭)                               |
| `/sub-agent-console`  | 切换 Sub-Agent 的控制台输出状态，默认开启                                      |
| `/quit` / `/exit`    | 退出程序                                                           |
| `/update`             | 检查并安装最新版本更新                                                  |

> 💡 **提示：MCP 相关命令说明**
> - `/mcp-view`：先展示 MCP 状态总览，包括“配置中的服务 / 配置中已启用 / 配置中已禁用 / 当前已加载服务”，再展示当前已加载工具明细。
> - `/mcp-restart`：强制重启 MCP 后台管理器，重新读取 `.makecode/mcp_config.json` 并初始化服务。
> - `/mcp-switch`：打开交互式管理面板，标题下可点击“查看总览”打开与 `/mcp-view` 相同的状态与工具明细。使用 `↑/↓` 选择服务，`Space` 切换服务草稿状态，按 `t` 或点击“管理工具”可管理已连接服务提供的单个工具。工具开关在工具面板确认时立即保存；服务开关仍在外层面板确认后写回配置文件并尝试增量启停。
---

## 7. 使用约束

项目当前内置的重要规则包括：

- 文件读取、写入与编辑优先使用 File 工具；搜索默认使用终端命令（如 `grep`/`rg`/`find`）。
- 常规文件读写与编辑不应依赖终端命令完成。
- 委派前必须先调用 `GetTasks(runnable_only=true)`。
- `DelegateTasks` 只允许处理最新可执行前沿中的任务。
- 仅适合并行且彼此独立的任务才能并发委派。
- 终端命令必须是非交互式、安全的命令。

---

## 8. 扩展方式

### 8.1 新增技能

1. 新建目录 `.makecode/skills/<name>/`（推荐）；旧路径 `skills/<name>/` 仍兼容
2. 添加 `SKILL.md`
3. 在 frontmatter 中声明以下必填字段：
    - `name`
    - `description`
   还可选填：
    - `tags`
4. 新技能会在后续构建 system prompt 时自动被扫描并汇总到 Skills Catalog 中；可使用 `/skills-list` 做项目级启用/禁用管理，禁用名称保存在 `.makecode/disabled_skills.json`
5. 如需临时关闭整个 Skills Catalog 摘要注入，可使用 `/skills-switch`
6. 当任务确实需要已启用技能的全文时，智能体可直接调用 `LoadSkill`

### 8.2 新增工具

当前工具注册方式统一基于 `openai.pydantic_function_tool(...)`。系统在底层 adapter 中将其转换为当前模型消息格式所需的工具 schema。

新增工具的一般步骤：

1. 定义 Pydantic 模型作为工具入参描述
2. 实现具体的 Python 函数处理逻辑
3. 通过 `pydantic_function_tool` 注册到对应工具集合列表
4. 将该工具的方法名与对应的函数绑定到 `*_HANDLERS` 字典中
5. 在主循环或子智能体循环的工具聚合列表中接入

### 8.3 代码规范与 Emoji 格式

由于在 CLI 输出与 Markdown 文档中频繁使用 Emoji 容易造成样式排版混乱，MakeCode 采取了统一的 **V2 Emoji 格式化策略**：

- **左侧紧贴**：如果 Emoji 左侧紧邻引号（`"`、`'`）、括号/标签（`[`、`]`、`(`、`{`、`<`），或者是行首，则去除 Emoji 前的空格（例如
  `"[bold red]⚠️"`、`"[📦 Releases]"`）。
- **右侧紧贴**：如果 Emoji 右侧紧邻闭合标点（`"`、`'`、`]`、`}`、`>`、`.`、`,`、`。`、`，`、`！` 等），或者是行尾，则去除 Emoji 后的空格（例如
  `"User 🤖"`）。
- **正常间隔**：若不满足上述条件，且左/右侧为普通文本或 Markdown 控制符（`#`、`-`、`*` 等），则 Emoji 的左/右侧严格保留一个空格（例如
  `Hello 🤖 `、`# 🤖 Title`）。

> 所有 `.py` 源码和 `.md` 文档均受此排版策略约束。

---
---

## 9. 常见问题

### 9.1 模型配置问题

如果模型调用失败，请使用 `/models` 命令检查：

- 是否已添加模型配置（API 地址、密钥、模型 ID）
- 模型是否设置为 `selected`（选中状态）
- API 密钥是否有效

### 9.2 路径越界

`FileRead` / `FileCreate` / `FileEdit` / `FilePatch` 默认以工作区为边界；解析后超出工作区的路径需要经过统一批准。

### 9.3 终端命令失败

请确认：

- 本机存在启动时检测到的终端环境
- 命令不需要交互输入
- 命令未超过 120 秒超时限制

### 9.4 为什么委派任务失败

常见原因：

- 任务不在最新 `GetTasks(runnable_only=true)` 返回结果中
- 任务存在依赖未完成
- 传入了重复或不存在的任务 ID
