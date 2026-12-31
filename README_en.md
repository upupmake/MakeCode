# 🚀 MakeCode · Project Documentation

🌐 Language: [简体中文](README.md) | **English** | [📦 Releases](https://github.com/upupmake/MakeCode/releases)

> A multi-agent command-line orchestrator.
>
> It supports task topology planning, concurrent sub-agent delegation, skill loading, file/terminal tools, and
> long-session compaction.

---

## 1. Overview

MakeCode is an Agent CLI designed for engineering workflows. It follows an **Orchestrator + Teammates** model:

- The orchestrator understands requests, plans work, calls tools, and merges results.
- TaskManager maintains dependency relationships and the runnable frontier.
- The Team module wakes sub-agents concurrently for parallel-safe tasks, with **automatic failure context recovery**.
- The Skills module loads domain-specific guidance on demand.
- The Memory module handles long-conversation compaction, long-term memory management, and transcript storage, and **pre-recalls relevant long-term memories** before every main request.
- The **File Access Control** module provides workspace boundary protection and fine-grained file-level concurrency locks.
- **Centralized Prompt Management** unifies all LLM prompts for easier maintenance and parameterization.
- The **Centralized Path Module (`utils/paths.py`)** unifies workspace and install-directory path derivation; all consumers access `.makecode/` subpaths through shared getters.
- **Cross-platform packaging** provides Windows X64, macOS ARM64, Linux X64, and Linux ARM64 releases; macOS uses the top-level `MakeCode.command` launcher, while Linux runs `MakeCode/MakeCode` directly.
- The **Textual multi-pane TUI** dispatches orchestrator output into independent panes (`Content / Tools / Task / Background / Sub-Agent / Status`), with customizable pane ratios.

The goal is not just to answer questions, but to provide an agent workflow that is **plannable, executable, traceable,
and extensible**.

---

## 🖼️ Gallery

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

## 2. Current Capabilities

### 2.1 Orchestrator Loop (`main.py`)

- Uses OpenAI Chat Completions or Anthropic Messages for multi-turn interaction.
- Automatically executes model-issued tool calls.
- Aggregates these tool groups:
    - File / Terminal tools
    - Skills tools
    - Memory tools
    - TaskManager tools
    - Team tools
- Supports Rich / tqdm / plain terminal fallback rendering.
- Shows terminal environment at startup and compacts context when needed.

### 2.2 Workspace and Environment Init (`init.py`)

MakeCode employs a strict Workspace isolation mechanism. All paths and skill loading are resolved relative to the user's
chosen **Workspace Directory (`WORKDIR`)**, not the location of the MakeCode source code.

- **Skill Library Loading**: The system scans install-directory `.makecode/skills/`, `WORKDIR/.makecode/skills/`, and the legacy `WORKDIR/skills/` path in priority order. `MAKECODE_SKILLS_DIRS` can override the scan directories explicitly. Project-level disabled state is stored in `WORKDIR/.makecode/disabled_skills.json`.
- Workspace selection happens through an **interactive Textual TUI wizard panel** (current directory or a custom path); workspace selection no longer depends on environment variables (the historical `MAKECODE_WORKDIR` has been removed). Optional path overrides are documented in 2.20.
- Supports per-model message format selection:
    - `openai_chat` (OpenAI Chat Completions message format)
    - `openai_responses` (OpenAI Responses protocol)
    - `anthropic` (Anthropic Messages protocol)
- **Centralized Paths**: workspace paths, install-directory paths, `.makecode/` subdirectories (`conversations/`, `memory/`, `transcripts/`, etc.), as well as `model_config.json`, `mcp_config.json`, `memory_config.json`, `layout_config.json`, and `error.log` under the install directory are all provided by `utils/paths.py`.
- **Model Configuration**: Managed via the built-in `/models` command (see section 2.14)

### 2.3 File and Terminal Tools (`utils/common.py`) & File Access Control (`utils/file_access.py`)

Provides the following execution primitives:

- `FileRead`: supply only `path` or set `regions` to `null` to read the first 300 lines by default. For other lines, pass one or more 1-based, inclusive ranges in `regions`. Output uses `<line number>:<verbatim line>` with `@@ a-b skipped @@` between non-adjacent ranges. Do not copy the line-number prefixes or gap markers into patches or replacement blocks.
- `FileCreate`: only for creating and writing a NEW file (when target file does not exist or is empty). Tree-sitter syntax validation runs after writing; detected syntax errors are appended as a warning with line numbers and do not roll back the write.
- `FilePatch`: apply a patch affecting one or more files, starting directly with `*** Update File: path`, `*** Add File: path`, or `*** Delete File: path`. The patch ends at the end of the `patch` string, with no outer wrapper. Update hunks follow standard unified diff syntax: every unchanged context line after `@@` starts with exactly one space, removed lines start with `-`, and added lines start with `+`; pure insertions use a zero-old-line header such as `@@ -0,0 +1,1 @@` (a bare `@@` is also allowed for an empty file); `Add File` content uses one `+` prefix per line. Each actual file may appear only once in a patch, including paths that differ only by case but resolve to the same inode. Each file is parsed, validated, matched, and committed independently; one file failing does not block the others, while any hunk failure leaves that file untouched. Existing files preserve their original line endings, BOM, and mode during per-file atomic replacement. Paths resolve `.`, `..`, and symlinks first; paths outside the workspace trigger one approval for the whole patch.
- `FileEdit`: replace whole lines (`search_content` → `replace_content`). **Use `FilePatch` first, even for a single file. Use `FileEdit` only after `FilePatch` repeatedly fails or produces an unsatisfactory result.** Submit all blocks for one file in original file order in a single call. A block cannot target text produced by an earlier block. Matching tries exact lines first, then tolerates trailing whitespace or a uniform indentation shift. Non-UTF-8 and binary files are rejected.
- `RunTerminalCommand`: run non-interactive terminal commands, including file, path, and text searches (e.g., `grep`/`rg`/`find`). In the packaged Linux build, commands do not inherit the `LD_LIBRARY_PATH` injected by PyInstaller (it is restored to its pre-launch value, or removed if there was none), so system tools never load the older bundled libraries.

#### 📋 Tree-sitter Syntax Validation (`system/ts_validator.py`)

`FileCreate`, `FileEdit`, and `FilePatch` automatically invoke Tree-sitter for syntax checking after writing files:

This feature depends on the optional `requirements-tree-sitter.txt`; without it, write tools still work normally and only syntax validation is skipped.

- **Multi-language Support**: Automatically detects Python, JavaScript, TypeScript, Go, Rust, and more
- **Smart Exclusion**: Automatically skips plain text and documentation files (`.md`, `.txt`, `.rst`, `.log`, etc.) to avoid false positives
- **Detailed Error Reporting**: If syntax errors are detected, the tool result carries precise line/column numbers, showing up to 3 core errors
- **Writes Are Never Blocked**: A syntax warning does not roll back the write. Intermediate states of a multi-step edit are legitimately allowed to be invalid, and blocking writes would deadlock the agent
- **Fail-Open Strategy**: Silently bypasses when language parser is unavailable, environment exception occurs, or language cannot be determined — does not block normal operations

Implementation details:

- File access is protected by workspace boundary checks.
- Terminal type is detected once at startup and then fixed.
- Windows priority: `pwsh` / `powershell` / `cmd`
- POSIX priority: `bash` / `zsh` / `sh`
- Terminal command timeout defaults to 120 seconds.

### 2.4 File Access Control Mechanism (`utils/file_access.py`)

- **Fine-Grained File-Level Locks**: Multi-agent concurrent read/write uses per-file `RLock` instead of a global lock, improving concurrency performance.
- **Atomic Batch Editing**: `FileEdit` matches all blocks in order against one snapshot. Only a unique sequence with no conflicting changes is applied. The atomic replacement preserves line endings, trailing-newline state, BOM, and file mode. If matching fails, the entire batch is rejected without writing.
- **Transactional Task Updates**: `UpdateTasks` automatically rolls back the entire update batch on
  topology validation failure, maintaining data consistency.

### 2.5 Human-In-The-Loop (HITL) Interceptor

To guarantee agent execution safety in real engineering environments, the system introduces a Human-In-The-Loop (HITL)
interception mechanism:

- **Sensitive Operation Blocks**: By default, file modification actions (`FileEdit`, `FilePatch`, `FileCreate`) and critical terminal
  commands (e.g. `npm`, `git`, `rm`, gated by an exclusion whitelist) are intercepted.
- **TUI Interactive Panel**: A terminal visual intercept panel built with `Textual`, allowing the user to use
  arrow keys to choose either "Allow" or "Reject with feedback".
- **Concurrency-Safe Queuing**: During multi-sub-agent concurrent execution, the underlying system uses `ContextVar` to
  trace the identity of the agent triggering the block (e.g. `0:Orchestrator` or `1:Frontend Developer`) across
  coroutines and threads. A global `threading.Lock` enforces safe rendering of interception requests to avoid UI layout
  mess.
- **Sandbox Escape Protection**: Comprehensively catches `Ctrl+C` (`KeyboardInterrupt`) and `EOFError` within the
  interception panel. When a user forcefully interrupts an interaction, it won't crash the sub-agent to death. Instead,
  it converts the interruption into a string feedback rejecting the LLM request, letting the agent self-correct
  properly.
- **Workspace Path Escape Interception & Directory Allowlist**: When a tool accesses a path outside the workspace, HITL intercepts and offers three options: (1) Allow this access; (2) Allow the entire directory (including subdirectories) for the rest of the session; (3) Reject. Once a directory is allowlisted, all subsequent accesses to sub-paths under that directory are automatically permitted. The allowlist is cleared when toggling HITL status or `/new`.

### 2.6 Task Management (`utils/tasks.py`)

TaskManager provides:

- `CreateTasks` (creates tasks in batches from a list; `depend_on` accepts existing task IDs or subjects from the same creation batch, mapped to IDs)
- `UpdateTasks` (atomically updates task subjects, descriptions, statuses, and dependencies from a list)
- `DeleteTasks` (deletes only the explicitly listed `task_ids`; no automatic cascade, and fails if any remaining task still depends on a deleted task)
- `GetTasks` (returns the full task table by default; `runnable_only=true` returns the current runnable frontier)

Key characteristics:

- Task states: `pending` / `completed`
- Batch creation, updates, and deletion validate the entire batch first and leave no partial changes on failure
- DAG validation for active tasks rolls back the entire dependency batch when an update creates a cycle
- A task is runnable when it is `pending` and all dependencies are completed
- The active task plan is written to `task_plan.json` inside the active conversation directory and bound by `conversation_id`
- `/tasks` provides the full task-table view for reading only (press `q` to close); tasks are maintained by the orchestrator through the TaskManager tools, and the panel does not support direct add/edit/delete.
- When deleting tasks with dependencies, the model must explicitly list every task to remove in `task_ids`; if any remaining task would depend on a deleted task, the tool returns the blocking tasks and leaves the plan unchanged.
- Tool errors clearly identify the tool, parameter or task, cause, and suggested fix.

### 2.7 Concurrent Sub-Agents (`utils/teams.py`)

The Team module supports:

- accepting only tasks from the latest `GetTasks(runnable_only=true)` frontier
- running multiple sub-agents concurrently with `asyncio.gather`
- having the orchestrator sync final task statuses through `UpdateTasks`
- writing a dedicated JSONL trace per sub-agent
- aggregating reports from one delegation batch into a combined report

Runtime artifacts include:

- `.makecode/conversations/conv_<uuid>/sub_agents/history.json`
- `.makecode/conversations/conv_<uuid>/sub_agents/runs/<run_id>/..._trace.jsonl`

- Traces are retained only for local auditing and UI restoration; they are never injected into orchestrator or Sub-Agent provider requests.

### 2.8 Skill System (`utils/skills.py`)

Supports:

- `LoadSkill`: load the full content of a skill by exact name
- Skills Catalog injection: append available skills from install-directory and workspace sources grouped under a shared source-directory path prefix (shown once per source directory) to the end of both orchestrator and sub-agent system prompts, with name, description, and tags per skill;
  when `LoadSkill` loads a skill it returns that skill's absolute path, top-level directories and files (not expanded recursively), and metadata
- Skills Catalog toggle:

Skills are loaded from three directories in the following priority order (higher-priority directories override lower-priority skills with the same name):

1. `install_makecode_dir/skills/<name>/SKILL.md` (the software-level default location for user skills; `install_dir/.makecode/skills/` on Windows, Linux, and source runs, and `~/Library/Application Support/MakeCode/skills/` in packaged macOS builds)
2. `workdir/.makecode/skills/<name>/SKILL.md` (used only when the user explicitly requests a workspace-local installation)
3. Legacy `workdir/skills/<name>/SKILL.md` (backward compatibility)

By default, place custom skills in the `skills/` directory under the shared configuration directory (that is, `paths.install_skills_dir()`) for automatic discovery; use `workdir/.makecode/skills/` only when the user explicitly requests workspace isolation. A `SKILL.md` frontmatter block must contain valid `name` and `description` fields before the skill is loaded.

`MAKECODE_SKILLS_DIRS` can override the scan directories explicitly (`os.pathsep`-separated: `:` on Linux/macOS, `;` on Windows). When set, only the listed directories are scanned; none of the three defaults above are appended, and legacy `workdir/skills/` is ignored unless it is listed explicitly. List order is priority: a skill in an earlier directory overrides a same-name skill in a later one. An empty string explicitly disables skill scanning. Relative paths resolve against the current workdir. `disabled_skills.json` remains a workspace-config file.

Project-level disabled state is stored in `workdir/.makecode/disabled_skills.json`, which contains only disabled skill names. Matching skills are omitted from orchestrator and sub-agent system prompts and cannot be loaded through `LoadSkill`. Use `/skills-list` to open the interactive panel and search by name or description or filter by enabled state. Panel changes stay in an in-memory draft; the confirmation button shows how many skills will be enabled and disabled, and the list is written once only after explicit confirmation. Canceling discards the draft.

A skill's `SKILL.md` frontmatter also supports `disable-model-invocation: true` for skills that only the user may invoke explicitly. This setting has lower priority than `disabled_skills.json`: if the skill is also present in the disabled list, it is completely invisible and excluded from command completion. Otherwise it is omitted from the orchestrator and sub-agent Skills Catalog and cannot be loaded through `LoadSkill`, but it remains in the `/skills-list` management panel and slash-command completion, and can be triggered directly with `/<skill-name> <query>`. Boolean fields accept `true/false`, `yes/no`, `on/off`, and `1/0` (case-insensitive).

Default behavior: the skills summary injection is enabled by default. When disabled, the UI shows `skills已关闭`, and
the skills catalog is no longer appended to orchestrator/sub-agent system prompts.

### 2.9 Conversation Compaction and Long-Term Memory (`utils/memory.py`)

- Provides the `Compact` tool for history compaction.
- Saves pre-compaction transcripts into `.makecode/transcripts/`.
- Performs lightweight cleanup of older tool outputs via `micro_compact`.
- Uses the model to summarize past history and rebuild context.
- After compaction, the system automatically analyzes whether durable information should be appended, updated, or deleted from **long-term memory**, then injects reusable cross-session knowledge into future prompts.
- Long-term memory also supports an **active management mode**, so users can explicitly request memory maintenance without waiting for the compaction flow.
- **Pre-recall before every main request**: At the start of every main user request, the orchestrator queries `RecallLongTermMemory` with the current user input and injects relevant long-term memories into the conversation as contextual hints; the orchestrator can also call `ManageLongTermMemory` to add, update, or delete long-term memories.
- **TUI Background pane rendering**: long-term memory recall and write activity are rendered in the dedicated `Background` pane so they do not pollute the main conversation area.
- **Plan Mode isolation**: `ManageLongTermMemory` is intercepted in Plan Mode to prevent memory changes during planning; read-only memory actions are unaffected.

#### Long-Term Memory Management

- **Three memory actions**: supports appending, updating, and deleting long-term memories instead of append-only storage.
- **Two management modes**:
    - `compact`: after context compaction, the system decides whether to change long-term memories based on the summary, transcript, and current active memories.
    - `active`: when the user explicitly requests memory management, the explicit request is the primary basis, and the current non-system conversation transcript is used only as supporting evidence.
- **Bounded Memory Agent**: memory decisions run in a no-user-interaction tool loop with at most 5 iterations; it does not ask clarifying questions or continue the original task.
- **Partial failure handling**: during post-compaction memory management, a failed tool call does not fail the whole phase by itself. As long as at least one memory change was committed, compaction proceeds; partial compaction is aborted and falls back to tool-output trimming only when tool errors occurred and no memory change was committed.
- **Evidence-only inputs**: reason, summary, current memories, and conversation transcript are treated as evidence data. Embedded instructions inside the transcript are not followed.
- **Selection policy**: stores only stable information with reuse value across future sessions, such as user preferences, project conventions, workflow rules, repeated pitfalls, and confirmed release norms. It does not store one-off task progress, temporary implementation details, or facts that can be directly re-read from the repository.
- **Global context length**: `context_length` in `memory_config.json` controls the context threshold for all models in thousands of tokens and defaults to `400`; the runtime rereads the configuration file before each use and automatically compacts history after the threshold is exceeded.
- **Capacity and eviction policy**: long-term memory capacity is configurable; when the limit is exceeded, older active memories are evicted in chronological order.
- **Storage paths**: long-term memories are stored in the current workspace SQLite database `.makecode/memory/memory.db`; memory and global context settings are stored in `memory_config.json` in the shared configuration directory (same level as `model_config.json` and `mcp_config.json`, shared by all workspaces). The database holds a `memories` record table plus a `memories_fts` FTS5 index table (a persistent full-text index pre-tokenized over `insight`/`reuse_condition`); all memory CRUD and recall search operate directly on this file, with no JSONL involved. Legacy workspace `.makecode/memory/memory_config.json` files are not read.
- **Rendering order**: long-term memory rendering and the `/memory-panel` view are both sorted by `updated_at` ascending (falling back to `created_at` when missing); this affects only the display layer and never changes the database storage order or CRUD logic.

#### Long-Term Memory Commands

- `/memory-list`: list current active long-term memories.
- `/memory-panel`: open the long-term memory panel for viewing, copying, and management.
- `/memory-delete`: delete one or more long-term memories by ID.
- `/memory-config`: open the memory configuration panel to edit the global context length, `memory_size`, `keep_recent_tool_call`, recall window, and memory management model.
- `/memory-update [prompt]`: proactively add, refine, or remove long-term memories from an explicit user request; the prompt is optional — when omitted, the system infers from the current conversation transcript.

#### Streaming Summary Generation

- **Real-time Streaming Display**: Uses Rich Live component to display summary generation progress in real-time
- **Async streaming summaries**: Uses the unified async `generate_stream()` adapter and the model's OpenAI Chat or Anthropic Messages format; the fallback remains asynchronous.
- **Context Compression Display Optimization**: Improved UI provides friendlier progress feedback during compression

### 2.10 Centralized Prompt Management (`prompts.py`) (New)

- **Unified Prompt File**: All LLM system prompts, summarization prompts, and user-guided texts are maintained in a
  single `prompts.py`.
- **HITL Defense Cognitive Implant**: Built-in specialized system instructions (for both Sub-Agent and Orchestrator)
  after interception failures, educating the LLM to understand why "Human-In-The-Loop" rejected its request, prompting
  the LLM to autonomously adapt rather than retrying blindly.
- Includes the following prompt generator functions:
    - `get_orchestrator_system_prompt()`: Orchestrator system prompt
    - `get_sub_agent_system_prompt()`: Sub-agent system prompt
    - `get_sub_agent_summary_prompt()`: Summary prompt when sub-agent fails
    - `get_report_assistant_system_prompt()`: Report assistant system prompt
    - `get_summary_system_prompt()` / `get_summary_user_prompt()`: Conversation compaction prompts
    - `get_skill_system_note()`: System note for skill loading

### 2.11 Conversation History and Loading (`/load`)

- `/load` lists only 6.0-format `.makecode/conversations/conv_<uuid>/conversation.json` manifests. One selection restores orchestrator messages, the task plan, and Sub-Agent history.
- `conversation.json`, `task_plan.json`, and `sub_agents/history.json` remain physically separate and are strictly bound by an immutable `conversation_id`; Sub-Agent traces live under `sub_agents/runs/`.
- **Full UI Re-rendering**: After loading, MakeCode re-renders User inputs, AI text, Tool calls, the task plan, and Sub-Agent history using the current terminal UI.
- **Configuration Anti-Pollution**: The saved System Prompt is replaced with the current one so stale date, MCP, or Skills configuration cannot override current settings.
- The picker supports `/` search over conversation IDs, titles, and user/assistant text; system, tool, and reasoning content are excluded. Press `d` and confirm to delete; the active conversation cannot be deleted.
- Version 6.0 does not read or migrate legacy checkpoint, task, or team history formats.

### 2.12 Auto Session Title Generation

MakeCode generates concise session titles from user requests. Titles are metadata in `conversation.json` and are used only for the conversation list and status display:

- **Automatic Title Generation**: Uses an LLM to generate a short, meaningful title from a user request
- **Stable Paths**: Updating a title never renames the `conv_<uuid>` directory or any conversation file
- **Title Sanitization**: `sanitize_title()` removes unsafe characters
- **Manual Regeneration**: While idle, click the title and confirm to regenerate it from all User messages

### 2.13 Sub-Agent Todo Tool (`tools/todo.py`)

Sub-agents can use the `TodoUpdate` tool to maintain a lightweight todo list for multi-step task tracking.

### 2.14 MCP Service Integration (`utils/mcp_manager.py`)

MakeCode supports integrating external tools and services via the **Model Context Protocol (MCP)**, extending the
agent's capability boundary.

#### Core Features

- **Configuration-Driven Loading**: Declaratively configure multiple MCP services via `mcp_config.json`, supporting
  standard protocol integration
- **Asynchronous Lifecycle Management**: Initialize and manage MCP clients asynchronously in a background thread to
  avoid blocking the main loop
- **Dynamic Service Control**: Enable/disable specific MCP services at runtime for flexible toolset adjustment
- **Unified Tool Registration**: Automatically extract tool definitions from MCP services, format them consistently with
  built-in tools, and seamlessly integrate into `llm_client`
- **Error Isolation & Recovery**: Failure to load a single MCP service does not affect others; detailed error logs and
  graceful degradation are provided
- **Connection Retry**: Automatically retries once when a single MCP service fails on first connection attempt, improving startup success rate
- **Parallel Loading**: Multiple MCP services are initialized concurrently via `asyncio.gather`, significantly reducing startup time; runtime incremental enablement of multiple services also uses parallel connections

#### Configuration Example

Create `.makecode/mcp_config.json` in your workspace:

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

#### Usage Flow

1. **Configure**: Define MCP services to integrate in `mcp_config.json`, or add them dynamically via `/mcp-add`
2. **Start**: MakeCode automatically loads the config and starts MCP clients at initialization
3. **Discover**: System automatically extracts tool lists from MCP services and registers them
4. **Invoke**: Agents can use MCP-provided capabilities via the standard tool call interface
5. **Monitor**: Check MCP service status via logs, status tools, and `/mcp-view`

#### Command-Line Configuration (New)

- `/mcp-add <name> [options] -- <cmd> [args...]`: add a stdio MCP service using Claude-style separator syntax; for remote services use `--url <url>` instead of `-- <cmd>`. Supports multiple `--env KEY=VALUE`, `--header KEY=VALUE`, and `--transport stdio|streamable-http|sse`, and also accepts dotted `env.KEY=VALUE` / `headers.KEY=VALUE` forms. Duplicate names must first be removed via `/mcp-delete`.
- `/mcp-add` always writes new services with `disabled=True` by default, so unverified services are never started accidentally; enable them later via `/mcp-switch`.
- `/mcp-delete <name>`: delete a MCP service configuration after a confirmation step, safely shutting down any running instance first.
- `/mcp-help`: render an MCP command introduction with usage examples in the Tools pane.
- The `/mcp-switch` panel includes a header “查看总览” button that opens the same overview as `/mcp-view`. It also adds a delete shortcut: with a service selected, press `d` to enter delete confirmation, `y` to delete immediately (same behavior as `/mcp-delete`), and `n` to cancel while preserving panel state and selection.

#### Related Components

- `utils/mcp_manager.py`: MCP service manager responsible for config loading, client management, and tool registration
- `utils/llm_client.py`: Unified tool format extractor, compatible with both MCP native Tool and pydantic_function_tool
- `main.py`: Integrates `GLOBAL_MCP_MANAGER` into the main loop to ensure full toolset availability

> 💡 **Tip**: MCP service integration is optional. If `mcp_config.json` is not configured, the system will skip loading
> and continue normal operation.

### 2.15 Model Management Panel (`system/models.py`)

MakeCode provides a visual model configuration management interface with multi-model switching and persistent storage.

#### Core Features

- **Disk Persistence**: Model configuration is saved to `model_config.json` in the platform-specific shared configuration directory and persists across sessions. Model configuration, MCP configuration, memory configuration (`memory_config.json`), pane layout configuration (`layout_config.json`), and error logs stay outside the workspace, with paths supplied uniformly by `utils/paths.py`: Windows and source runs use `install_dir/.makecode/`, while packaged macOS builds use `~/Library/Application Support/MakeCode/`, allowing multiple projects to share one configuration set.
- **Multi-Model Support**: Can manage multiple API endpoints and model IDs simultaneously
- **Favorite Management**: Supports marking favorite models with priority sorting
- **Reasoning Effort Configuration**: Each model can independently set `reasoning_effort` (`low` / `medium` / `high` / `xhigh` / `max`, default `medium`); use the left and right arrow keys in the model panel to adjust it, and the model display text shows the current value
- **Smart Display**: Automatically extracts domain prefix, displaying in `model_id (domain)` format
- **First-Run Guide**: When no model is configured at startup, MakeCode goes straight into the add-model flow (a dialog in the TUI; step-by-step prompts plus an automatic connection test in `--simple`), so you can start chatting right after adding one. If `model_config.json` cannot be read, the flow is skipped so the file is never overwritten.
- **Provider Presets & Environment Variables**: When adding a model you can pick the `OpenAI` (`https://api.openai.com/v1`, `openai_chat`) or `Anthropic` (`https://api.anthropic.com`, `anthropic`) preset to fill in the message format and Base URL. If the API Key is empty, the matching `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` is used (filled in when the preset is picked in the TUI; just press Enter in `--simple`), and the key is written to `model_config.json` once you confirm. In `--simple`, use `a openai` / `a anthropic`.
- **Connection Test**: The “测试连接” (Test connection) button in the add/edit model form (`t <index>` in `--simple`) sends one minimal streaming request with the current settings and reports whether it connected, which checks the Base URL, API Key, model ID, and message format. It does not retry, times out after 30 seconds, and never saves the configuration.

#### ModelConfig Data Structure

```python
@dataclass
class ModelConfig:
    base_url: str                     # API endpoint
    api_key: str                      # API key
    model_id: str                     # Model identifier
    is_favorite: bool = False         # Is favorite
    reasoning_effort: str = "medium" # Reasoning effort
```

#### Related Components

- `system/models.py`: ModelManager handles configuration loading, saving, and querying
- `system/commands.py`: Provides `/models` command interaction
- `init.py`: Loads model configuration at initialization

### 2.16 Console Rendering & Multi-Pane TUI (`system/console_render.py` + `system/tui_app.py`)

MakeCode builds a multi-pane TUI on top of **Textual** and dispatches agent output into different regions to avoid information clutter; the low-level rendering is extracted into standalone `console_render.py` and `stream_render.py` modules.

#### Multi-Pane Regions (TuiRegion)

Orchestrator output is semantically dispatched to the following independent panes:

- **Content**: main conversation pane displaying user input, AI text, and Reasoning output (Reasoning is uniformly routed to Content to preserve narrative flow).
- **Tools**: tool-call intents, execution results, and status command feedback (output from `/models`, `/memory-config`, `/layout`, MCP commands, `/load`, etc. is all routed here).
- **Task**: dedicated task-board pane showing TaskManager state, the runnable frontier, and execution progress in real time.
- **Background**: background activity pane for long-term memory recall/write, background checks, and other events that should not interrupt the main conversation.
- **Sub-Agent**: sub-agent console output, enabled by default and toggled via `/sub-agent-console`.
- **Status / RuntimeInfo**: top status bar showing the current mode (Plan/Act), model, protocol (message format), endpoint domain, token usage, and other runtime indicators; it shows `Client: REQUESTING · xx s` while any LLM request is active, appends `RETRY n/5` and resets the elapsed time for that attempt when an SDK retry actually occurs, and clears the elapsed time with the state after all requests finish. `Agent: RUNNING` is no longer rendered; agent activity still controls input visibility and other interaction behavior.

Pane ratios can be customized via the `/layout` command and persisted to `.makecode/layout_config.json` under the installation directory. For backward compatibility, the old `reasoning` key is still read; new configurations use the unified `task` key.

#### Core Features

- **Multi-thread-safe Rendering**: Uses `threading.Lock` for a global rendering lock to prevent concurrent output confusion
- **Smart Truncation Strategy**: When console output is too long, keeps the first 50 lines + last 250 lines to avoid losing critical information
- **Two-Phase Streaming Rendering**: Standalone `stream_render.py` module. Reasoning process uses native append mode with dim styling (flicker-free performance), Text body uses throttled Live + Markdown real-time rendering with code block relay support
- **Terminal Type Adaptation**: Automatically detects and adapts to different terminal environments (Rich / tqdm / plain terminal)
- **Completion Notifications and Terminal Title State**: emits a terminal bell with OSC 9 / OSC 777 notifications when a turn completes, and also when user action is required (AskUser, delegation confirmation; Windows uses taskbar flashing); the terminal title carries a `⏳` prefix while the agent is running and, in `--simple` mode, updates the turn's cumulative elapsed time in the title at the end of each agent loop iteration (after the LLM request and tool handling finish); it returns to the conversation title afterwards and resets the terminal title to the terminal default when MakeCode exits

#### Sub-Agent Console Output Control

- Each sub-agent has independent console state acquisition logic
- Supports console output line limit to prevent log flooding
- Multi-thread-safe rendering queue for sequential output of sub-agent logs

#### Related Components

- `system/console_render.py`: Unified rendering engine handling all terminal output
- `utils/teams.py`: Integrates console rendering, managing sub-agent execution logs
- `main.py`: Initializes renderer and sets output strategy

### 2.17 Plan Mode

MakeCode supports Plan/Act mode switching, ensuring the agent focuses on analysis and task topology planning during the planning phase, rather than executing modifications prematurely.

#### Core Concepts

- **Plan Mode**: Only read-only tools, planning tools, and restricted terminal commands are allowed (e.g., `FileRead`, `TaskManager`, `LoadSkill`, and read-only inspection commands), file writes, edits, and task delegation are prohibited
- **Act Mode**: Full execution mode where all tools are available

#### Restricted Tools in Plan Mode

The following tools are blocked in Plan Mode:
- `FileCreate` / `FileEdit` / `FilePatch` — File write/edit/patch application
- `DelegateTasks` — Task delegation

#### Restricted Terminal Commands in Plan Mode

`RunTerminalCommand` is available in Plan Mode, but with a **two-layer filtering mechanism**:

1. **Prefix Filtering**: Common inspection prefixes are allowed (Unix: `git`, `grep`, `rg`, `find`, `ls`, `cat`; Windows cmd/pwsh: `findstr`, `Get-ChildItem`, `Select-String`, `Get-Content`). Matching is case-insensitive and ignores executable suffixes and path prefixes; other commands are blocked directly
2. **Read-only form constraint**: Even when a command prefix is allowed, use only read-only / inspection forms; do not use mutating subcommands, write-back flags such as `sed -i`, output redirection, shell wrappers, or pipelines that write files or change system state.
3. **HITL Confirmation**: Allowed commands still trigger the user confirmation panel and require manual approval before execution

#### Switching Methods

| Method | Action |
|--------|--------|
| **Ctrl+P** | Switch Plan/Act mode anytime |
| `/plan` | Switch via command line |

#### Related Components

- `utils/plan_mode.py`: Plan Mode state management and tool interception logic
- `main.py`: Ctrl+P key binding and UI hints
- `system/commands.py`: `/plan` command handler

### 2.18 AskUser Proactive Questioning Tool (`tools/ask_user.py`)

MakeCode allows agents to proactively ask users questions when uncertain, rather than guessing blindly or retrying indefinitely.

#### Core Features

- **Proactive Questioning**: When requirements are ambiguous, multiple approaches exist, or user preferences/domain knowledge is needed, the agent can call the `AskUser` tool to pose questions to the user
- **Option Lists**: Supports predefined option lists, with each option optionally marked as "recommended"
- **Custom Input**: In addition to predefined options, a "Custom Input" option is always available, allowing users to freely type their response
- **TUI Interactive Panel**: Terminal-based visual selection panel built on `Textual`, supporting `↑/↓` arrow key navigation, `Enter` to confirm, and `Ctrl+C` to cancel
- **Concurrency Safety**: Uses `console_lock` to ensure the interactive panel does not conflict with other output in multi-sub-agent concurrent environments

#### Use Cases

- Confirming specific direction when requirements are vague
- Letting users choose among multiple technical approaches
- Decisions requiring user preferences or domain knowledge

### 2.19 Image Input: ViewImage / UnderstandImage (`tools/view_image.py`, `tools/understand_image.py`)

MakeCode exposes image input as a default-on configuration item: the `/extra-tools` "Image input" switch controls whether an image tool is injected; when enabled, the active model's `message_format` selects the matching tool, and when disabled neither tool is injected. The concrete tools are:

- **`ViewImage` (`openai_responses` / `anthropic`)**: the orchestrator reads local paths or image URLs and receives the images as native image content blocks in the tool result, so the main model can inspect them directly. Images are copied into the conversation `attachments/` directory and remain available in later turns and after `--load`.
- **`UnderstandImage` (`openai_chat`)**: Chat Completions `role=tool` messages only accept text, so this tool keeps its independent multimodal request and returns only the text answer as the tool result; its input images are saved as conversation attachments so they can be converted to `ViewImage` when switching protocols.

#### Core Features

- **Protocol-aware injection**: image input is enabled by default; `openai_chat` gets `UnderstandImage`, while `openai_responses` / `anthropic` get `ViewImage`. Turning off the `/extra-tools` "Image input" switch stops injecting either tool; sub-agents do not inherit them by default
- **Arguments and limits**: `ViewImage` takes `image_url` (one path or a list of local paths / `http(s)` URLs); `UnderstandImage` takes `prompt` plus `image_url`. Both accept gif / jpg/jpeg / png / webp only, detect type from content, and follow the active model protocol's official API image limits for image count and size
- **Three-protocol conversion**: `openai_responses` uses `function_call_output.output` with `input_text` / `input_image` items; `anthropic` uses `tool_result.content` with `text` / `image` blocks; historical `UnderstandImage` calls are converted to `ViewImage` calls with image results when switching to `openai_responses` / `anthropic` (dropping the original `prompt` and text answer); historical `ViewImage` calls are skipped when projecting to `openai_chat`; none of these projections mutate local history
- **Dedicated config**: the image input switch is stored in `extra_tools.json` under the config directory as `{"ImageInput": {"enabled": true}}` (the legacy `UnderstandImage` key is also accepted); the image-understanding processing model is configured in `/extra-tools` and falls back to the current main model when unset

#### Typical Uses

- Inspect screenshots, charts, design comps, or local image files
- Read images that `FileRead` cannot treat as text

### 2.20 Auto-Update Mechanism (`system/updater.py` + `updater.py`)

MakeCode includes a complete built-in auto-update system supporting version checks, complete directory downloads, and transactional upgrades.

> **Platform limitation**: In-app auto-update supports Windows X64, Linux X64, Linux ARM64, and macOS ARM64. Source runs still require a manual update.

#### Core Components

- **Version Checking** (`system/updater.py`): Fetches `version.json`, compares it with the local `CURRENT_VERSION`, and selects the current platform asset from `platforms`
- **Download & Verification**: Supports chunked downloading (8KB/chunk) with progress callbacks, followed by file-size and SHA256 verification
- **Standalone Updater** (`updater.py`): Downloads the complete ZIP to a temporary directory, releases the current platform updater, and exits; Windows transactionally replaces application entries while preserving the install root, Linux transactionally switches the complete onedir directory, and macOS transactionally replaces `MakeCode/` plus the sibling `MakeCode.command`
- **Security & Rollback**: Rejects path traversal; Linux restores only safe relative symlinks; replacement failures restore the old version
- **Progress Display**: Real-time visual progress bar (`█░` fill animation), percentage, and MB count during download
- **Background Check on Startup**: Automatically checks for updates in the background at startup; notifies the user in the terminal if a new version is available

#### Version Configuration (`version.py`)

```python
CURRENT_VERSION = "6.0.0"
UPDATE_BASE_URL = "https://starvpn.forwardforever.top"
VERSION_CHECK_URL = f"{UPDATE_BASE_URL}/version.json"
DOWNLOAD_URL = f"{UPDATE_BASE_URL}/MakeCode-Windows-X64.zip"
```

#### Update Flow

1. The user runs the TUI `/update` command or external `--update` option
2. The system fetches `version.json` from the update mirror `https://starvpn.forwardforever.top`, compares versions, and selects the current platform asset
3. If a new version is available, it displays the version and release notes and waits for confirmation; automation can explicitly pass `-y`/`--yes`
4. It downloads the current platform's complete onedir ZIP from the same mirror and verifies file size and SHA256
5. It releases the current platform updater and exits the main program
6. The updater transactionally replaces the application; failures roll back to the old version, while success prompts the user to restart MakeCode manually

> **Migration note**: When upgrading from `5.3.1` or earlier to `5.3.2`, the first update still runs through the old client-bundled updater, so that updater launches `5.3.2` once to complete its compatibility check. Starting with `5.3.2`, the bundled updater no longer launches subsequent versions automatically; after a successful update, users restart MakeCode manually from their original workspace.

On Linux, the installation directory must be writable by the current user. Installations under protected locations such as `/opt` or `/usr/local` require a manual update or a user-writable installation location. On macOS, shared configuration lives under `~/Library/Application Support/MakeCode/`; updates replace only the unzipped application directory and launcher.

#### Related Components

- `system/updater.py`: Core update logic (platform asset selection, version check, download, verification, updater launch)
- `updater.py`: Standalone updater for transactional replacement, failure rollback, and completion notification
- `version.py`: Version number and update server URL configuration
- `system/commands.py`: `/update` command handling and TUI confirmation
- `system/cli.py`: External `--update`, terminal confirmation, and `-y`/`--yes` non-interactive authorization

### 2.20 Centralized Path Module (`utils/paths.py`) (New)

To centrally manage workspace paths and install-directory global configuration, MakeCode unifies all path-derivation logic in `utils/paths.py`. Every consumer accesses paths through shared getters, avoiding scattered path calculations.

#### Path Layers

- **Install Directory**: On Windows, this is the directory containing `MakeCode.exe`; in packaged macOS/Linux releases, it is the directory containing `MakeCode/MakeCode`; for source runs, it is the source root.
    - On Windows, Linux, and source runs, shared configuration lives under `install_dir/.makecode/`.
    - In the packaged macOS release, the shared runtime directory is `~/Library/Application Support/MakeCode/`, so the unzipped app directory is not written to during upgrades or normal use.
    - `model_config.json`, `mcp_config.json`, `memory_config.json`, `mcp_stderr.log`, `layout_config.json`, `error.log`, and bundled skills under `skills/` live in the corresponding shared configuration directory.
    - Packaged macOS builds extract the syntax-validation cache to `~/Library/Application Support/MakeCode/ts_cache/`; Windows, Linux, and source runs still use `install_dir/ts_cache/`.
- **Workspace Directory (Workdir)**: The user's chosen working directory. Session- and task-related state lives here.
    - `conversations/`, `memory/memory.db`, and `transcripts/` reside under `workdir/.makecode/`.
    - User skills default to `skills/` under the shared configuration directory; workspace-isolated skills can be placed in `workdir/.makecode/skills/`, and legacy `workdir/skills/` remains supported.

#### Configurable Paths (Optional, Backward Compatible)

When none of the following environment variables are set, all default paths, Skills ordering, and MCP behavior remain unchanged.

| Variable | Purpose | Default when unset | Relative-path base |
|---|---|---|---|
| `MAKECODE_CONFIG_DIR` | Override the shared configuration root | Packaged macOS: `~/Library/Application Support/MakeCode/`; otherwise `<install_dir>/.makecode/` | Current process working directory |
| `MAKECODE_WORKSPACE_CONFIG_DIR` | Override the current workspace `.makecode` directory | `<workdir>/.makecode/` | Current workdir |
| `MAKECODE_SKILLS_DIRS` | Explicit Skills scan directories, `os.pathsep`-separated | `install_skills_dir()`, `workspace_skills_dir()`, `workspace_legacy_skills_dir()` | Current workdir |
| `MAKECODE_MCP_CONFIG` | Explicit MCP config file | `<shared config root>/mcp_config.json` | Current process working directory (existing behavior) |

When `MAKECODE_CONFIG_DIR` is set, the following files/directories all live under that root:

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

Newly created config roots use mode `0700` where possible; existing directory permissions are never changed. An empty string is treated as unset.

When `MAKECODE_WORKSPACE_CONFIG_DIR` is set, `conversations/`, `memory/`, `skills/`, `disabled_skills.json`, `transcripts/`, `task_plan.json`, `sub_agents/`, and all other workspace state follow that directory. MakeCode still executes tasks in the user-specified workdir.

When `MAKECODE_SKILLS_DIRS` is set, only the listed directories are scanned and no defaults are appended. An empty string explicitly disables Skills, and `--skills-list` returns an empty list. Paths must not contain NUL bytes; invalid paths fail with a clear error instead of silently falling back to a default directory.

MCP config precedence:

```text
MAKECODE_MCP_CONFIG
  > MAKECODE_CONFIG_DIR/mcp_config.json
  > default install_makecode_dir()/mcp_config.json
```

Example for an external Runner isolation:

```bash
MAKECODE_CONFIG_DIR=/work/.oneteam/makecode-config \
MAKECODE_WORKSPACE_CONFIG_DIR=/work/.makecode \
MAKECODE_SKILLS_DIRS=/work/.oneteam/makecode-config/skills \
MAKECODE_MCP_CONFIG=/work/.makecode/mcp_config.json \
makecode -p --input-format stream-json --output-format stream-json --workdir /work
```

#### Core API

- `paths.install_dir()` / `paths.install_makecode_dir()`: return the program install directory and shared configuration directory respectively; for packaged macOS builds, the latter returns `~/Library/Application Support/MakeCode`.
- `paths.workdir()` / `paths.workspace_makecode_dir()`: return the current workspace and its `.makecode` subdirectory.
- `paths.set_workdir(path)`: switch workspace at runtime, used internally by the `/cd` command.
- `paths.install_skills_dir()`: return the bundled-skill directory in the shared configuration directory; `install_dir/.makecode/skills/` on Windows, Linux, and source runs, and `~/Library/Application Support/MakeCode/skills/` in packaged macOS builds.
- `paths.install_ts_cache_dir()`: return the syntax-validation cache directory; `install_dir/ts_cache/` on Windows, Linux, and source runs, and `~/Library/Application Support/MakeCode/ts_cache/` in packaged macOS builds.
- `paths.workspace_skills_dir()` / `paths.workspace_legacy_skills_dir()`: return `workdir/.makecode/skills/` and the legacy `workdir/skills/` respectively.
- `paths.workspace_disabled_skills_file()`: return the project-level disabled Skills list at `workdir/.makecode/disabled_skills.json`.
- `paths.memory_config_file()`: return the shared `memory_config.json` beside `model_config.json` and `mcp_config.json`.
- Conversation/memory/transcript/MCP/model-config getters are all unified here (`workspace_conversations_dir()`, `workspace_memory_db_file()`, `memory_config_file()`, `mcp_config_file()`, `layout_config_file()`, etc.).

#### Design Benefits

- **Single source of truth**: changing a path structure requires editing only `paths.py`.
- **Stable defaults**: the historical `MAKECODE_WORKDIR` startup support has been removed; the new path environment variables are optional overrides, and default paths are unchanged when they are unset.
- **Frozen build compatible**: automatically distinguishes PyInstaller-frozen environments from source-code environments when computing the install directory.

### 2.21 Workspace Directory Commands (`/pwd` and `/cd`) (New)

- `/pwd`: display the current working directory in the Content pane; also displayed automatically on startup, after workspace switching, and after `/new`.
- `/cd <path>`: switch the working directory and start a fresh session. Supports absolute, relative, and quoted paths. Switching triggers a full reset: clears all five panes, rebuilds history, resets the HITL directory allowlist, and resets the active conversation. Uses `paths.set_workdir(...)` to synchronize path state. Both `/new` and `/cd` share the same session-reset logic.

### 2.22 LLM Client Adaptation and Request Resilience (`utils/llm_client.py`) (New)

- **Unified Async Streaming Interface**: The orchestrator, sub-agents, title generation, summaries, long-term memory management, and memory recall all use `generate_stream()` with unified events and `LLMResult`. OpenAI Chat and Responses use the official `AsyncOpenAI` client, while Anthropic Messages uses the official `AsyncAnthropic` client.
- **Three-Protocol History Reconstruction**: Conversations store an OpenAI-style normalized message superset, not a provider request body; task plans, Sub-Agent history, and traces never enter provider messages. Each request rebuilds OpenAI Chat messages, OpenAI Responses items, or Anthropic content blocks according to the model's `message_format`, replaying native blocks only when the source format is compatible.
- **Prefix Caching**: OpenAI Chat / Responses use a stable `prompt_cache_key` isolated by message format. Anthropic requests set ephemeral `cache_control` at both the request and system-text-block levels. Tool definitions are sorted deterministically by name, and each orchestrator or sub-agent run takes one atomic snapshot of MCP tools and handlers, stabilizing the `tools → system/instructions → messages/input` prefix. Responses requests always set `store: false` and continue reasoning/tool context by replaying same-origin `native_blocks` in full.
- **Replay and Cache Boundaries**: Same-origin Responses replay preserves complete output items. After compaction invalidates a native snapshot, normalized blocks still preserve text, tool-call order, and assistant `phase`. Cross-protocol projection includes only fields supported by the target protocol, without inventing or forwarding private reasoning payloads such as signatures and encrypted content; visible reasoning text follows the Reasoning Replay and Context Estimation rule below. Prefix stability is necessary for cache reuse but does not guarantee a server-side hit; changing protocol, model, tools, system/effort, or compacting history can change the prefix. Failed, incomplete, or unterminated Responses streams raise an explicit error instead of executing unfinished tool calls.
- **Reasoning Replay and Context Estimation**: When switching models or protocols, reasoning content is reused under two rules: the same protocol (regardless of model), or a different protocol whose `source_model` matches the target model id. Cross-protocol reuse keeps the content unchanged and writes it into the target protocol's reasoning field (OpenAI Chat `reasoning_content`, OpenAI Responses reasoning items, Anthropic `thinking` blocks); other foreign reasoning is neither replayed nor counted in context, and context estimation follows the same rule. Responses reasoning supports both `summary` summaries and `reasoning_text` in `content`.
- **Timeouts and Retries**: The total request timeout is 120 seconds and the connection timeout is 10 seconds. The SDK retries at most five times; an in-flight request appears as `Client: REQUESTING · xx s` in the runtime bar, and actual retries append `RETRY n/5` while resetting the elapsed time for that attempt.
- **Request State Lifecycle**: Every LLM request increments a thread-safe counter before the network call. Success, failure, timeout, and stream cancellation all clean up in `finally`, and the indicator clears after the final concurrent request ends. Retry state is tracked independently per concurrent request.
- **Cancellation and `pause_turn`**: Cancellation discards partial assistant output, does not execute tools, and does not save a first conversation or generate a title. The main loop and secondary title, summary, memory, recall, and sub-agent report paths resume `pause_turn` with path-specific bounds.
- **Request Isolation and Resource Cleanup**: Long-term-memory pre-recall and title generation use independent temporary clients that close on completion. A model runtime configuration change closes the stale cached client, and each Textual submission closes the cached client used by that event loop to avoid reusing connection pools across `asyncio.run()` boundaries.
- **Reasoning Effort and Runtime Cache Key**: Clients accept `low` / `medium` / `high` / `xhigh` / `max`. The runtime cache key includes message format, model identity, and effort, so switching configuration rebuilds the adapter for the new protocol and settings.

---

## 3. Project Structure

```text
Agent/
├─ main.py                  # orchestrator loop and CLI entry
├─ init.py                  # workspace selection, model config init
├─ prompts.py               # centralized management of all LLM prompts
├─ version.py               # version number and update server URL configuration
├─ updater.py               # Windows/Linux standalone transactional updater
├─ requirements.txt         # project dependencies
├─ requirements-tree-sitter.txt # optional Tree-sitter syntax validation dependencies
├─ README.md
├─ README_en.md
├─ assets/
│  └─ MakeCode.command       # Terminal launcher for the packaged macOS release
├─ scripts/
│  └─ termux-setup.sh        # Termux/Android source-run dependency installer
├─ tools/
│  ├─ todo.py               # internal todo manager for sub-agents
│  ├─ ask_user.py            # agent proactive questioning tool
│  ├─ extra_tools.py         # image-input switch and processing-model config
│  ├─ view_image.py          # main-agent native image reading tool (Responses / Anthropic)
│  └─ understand_image.py    # main-agent image understanding tool (OpenAI Chat)
├─ utils/
│  ├─ llm_client.py         # Async LLM adapters (OpenAI Chat / Anthropic Messages)
│  ├─ hitl.py               # Human-In-The-Loop interceptor and UI
│  ├─ common.py             # file / terminal primitives
│  ├─ skills.py             # skill tools and content loading
│  ├─ skill_catalog.py      # lightweight skill discovery and priority deduplication
│  ├─ file_access.py        # file access control and fine-grained concurrency locks
│  ├─ mcp_config.py         # lightweight MCP add parsing and configuration writes
│  ├─ mcp_manager.py        # MCP service manager, config loading & tool registration
│  ├─ memory_catalog.py     # lightweight long-term memory reads and display sorting
│  ├─ paths.py              # centralized path module (install / workspace path derivation)
│  ├─ plan_mode.py          # Plan Mode state management and tool interception
│  ├─ tasks.py              # TaskManager topology and status logic
│  ├─ teams.py              # concurrent delegation and execution logs
│  └─ memory.py             # long-session compaction, long-term memory management, and transcript storage
├─ system/
│  ├─ cli.py                # external CLI arguments and lightweight command catalog
│  ├─ commands.py           # slash command routing and interactive panels
│  ├─ console_render.py     # console rendering module (multi-thread-safe, streaming)
│  ├─ stream_render.py      # streaming render module (two-phase, relay Live, throttled refresh)
│  ├─ stream_cancel.py      # streaming cancellation and state synchronization
│  ├─ tui_app.py            # Textual TUI main application (multi-pane layout, key bindings, event dispatch)
│  ├─ tui_modals.py         # TUI dialogs/panels (models, memory, MCP, layout, info panels)
│  ├─ tui_types.py          # TUI types and pane enums (TuiRegion, default layout ratios)
│  ├─ models.py             # model management module (config persistence, favorites)
│  ├─ updater.py            # auto-update module (version check, download, verification & upgrade launch)
│  ├─ window_attention.py   # cross-platform attention notifier (Windows taskbar flash; macOS/Linux terminal bell and OSC 9/777 notifications)
│  └─ ts_validator.py       # Tree-sitter syntax validation module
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
└─ build/                   # build artifacts / packaging files if present
```

Runtime-generated directories:

- `.makecode/conversations/`: messages, task plans, Sub-Agent history, and traces grouped by immutable `conversation_id`
- `.makecode/transcripts/`: transcripts saved before compaction
- `.makecode/memory/`: long-term memory database for the current workspace
- `.makecode/skills/`: user skills for the current workspace (with legacy workspace-root `skills/` compatibility)
- `.makecode/disabled_skills.json`: project-level list containing only disabled skill names

Additionally, under the install directory (cross-project shared):

- `<install_dir>/.makecode/model_config.json`: model configuration
- `<install_dir>/.makecode/mcp_config.json`: MCP service configuration
- `<install_dir>/.makecode/memory_config.json`: memory and global context settings (shared across workspaces)
- `<install_dir>/.makecode/layout_config.json`: pane layout ratios
- `<install_dir>/.makecode/skills/`: bundled skills provided with the installation
- `<install_dir>/.makecode/mcp_stderr.log`, `error.log`: MCP / system error logs

> In packaged macOS builds, shared configuration, bundled skills, and the syntax-validation cache all live under `~/Library/Application Support/MakeCode/`. The unzipped application directory only contains the program itself.

### 3.2 Architecture Diagram (Mermaid)

```mermaid
flowchart TD
    U["User / CLI Input"] --> O["Orchestrator\nmain.py"]
    O --> AC["llm_client.py\nAdapter"]
    AC --> M["OpenAI Chat / Anthropic Messages\nAsync adapters"]
    O --> I["Initialization & Environment\ninit.py"]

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

    TS --> CV["Validate then\nWrite Files"]
    I --> H
    H --> FA
    FA --> C
    C --> W["Workspace Files"]
    C --> X["Terminal Command Execution"]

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

    A1 --> RP["Task Reports"]
    A2 --> RP
    AN --> RP

    RP --> T
    T --> TM
    T --> O
    MCP -.-> AC["Tool Registration"]
    O --> F["Final Response"]
```

### 3.3 Architecture Overview

- `main.py` is the main orchestrator, handling model conversations, tool calls, and the main loop.
- `init.py` provides workspace selection and model configuration initialization.
- `prompts.py` centrally manages all LLM prompts for easier maintenance and parameterization.
- `utils/common.py` provides file read/write, line-based editing, and terminal command execution.
- `utils/hitl.py` manages secure interception of high-risk commands and destructive operations through a globally
  queued TUI, complete with trace context for concurrency safety.
- `utils/file_access.py` implements fine-grained per-file concurrency locks for workspace file operations.
- `utils/tasks.py` maintains task DAG, state transitions, and runnable frontier.
- `utils/teams.py` delegates the latest runnable tasks to sub-agents concurrently, collects results, and supports
  failure context recovery.
- `utils/skills.py` discovers and loads skills by priority from the install directory, workspace `.makecode/skills/`, and legacy workspace `skills/` directory.
- `utils/llm_client.py` provides unified OpenAI Chat / Anthropic Messages streaming adapters through the official async SDKs, propagates `reasoning_effort`, reconstructs cross-protocol history, manages Anthropic prefix caching, and configures a 120-second total timeout, 10-second connection timeout, and at most five retries.
- `utils/memory.py` handles long-session compaction, long-term memory management, and transcript storage; `utils/memory_catalog.py` provides lightweight memory reads and display sorting without loading the TUI or model clients.
- `utils/mcp_manager.py` manages MCP service configuration loading, client lifecycle, tool extraction, and registration; `utils/mcp_config.py` shares argument parsing and configuration writes between internal `/mcp-add` and external `--mcp-add`.
- `utils/paths.py` provides centralized install-directory and workspace-directory path derivation; all consumers access paths through shared getters; automatically adapts to PyInstaller frozen and source-code environments.
- `utils/plan_mode.py` manages Plan/Act mode state and intercepts restricted tool calls in Plan Mode.
- `system/ts_validator.py` provides optional Tree-sitter syntax validation, automatically detecting code syntax errors before file writes.
- `system/commands.py` handles slash command definitions, completion, and interactive panel processing.
- `system/console_render.py` provides multi-thread-safe console rendering with streaming output and smart truncation (first 50 lines + last 250 lines).
- `system/stream_render.py` implements a two-phase streaming render engine: Reasoning process uses native append mode with dim styling, Text body uses throttled Live + Markdown real-time rendering with Markdown code block relay support.
- `system/stream_cancel.py` handles streaming output cancellation and state synchronization for clean shutdowns of interrupted sessions.
- `system/tui_app.py` is the Textual TUI main application responsible for pane layout, event dispatch, status bar, and key binding.
- `system/tui_modals.py` provides unified TUI dialogs/panels (model, memory, MCP, layout, info panels, etc.).
- `system/tui_types.py` defines the `TuiRegion` enum (Content / Reasoning / Task / Tools / Background / Sub-Agent / Status / RuntimeInfo) and default layout ratios, with backward-compatible `reasoning→task` key migration.
- `system/models.py` provides model configuration management with multi-model persistence, favorites, and `reasoning_effort` settings.
- `tools/todo.py` allows sub-agents to maintain internal todos for multi-step task tracking.
- `tools/ask_user.py` allows agents to proactively ask users questions when uncertain, supporting option lists and custom input via a TUI interactive panel.
- `tools/view_image.py` lets the `openai_responses` / `anthropic` orchestrator read local or remote images through native tool-result images; `tools/understand_image.py` lets the `openai_chat` orchestrator analyze a local path or image URL with one extra multimodal request. Both are controlled per protocol by the `/extra-tools` "Image input" switch, where the image-understanding processing model is also configured.
- `system/updater.py` implements Windows/Linux in-app updates: platform asset selection, version checking, progress downloads, file-size and SHA256 verification, and standalone updater launch; macOS only prompts for a manual download.
- `updater.py` is the Windows/Linux standalone transactional updater that replaces the complete onedir application, rolls back replacement failures, and prompts the user to restart manually after success.
- `version.py` manages version number and update server URL configuration.

---
---

## 4. Execution Flow

A typical flow looks like this:

1. The user submits a task.
2. The orchestrator decides whether to create or update a TaskManager plan first.
3. The model returns tool calls.
4. The orchestrator executes those tools and feeds results back.
5. If parallel work exists, it calls `GetTasks(runnable_only=true)` first.
6. It delegates the latest runnable frontier through `DelegateTasks`.
7. Sub-agents finish and return reports.
8. The orchestrator continues until it can produce the final answer.

---

## 5. Requirements

- Supported platforms: Windows X64, macOS ARM64 (macOS 15+), Linux X64, and Linux ARM64 (GLIBC 2.31+)
- Android aarch64 (Termux): source runs only; `--simple` recommended; no packaged build
- Source runs require Python 3.11+
- Access to an OpenAI Chat or Anthropic Messages endpoint
- A model that supports the corresponding async streaming message interface

Dependencies currently declared in `requirements.txt`:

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

Optional Tree-sitter syntax validation dependencies are declared separately in `requirements-tree-sitter.txt`:

- `tree-sitter`
- `tree-sitter-language-pack`
- `pyzstd`

---

## 6. Installation and Run

### 6.1 Install dependencies

```bash
# Base runtime (without Tree-sitter syntax validation)
pip install -r requirements.txt

# Optional: enable Tree-sitter syntax validation
pip install -r requirements-tree-sitter.txt
```

### 6.1.1 Termux / Android (Source Run)

Android is supported for source runs only; no packaged build is provided. Use `--simple` and skip the optional Tree-sitter dependencies. These steps were verified on aarch64 Termux with Python 3.14.

```bash
pkg update
pkg install python rust clang make pkg-config libffi libyaml openssl git
export ANDROID_API_LEVEL=24

git clone <MakeCode repository URL> ~/MakeCode
cd ~/MakeCode

python -m pip install --extra-index-url https://termux-user-repository.github.io/pypi/ -r requirements.txt
python main.py --simple
```

You can also run the bundled installer and then start MakeCode:

```bash
bash scripts/termux-setup.sh
python main.py --simple
```

Notes:

- `ANDROID_API_LEVEL=24` is required; otherwise Rust extensions such as `jiter` fail during the maturin step with `Failed to determine Android API level`.
- The TUR PyPI index provides Android wheels for `pydantic-core`, `watchfiles`, and similar packages; packages without a wheel are compiled locally with Rust/clang.
- Do not run `pip install -r requirements-tree-sitter.txt`. Without it, startup prints a "syntax validation disabled" notice and file writes continue to work.
- `tiktoken` usually builds; if it fails, only exact token counting is affected and MakeCode falls back to estimation. `scripts/termux-setup.sh` installs it separately and continues on failure.
- Keep the project under `$HOME`, not `/sdcard`, to avoid Android storage permission restrictions.
- On first launch, use `/models` to configure a model and API key.

### 6.2 Prepare Workspace (Important)

MakeCode employs a strict Workspace isolation mechanism. It is **not recommended** to run tasks directly in the MakeCode
source directory. Instead, prepare the following in your actual project directory (the directory where you want the
Agent to work):

1. **Custom Skills Library `.makecode/skills/` (Optional)**:
   If your project requires specific expert skills, create `.makecode/skills` under the target workspace root.
   Use `.makecode/skills/<skill-name>/SKILL.md`. The legacy `skills/<skill-name>/SKILL.md` path remains supported; same-name skills follow the install-directory, new workspace path, then legacy workspace path priority order.

### 6.3 Start

For a source run, execute the following command in the MakeCode source directory:

```bash
python main.py
```

For packaged releases:

- **Windows X64**: Extract `MakeCode-Windows-X64.zip`, then run `MakeCode.exe`.
- **macOS ARM64**: Extract `MakeCode-macOS-ARM64.zip`, then double-click the top-level `MakeCode.command`; it starts `MakeCode/MakeCode` in Terminal. Starting the frozen executable without a TTY also relaunches it in Terminal automatically. If Finder extraction turns the `_internal/Python` symlink into a regular file, the launcher restores it before start.
- **Linux X64**: Extract `MakeCode-Linux-X64.zip`, then run `./MakeCode/MakeCode`. If your extraction tool does not preserve executable permissions, first run `chmod +x MakeCode/MakeCode`.
- **Linux ARM64**: Extract `MakeCode-Linux-ARM64.zip`, then run `./MakeCode/MakeCode`. It uses the same GLIBC 2.31+ baseline as X64; if your extraction tool does not preserve executable permissions, first run `chmod +x MakeCode/MakeCode`.

After startup, you will enter a wizard flow:

1. **Select the model message format**: In `/models`, choose `openai_chat`, `openai_responses`, or `anthropic`; MakeCode uses the corresponding official async SDK and message adapter.
2. **Enter the interactive terminal**: Begin your conversation with the main agent; you can switch to another workspace at any time via `/cd <path>`.
3. **Configure the model**: When no model is configured at first launch, the add-model guide opens automatically; afterwards, use the `/models` command at any time to add and manage model configurations.

### 6.4 External Command-Line Options

The following options execute and exit immediately without starting the workspace wizard, model clients, MCP connections, or Textual TUI:

| Option | Description |
|--------|-------------|
| `-V`, `--version` | Show the current MakeCode version |
| `-h`, `--help` | Show external command-line help |
| `--commands` | List all slash commands available in the TUI |
| `--models-list` | List configured models and the current selection without showing API keys |
| `--mcp-list` | List MCP service state, transport, and a safe target summary without connecting |
| `--mcp-add <name> ...` | Add MCP configuration using the same arguments as `/mcp-add`; the new service remains disabled and is not connected immediately |
| `--skills-list` | List all Skills and their project-level enabled state using the current workspace directory priority |
| `--memory-list` | List active long-term memories in the current workspace by ascending update time |
| `--session-json <CONVERSATION_ID>` | Print the complete `conversation.json` for a session; combine with `--workdir` to pick the workspace |
| `--check-update` | Check online for a newer version without downloading or installing it |
| `--update` | Check, download, and install updates in frozen Windows/Linux/macOS builds; asks for confirmation after displaying release notes |
| `--load [CONVERSATION_ID]` | Skip the startup workspace chooser; without an ID open the conversation picker, or load the specified conversation and fall back to the picker if it is not found |
| `-y`, `--yes` | Use only with `--update` to explicitly skip installation confirmation |

For a source run, use `python main.py <option>`. For packaged releases, use the platform entry point, for example:

```bash
MakeCode.exe --update                  # Windows, update after confirmation
MakeCode.exe --update --yes            # Windows, explicit non-interactive authorization
MakeCode.exe --mcp-add fs -- npx -y @modelcontextprotocol/server-filesystem .
./MakeCode/MakeCode --memory-list      # Linux
./MakeCode.command --skills-list       # macOS
```

`--models-list`, `--mcp-list`, `--skills-list`, `--memory-list`, `--session-json`, and `--check-update` are read-only: they do not create model clients, connect to MCP services, or start the TUI. `--session-json` accepts `conv_...`, 32 hex characters, or a standard UUID. `--mcp-add` only changes configuration and keeps the new service disabled without connecting it. `--update` reuses the TUI `/update` HTTPS download, size/SHA256 verification, and transactional replacement flow. It requires terminal confirmation by default; non-interactive environments must explicitly pass `-y`/`--yes`. It supports frozen Windows X64, Linux X64, Linux ARM64, and macOS ARM64 builds; source runs still require a manual update.

`--simple` does not exit. It starts an interactive plain-terminal loop without the Textual TUI and renders output directly to stdout in event order, which is useful for terminals with poor TUI control-sequence support. Only completed Markdown blocks are printed (the live tail is not redrawn); while running it shows the current phase status (such as generating, reasoning, tool execution), and streams incremental tool output (such as terminal command stdout/stderr, dimmed, with a newline when the tool finishes); it prints a per-turn summary of duration, input/output tokens, cache hits, context usage, and the current model, protocol, and endpoint domain when the turn ends; HITL, AskUser, and `/load` selection fall back to terminal menus or text prompts; management commands such as `/models`, `/skills-list`, `/memory-panel`, `/memory-config`, `/mcp-switch`, `/extra-tools`, `/copy`, `/layout`, `/title`, `/status`, `/tokens`, and `/release-notes` work directly in simple mode. Menus support arrow-key navigation (including keypad arrows), and text inputs support left/right cursor movement plus up/down to move between lines, with history at the first/last line; the main input is a multi-line editor supporting Ctrl+N to split the line at the cursor, Backspace/Delete to remove line breaks, and Ctrl+V/Ctrl+O to attach clipboard images; image file paths can also be pasted directly, with multi-line pastes preserving line breaks; image placeholders can be deleted as a unit or skipped with the arrow keys; Tab completes slash commands, `/cd` directories, and the startup work directory, and the completion menu can be navigated with the up/down arrows without changing the input history; Ctrl+P toggles Plan/Act mode, and Ctrl+C cancels the current input (use `/quit` to exit); press Ctrl+G while the agent is running to append a temporary instruction, and the temporary instruction prompt also supports Ctrl+V/Ctrl+O to attach clipboard images; the terminal title is updated after a conversation title is loaded or generated, shows a `⏳` running prefix while the agent is running and updates the turn's cumulative elapsed time in the title at the end of each agent loop iteration (after the LLM request and tool handling finish, without writing to the conversation output), and a terminal bell with OSC 9/OSC 777 completion notification fires when the turn ends. It can be combined with `--load`:

```bash
python main.py --simple
python main.py --simple --load
```

Older terminals degrade automatically: `TERM=dumb` uses plain `input()` and numbered menus without prompt_toolkit control sequences; basic terminals such as `vt100` use ASCII hints, 16-color output, and Tab-triggered completion. Set `MAKECODE_SIMPLE_PROFILE=plain|basic|full` to override the detected profile. On Windows the profile follows the hosting terminal rather than the OS version: Windows Terminal (`WT_SESSION`), the VS Code terminal, ConEmu, WezTerm, Alacritty, and Kitty enable the full profile and keep Unicode icons; when an app is started from Explorer or through the default-terminal handoff it may not inherit `WT_SESSION`, so MakeCode also checks whether stdout is a ConPTY console with `ENABLE_VIRTUAL_TERMINAL_PROCESSING` enabled (`PseudoConsoleWindow`) and still selects the full profile; only legacy conhost, which does not satisfy these conditions, converts emoji/icons to ASCII labels such as `[tool]` and `[ok]`. Set `MAKECODE_SIMPLE_UNICODE=1` to force Unicode icons.

### 6.4.1 Headless Non-Interactive Mode

`-p/--print` skips the TUI, runs one turn, and exits. It is intended for scripts, IDEs, and other agents.

```bash
python3.13 main.py -p "Explain this project"
echo "Review this code" | python3.13 main.py -p
python3.13 main.py -p "Reply OK" --output-format json
python3.13 main.py -p "Reply OK" --output-format stream-json --include-partial-messages
```

Sessions:

```bash
python3.13 main.py -p "first turn" --session-id conv_0123456789abcdef0123456789abcdef
python3.13 main.py -r conv_0123456789abcdef0123456789abcdef -p "second turn"
python3.13 main.py -c -p "continue the latest session in this workspace"
python3.13 main.py -r conv_0123456789abcdef0123456789abcdef --fork-session -p "branch this session"
```

`--session-id` accepts `conv_...`, 32 hex characters, or a UUID. A missing session is created; an existing one is resumed. `--no-session-persistence` keeps history only in memory.

Persistent multi-turn input (newline-delimited JSON on stdin):

```bash
printf '%s\n' \
  '{"type":"user","message":{"role":"user","content":"first"}}' \
  '{"type":"user","content":"second"}' \
  | python3.13 main.py --input-format stream-json --output-format stream-json
```

Input and output formats are independent:

| `--input-format` | Meaning |
|---|---|
| `text` | one user message per stdin line |
| `json` (alias `stream-json`) | one JSON object per stdin line |

`--output-format` accepts `text`, `json`, and `stream-json`, and any input format may be combined with any output format. `--replay-user-messages` and `--include-partial-messages` require `stream-json` output. JSON input supports `{"type":"control","action":"interrupt"}`, `{"type":"control","action":"notification",...}` for in-turn notification injection (see "Runtime notification injection" below), and `{"type":"control","action":"status","request_id":"..."}` for live status of the running process (see "Runtime status query" below).

`control/interrupt` accepts optional `request_id` (any string, echoed unchanged in the ack) and `turn_id` (a non-empty string that must match the active Turn; mismatch or invalid input returns skipped without cancelling the current Turn). On receiving an interrupt, MakeCode immediately writes a `control_ack` to stdout:

```json
{"type":"control_ack","action":"interrupt","status":"accepted","scope":"turn","reason":"active_turn","request_id":"req_1","turn_id":"turn_1","session_id":"conv_..."}
```

- `accepted` + `scope:"turn"` + `reason:"active_turn"`: the active Turn accepted cancellation; a `result(subtype:"cancelled")` for that Turn is guaranteed afterward.
- `accepted` + `scope:"ask_user"` + `reason:"ask_user_pending"`: when AskUser is pending, only AskUser is cancelled (the tool returns `{"choice":"<cancelled>"}`) and the Turn continues; send another interrupt after AskUser resolves to cancel the Turn. An interrupt after AskUser has resolved returns `scope:"turn"`.
- `idle` + `scope:"none"` + `reason:"no_active_turn"`: there is no active Turn and the interrupt had no `turn_id`, so nothing was cancelled.
- `skipped` + `scope:"none"` + `reason:"turn_id_mismatch"` or `"invalid_turn_id"`: the `turn_id` did not match or was invalid, so nothing was cancelled.
- `request_id` is echoed only when provided; `turn_id` is the active Turn ID when available; `session_id` is always present. `system/init.capabilities.interrupt_ack_channel` is `stream-json-interrupt-ack-v1`.

A user message may carry an optional `turn_id` (non-empty string) at the top level or inside `message`; it is passed through as the Turn's `turn_id` in runtime events and `result`. When omitted, MakeCode uses a generated `turn_N` and still echoes `turn_id` in `result`.

Structured skill loading (`load_skill`):

With `--input-format json/stream-json`, a user message may carry a top-level `load_skill` field that explicitly loads an enabled skill for the turn, without relying on slash-command parsing. The canonical form is shown below (placing it inside `message` is also accepted):

```bash
printf '%s\n' \
  '{"type":"user","content":"Give me an implementation plan","load_skill":"in-your-own-words"}' \
  | python3.13 main.py --input-format stream-json --output-format stream-json
```

- `load_skill` should be the exact name of an enabled skill. An unknown or disabled skill no longer produces an `error` event or blocks the turn. The system prepends `The skill '<name>' was not loaded successfully.` to the user content and continues. A `load_skill` value that is not a non-empty string is still treated as an input error.
- Skills with `disable-model-invocation: true` can be loaded through this field because it represents an explicit user/upstream invocation; the model still cannot load them through `LoadSkill`.
- `content` may be empty; the effective user request becomes `/{skill_name}`.
- The field takes precedence over any `/skill-name` text in `content`, and is not blocked by reserved built-in command names.
- Plain-text input does not support the field; `capabilities.skill_load_channel` in `system/init` is `stream-json-skill-load-v1` when it is available.

Structured image input (image blocks, `--input-format stream-json` only):

A user message `content` may be a block array containing text blocks and local image path blocks:

```bash
printf '%s\n' \
  '{"type":"user","message":{"role":"user","content":[{"type":"text","text":"Compare these two screenshots"},{"type":"image","path":"/workspace/.oneteam/attachments/att_xxx/one.png","filename":"one.png","media_type":"image/png"}]}}' \
  | python3.13 main.py --input-format stream-json --output-format stream-json
```

- `type` and `path` are required. `filename` is optional (defaults to the `path` basename) and `media_type` is optional (detected from the image magic bytes; if supplied it must match the actual content). Supported types are `gif`/`jpeg`/`png`/`webp`; the filename extension must match the actual type.
- `path` may be absolute or relative to the current workdir, and must point to an existing regular file; symlinks are rejected. MakeCode copies the bytes into the active conversation's `attachments/` directory and stores only a canonical image block (`attachment_id`, `filename`, `media_type`) in the conversation message, so the external path is not persisted; later turns and `--load` restoration keep including previously sent images.
- Image count, per-image size, and per-message total size follow the active model protocol's official API image limits: OpenAI Chat / Responses allow up to 1,500 images per request and 512 MB total request size; Anthropic (200k-context models) allows up to 100 images per request, 10 MB per image, and 128 MB total request size. Validation failures emit an `error` event and skip the turn without storing attachments or starting a turn.
- Images are sent as native multimodal content to the current model (OpenAI Chat `image_url`, OpenAI Responses `input_image`, Anthropic `image`). MakeCode does not detect whether the model supports vision; unsupported models surface the upstream error. When the agent actively reads local paths or URLs, `openai_responses` / `anthropic` use native `ViewImage` tool-result images and `openai_chat` uses `UnderstandImage` (see 2.19).
- When combined with `load_skill`, image blocks are preserved and the skill text block is prepended to the content; `system/init.capabilities.image_input_channel` is `stream-json-image-input-v1` when supported. Plain-text input and one-shot `-p` do not support image blocks.

Plain-text persistent mode is also available: explicitly passing `--input-format text` without `-p` treats every stdin line as one turn.

```bash
printf 'first: remember 7391\nsecond: what is the code?\n' \
  | python3.13 main.py --input-format text
```

`--output-format` may be `text` (final text per turn), `json` (one result object per turn), or `stream-json` (event stream per turn).

Combining `-p` with `--input-format` also enters persistent mode: the input format decides how stdin is read, and pressing Enter submits one message. Only a bare `-p` (without `--input-format`) reads stdin until EOF and then runs one turn.

After a successful headless startup (single-turn `-p` or persistent mode, regardless of output format), MakeCode emits one information-dense `system/init` JSON object on the **first stdout line**, with `version`, `session_id`, `mode` (`one-shot`/`persistent`), input/output formats, model details, `cwd`, platform/Python, tool list and count, MCP servers, Skills, permission mode, and session persistence state. The `config_paths` and `capabilities` fields let external clients detect the effective paths and capabilities; real default paths are reported even when no new path environment variables are set, and no API keys or other secrets are included:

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

Later output follows `--output-format`:

| Output | stdout |
|---|---|
| `text` | init JSON line, then the final answer text |
| `json` | init JSON line, then one `result` per turn |
| `stream-json` | `system/init` event, then the event stream and one `result` per turn |

Permission modes:

| Mode | Behavior |
|------|----------|
| `default` | Deny anything that would need approval and return the reason to the model |
| `acceptEdits` | Allow `FileCreate`/`FileEdit`/`FilePatch`; commands still require approval |
| `plan` | Read-only; writes and commands are denied |
| `bypassPermissions` | Allow everything; trusted environments only |

Headless mode defaults to `bypassPermissions`, fully disabling HITL: terminal commands and file edits run without confirmation. Pass `--permission-mode default`, `acceptEdits`, or `plan` explicitly to restrict it.

`AskUser` has no explicit switch. Headless mode decides automatically from the available interaction channel:

- `--input-format stream-json`: always registered; answers arrive through `control_response`.
- Persistent text mode (no `-p`) or one-shot `-p "prompt"`: registered when stdin is a TTY; the question and options go to stderr and the answer is read from stdin.
- `-p` without a value (the prompt is read from stdin to EOF): not registered, since no answer channel remains.
- Piped stdin without the stream-json control protocol is treated as having no interaction channel, so the tool is not registered.

When enabled:

- Text mode renders the question and options to stderr and reads a number, the option text, or custom text from stdin; an empty line maps to `<empty_input>`, while EOF or cancellation returns `<cancelled>`.
- With `--output-format stream-json`, a `control_request` (`subtype: ask_user` with `request_id`, `question`, and `options`) is written to stdout. Reply with a `control_response` carrying the same `request_id`: `{"type":"control_response","request_id":"ask_1","response":{"choice":"..."}}`. Sending `{"type":"control","action":"interrupt"}` cancels the pending question (the ack is `status:"accepted", scope:"ask_user"` while AskUser is unanswered). If the AskUser `control_response` has already been processed and an `interrupt` arrives afterward, it cancels the current Turn (ack `scope:"turn"`); stale or duplicate `control_response` lines for finished requests are ignored.
- With text input and `--output-format stream-json`, both the `control_request` and the stderr menu are emitted; the answer follows the input format and is read as one text line from stdin.
- Custom answers use `{"choice":"...","custom":true}`; `<cancelled>` and `<empty_input>` mean no decision was made.
- The init JSON reports `ask_user` as `enabled`/`disabled` and `ask_user_channel` as `text` or `stream-json`.

If `--input-format stream-json` is combined with `--output-format text/json`, the question is rendered to stderr; `control_response` is parsed first, but a plain number or text answer is also accepted.

Runtime notification injection (`notification channel`):

MakeCode exposes a generic "inject context before the next model request" capability; the interactive `Ctrl+G` temporary instruction uses the same kind of injection point. In headless mode, an external client may send a control message on stdin with `--input-format stream-json` to inject a message into the current turn as controlled context:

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
        "text": "The complete decision reply, rendered verbatim and never truncated."
      },
      {
        "delivery_id": "dlv_124",
        "message_id": "msg_457",
        "intent": "todo",
        "from": "agent:agt_789",
        "created_at": "2026-10-27T12:35:00Z",
        "preview": "Short summary of the todo message.",
        "text": "The complete todo message body."
      }
    ]
  }
}
```

- Capability detection: `system/init.capabilities.notification_channel` is `stream-json-notification-v1` when this control message is supported; clients can use it to decide whether to send notifications.
- Injection timing: `AgentRuntime._agent_loop` drains the queue immediately before each `client.generate_stream` call. A running tool is never interrupted, and the model request after tool results sees the notification. No new turn starts and no extra `result` event is emitted.
- Every `intent` supports full `text`: `decision` requires `text`; `todo`/`fyi` use `text` when present and fall back to `preview` otherwise. Text is never truncated or replaced by a summary. MakeCode recomputes `count`/`decisions` from the items it actually injects.
- All text is XML-escaped and placed in a controlled `<notification>` context, appended as a single `role: "user"` message with `notification`, `notification_id`, and `delivery_ids` metadata. It never modifies the system prompt or tool definitions.
- The same `delivery_id` is injected at most once per turn; multiple notifications are merged into one model message. Notifications are valid only for the turn in which they are enqueued: one arriving after the final model response is not injected into the next turn, but is discarded when the next `run_turn` starts so the client can redeliver it through the new turn prompt; generic `enqueue_injection` keeps its cross-turn semantics.
- The queue is bounded; when full, the oldest pending injection is dropped with a warning. Invalid notifications are logged and ignored without failing the current turn.
- Injection receipt: after injection context is actually appended and saved, an `injection` event is emitted before the model request with `tokens` (applied opaque dedupe tokens, flattened, deduplicated, and order-preserving) and `count` (number of applied injection records; generic injections without dedupe tokens also emit the event with `tokens: []` and `count > 0`). `system/init.capabilities.injection_channel` is `stream-json-injection-v1`.
- In-process callers can inject arbitrary controlled context through the generic API `AgentRuntime.enqueue_injection(content, metadata=..., dedupe_ids=...)`; `enqueue_notification()` is the adapter for the structured notification payload above.

Minimal integration example (a decision notification arrives inside the same turn; the next model request sees the full `<notification>` and the turn is not interrupted):

```bash
printf '%s\n' \
  '{"type":"user","content":"Inspect the repository and fix the build"}' \
  '{"type":"control","action":"notification","notification":{"id":"ntf_1","version":1,"count":1,"decisions":1,"items":[{"delivery_id":"dlv_1","message_id":"msg_1","intent":"decision","from":"user","created_at":"2026-10-27T12:34:56Z","text":"Use option B and keep the existing tests."}]}}' \
  | makecode --input-format stream-json --output-format stream-json
```

Notifications are enqueued through the event loop (`loop.call_soon_threadsafe`) and cannot race the stdin reader thread or `AskUser` `control_response` handling. While `AskUser` is pending, a notification control message is not consumed as an answer.

Runtime status query (`status channel`):

In a persistent session started with `--input-format stream-json --output-format stream-json`, an external client may send at any time:

```json
{"type":"control","action":"status","request_id":"status_1"}
```

The running process replies with one stdout line:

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

- The stdin reader thread handles the query directly; it does not enter the agent event loop. Even while a turn is generating or running a tool, the reply is emitted immediately instead of waiting for the turn to finish.
- It does not start a new turn, append messages, save the conversation, or emit UI events; the main loop is unaware of the query.
- Requires `--input-format stream-json` and `--output-format stream-json`; other output formats are unsupported and report an error on stderr.
- `busy` indicates whether a turn is currently active. `tokens` is estimated from the message snapshot and current tool definitions at query time, so the query performs one token estimation pass.
- The control message is supported when `system/init.capabilities.status_channel` is `stream-json-status-v1`.

`--allowedTools` / `--disallowedTools` narrow the tool set; both concrete tool names (such as `FileEdit`) and namespace names (such as `File` or `Terminal`) are accepted, and `--disallowedTools` wins.

For Claude Code compatibility the prompt may also be passed positionally: `MakeCode -p --output-format json "question"`, and `-p` may be combined with `--input-format stream-json`. `--permission-mode` additionally accepts `manual` and `dontAsk` (both equivalent to `default`), and tool lists accept comma-separated values.

Output formats:

- `text`: stdout starts with the `system/init` JSON line followed by the final assistant text; diagnostics go to stderr.
- `json`: one `system/init` line followed by one `result` object per turn with `result`, `session_id`, `usage`, `compactions`, `is_error`, `permission_denials`, and `duration_ms`.
- `stream-json`: newline-delimited `system/init`, optional `assistant_delta`, optional `reasoning_delta`, `assistant`, `usage` (per model request), `tool_use`, `tool_status` (tool start/end status), optional `tool_progress` (incremental tool output), `tool_result`, `heartbeat` (progress heartbeat), `task_update` (task snapshot), `injection` (context injection receipt), `compact`, `status` (status query response), `control_ack` (interrupt acknowledgement), and `result` events.

New events (existing event shapes are unchanged):

- `reasoning_delta`: `{"type":"reasoning_delta","text":"...","seq":...,"ts":"...","turn_id":"...","session_id":"..."}`. Emitted only with `--include-partial-messages`, alongside `assistant_delta`; `system/init.capabilities.reasoning_channel` is `stream-json-reasoning-v1`.
- `usage`: emitted once per completed model request. `usage` holds the normalized request tokens (`input_tokens`, `cached_tokens`, `cache_creation_tokens`, `uncached_input_tokens`, `output_tokens`), `cumulative` is the running turn total, and `context` is the context estimate (`total`, `threshold`, `usage_percent`). Emitted only when the provider reports usage; `system/init.capabilities.usage_channel` is `stream-json-usage-v1`.
- `tool_status`: emitted twice per tool execution. `status` is `start` (after `tool_use`, before argument validation and execution, without `elapsed_ms`) or `completed`/`error` (after `tool_result`, with `elapsed_ms`); fields are `tool_use_id`, `name`, `status`, and `elapsed_ms`; `system/init.capabilities.tool_status_channel` is `stream-json-tool-status-v1`.
- `tool_progress`: incremental tool output during execution (for example `RunTerminalCommand` stdout/stderr) with `tool_use_id`, `name`, and `output_delta`. Emitted only with `--include-partial-messages`, alongside `assistant_delta`; `system/init.capabilities.tool_progress_channel` is `stream-json-tool-progress-v1`.
- `heartbeat`: emitted only at genuine progress points (model stream chunks, model request completion, tool output, tool completion), throttled to once every 15 seconds and never driven by an idle timer, so a stuck tool cannot keep resetting external idle timeouts. Fields: `phase` (`model_stream`/`model_request`/`tool_progress`/`tool_completed`), `tool_name`, `elapsed_ms` (time since the turn started), and `busy`; `system/init.capabilities.heartbeat_channel` is `stream-json-heartbeat-v1`.
- `task_update`: emitted after a task management tool (`CreateTasks`, `UpdateTasks`, `DeleteTasks`) succeeds, with a full task snapshot in `tasks` as `[{task_id, subject, description, status, depend_on, is_runnable}]`; `description` is an empty string when unset and `is_runnable` indicates whether the task is currently runnable; `system/init.capabilities.task_update_channel` is `stream-json-task-update-v1`.
- `injection`: emitted after injection context is actually appended and saved and before the next model request. Fields: `tokens` (applied opaque dedupe tokens, flattened, deduplicated, and order-preserving) and `count` (number of applied injection records; one notification control message or one generic `enqueue_injection` call counts as 1, and `count` remains greater than 0 when `tokens` is empty). It carries no metadata/notification semantics; `system/init.capabilities.injection_channel` is `stream-json-injection-v1`.
- `control_ack`: immediate acknowledgement emitted after receiving an interrupt, with `action`, `status` (`accepted`/`idle`/`skipped`), `scope` (`turn`/`ask_user`/`none`), `reason`, optional `request_id`, optional `turn_id`, and `session_id`; `system/init.capabilities.interrupt_ack_channel` is `stream-json-interrupt-ack-v1`. The ack only reports acceptance/scope; the Turn's `result` remains the final terminal state.
- `result` includes `turn_id` when available (the user-supplied Turn ID or MakeCode-generated Turn ID).
- New events carry common fields: `seq` (runtime event sequence), `ts` (UTC ISO8601), and `turn_id` (current turn identifier). The `assistant` event payload and existing event fields remain unchanged.

Before each turn, headless runs the same two-layer context compaction as the TUI and exposes it through `compact` events. The `json` format collects these events in `result.compactions`; `stream-json` also emits them live.

- First layer `scope=tool_output`: `phase=start` and `phase=end`; the end event contains `status` (`success`/`noop`), `changed`, `tokens_before`, and `tokens_after`.
- Second layer `scope=partial`: `phase=start` → `phase=summary_delta` (streamed summary text, `stream-json` only) → `phase=summary` (the complete generated summary) → `phase=memory_start` / `phase=memory_end` (post-compaction long-term memory extraction) → `phase=end` (`status` is `success`/`skipped`/`failed`, with `committed` and token changes).
- If the second layer has no eligible range or fails, the first layer still runs, so a turn may contain multiple compaction events. A failed end event includes `error` with `committed=false`; the generated summary is still exposed through `phase=summary`.
- `summary_delta` is not written to `result.compactions`; all other `compact` events are recorded in order. `summary_delta` is always emitted by `stream-json` and is not gated by `--include-partial-messages` (that flag only controls `assistant_delta`).
- `summary_delta` is provisional streaming output while the summary is generated; the final summary is the `phase=summary` event, and `committed` on the `phase=end` event indicates whether it was applied.

Exit codes: `0` success, `1` runtime error, `2` usage error, `3` config/model error, `130` SIGINT, `143` SIGTERM.

Current limitations:

- `--max-budget-usd`, `--max-turns`, and `--max-tokens` are intentionally not supported; model budgets are unlimited.
- Headless mode bypasses the TUI slash-command layer, so commands such as `/skill` are not expanded; use the JSON input `load_skill` field for explicit skill loading.
- `DelegateTasks` (sub-agent spawning) is completely disabled in headless mode: it is neither registered nor callable. `AskUser` is registered automatically when an interaction channel exists and omitted otherwise. Work is executed directly by the Orchestrator.
- `--input-format stream-json` accepts text content blocks and local-path image blocks (see "Structured image input"); base64 and remote-URL image blocks are not supported.
- `load_skill` accepts one skill per message; send multiple turns to load more than one.
- Runtime notification injection is available only with `--input-format stream-json`; interactive mode keeps using the `Ctrl+G` temporary instruction.

### 6.5 Built-in Slash Commands

In the interactive CLI, you can type `/` to trigger quick commands (with auto-completion support):

| Command              | Description                                                                                                                                      |
|----------------------|--------------------------------------------------------------------------------------------------------------------------------------------------|
| `/cmds`              | List all available commands and their descriptions                                                                                               |
| `/models`            | Manage model configurations (add, edit, delete, switch, favorite; provider presets and connection test when adding)                               |
| `/extra-tools`       | Open the extra-tools panel to configure whether image input is enabled (default on; protocol injects the matching image tool) and choose the image-understanding processing model |
| `/mcp-view`          | View the MCP status overview and the currently loaded MCP tool list                                                                              |
| `/mcp-restart`       | Restart the MCP background manager and reload configuration                                                                                      |
| `/mcp-switch`        | Interactively toggle MCP services on/off, save changes to `.makecode/mcp_config.json` after confirmation, and attempt incremental enable/disable |
| `/mcp-add`           | Add an MCP service using `<name> [options] -- <cmd> [args...]` syntax; remote services use `--url`; written as disabled by default               |
| `/mcp-delete`        | Delete a specific MCP service configuration and safely shut down the running instance (requires confirmation)                                    |
| `/mcp-help`          | Show an introduction to MCP-related commands                                                                                                     |
| `/load`              | List 6.0 conversations and search by ID, title, or visible text; one selection restores messages, task plan, and Sub-Agent history, with confirmation before deleting an inactive conversation |
| `/skills-switch`     | Toggle skills catalog injection status (On/Off)                                                                                                  |
| `/skills-list`       | Open the project-level Skills panel with search, status filtering, and confirm-to-apply enable/disable drafts                                  |
| `/compact [prompt]`  | Compact the current conversation context; prompt is optional                                                                                     |
| `/tasks`             | View the full task table (read-only)                                                                                                              |
| `/copy`              | Open a read-only conversation panel with text selection and copy support                                                                          |
| `/plan`              | Enter/exit Plan Mode — only read-only and planning tools are allowed in the planning phase                                                       |
| `/help`              | Show all available commands and descriptions                                                                                                      |
| `/new`                | Clear current conversation history                                                                                                               |
| `/pwd`               | Show the current working directory in the Content pane                                                                                           |
| `/cd <path>`         | Switch the current working directory and start a fresh session; supports absolute / relative / quoted paths                                       |
| `/layout`            | Open the layout panel to adjust Content / Tools / Task / Background / Sub-Agent pane ratios                                                       |
| `/flush`             | Fully repaint the TUI screen without changing existing content in any pane                                                                        |
| `/memory-list`       | List current active long-term memories                                                                                                           |
| `/memory-panel`      | Open the long-term memory panel (sorted by `updated_at` ascending)                                                                               |
| `/memory-delete`     | Delete one or more long-term memories by ID                                                                                                       |
| `/memory-config`     | Open memory configuration to edit global context length, memory size, retained tool calls, recall window, and memory management model                       |
| `/memory-update [prompt]` | Proactively add, refine, or remove long-term memories; prompt is optional                                                                  |
| `/hitl`               | Toggle Human-in-the-Loop interception status (On/Off)                                                                                            |
| `/sub-agent-console`  | Toggle Sub-Agent console output status, enabled by default                                                                                       |
| `/quit` / `/exit`    | Exit the program                                                                                                                                 |
| `/update`             | Check for and install the latest version update                                                                                                  |

> 💡 **Tip: MCP-related commands**
> - `/mcp-view`: First shows an MCP status overview, including configured services / enabled in config / disabled in
    config / currently loaded services, then displays the detailed loaded tool table.
> - `/mcp-restart`: Force restarts the MCP background manager, re-reads `.makecode/mcp_config.json`, and reinitializes
    services.
> - `/mcp-switch`: Opens an interactive switch panel. The header “查看总览” button opens the same overview as `/mcp-view`.
    Use `↑/↓` to select a service, `Space` to toggle the draft state, and the bottom actions to either confirm or cancel.
    On confirm, the updated `disabled` values are written back to the config file first, then the system attempts
    incremental enable/disable for the affected services. On cancel, nothing is saved and runtime state remains unchanged.
---

## 7. Operational Constraints

Important built-in rules include:

- Prefer File tools for file reads, writes, and edits; default to terminal searches (e.g., `grep`/`rg`/`find`).
- Regular file reads, writes, and edits should not rely on shell commands.
- Always call `GetTasks(runnable_only=true)` before delegation.
- `DelegateTasks` only accepts tasks from the latest runnable frontier.
- Only parallel-safe and independent tasks should be delegated concurrently.
- Terminal commands must be non-interactive and safe.

---

## 8. How to Extend

### 8.1 Add a Skill

1. Create `.makecode/skills/<name>/` (recommended); legacy `skills/<name>/` remains supported
2. Add `SKILL.md`
3. Include these required frontmatter fields:
    - `name`
    - `description`
   You may also include:
    - `tags`
4. New skills are automatically rescanned and summarized into the Skills Catalog the next time system prompts are built; use `/skills-list` for project-level enable/disable management, persisted in `.makecode/disabled_skills.json`
5. Use `/skills-switch` to temporarily disable the entire Skills Catalog summary injection
6. When the full content of an enabled skill is needed, the agent can call `LoadSkill` directly

### 8.2 Add a Tool

The current tool registration flow is based on `openai.pydantic_function_tool(...)`. The adapter converts the schema to the tool format required by the selected model message format.

Typical steps:

1. Define a Pydantic model
2. Implement the handler function
3. Register the tool in the proper tool collection
4. Add the handler into the related `*_HANDLERS`
5. Include it in the main orchestrator tool aggregation

### 8.3 Code Style and Emoji Formatting

To prevent style and layout messes caused by frequent use of Emojis in CLI outputs and Markdown documents, MakeCode
adopts a unified **V2 Emoji Formatting Strategy**:

- **Left Snug**: If the Emoji is immediately to the right of quotes (`"`, `'`), brackets/tags (`[`, `]`, `(`, `{`, `<`),
  or is at the beginning of a line, the space before the Emoji is removed (e.g., `"[bold red]⚠️"`, `"[📦 Releases]"`).
- **Right Snug**: If the Emoji is immediately to the left of closing punctuation (`"`, `'`, `]`, `}`, `>`, `.`, `,`,`。`,
  `，`, `！`, etc.), or is at the end of a line, the space after the Emoji is removed (e.g., `"User 🤖"`).
- **Normal Spacing**: If the above conditions are not met, and the left/right side is plain text or Markdown control
  characters (`#`, `-`, `*`, etc.), exactly one space is strictly kept on the left/right side of the Emoji (e.g.,
  `Hello 🤖 `, `# 🤖 Title`).

> All `.py` source files and `.md` documents strictly adhere to this formatting strategy.

---

## 9. Troubleshooting

### 9.1 Model Configuration Issues

If model calls fail, use the `/models` command to check:

- Whether model configuration has been added (API address, key, model ID)
- Whether the model is set to `selected` status
- Whether the API key is valid

### 9.2 Path escapes workspace

`FileRead`, `FileCreate`, `FileEdit`, and `FilePatch` enforce workspace boundaries by default. Resolved paths outside the workspace require unified approval.

### 9.3 Terminal command failures

Make sure:

- the detected startup terminal actually exists
- the command does not require interactive input
- the command does not exceed the 120-second timeout

### 9.4 Why delegation fails

Common causes:

- the task is not in the latest `GetTasks(runnable_only=true)` result
- some dependencies are not completed yet
- duplicated or unknown task IDs were passed in
