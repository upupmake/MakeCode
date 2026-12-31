import unittest
from unittest.mock import patch

from prompts import (
    get_memory_decision_system_prompt,
    get_orchestrator_system_prompt,
    get_report_assistant_system_prompt,
    get_sub_agent_summary_prompt,
    get_sub_agent_system_prompt,
    get_summary_user_prompt,
    get_title_generation_system_prompt,
)
from utils.common import sanitize_title
from utils.skills import SKILL_LOADER


class PromptPolicyTests(unittest.TestCase):
    def _orchestrator_prompt(self, plan_mode: bool) -> str:
        with patch.object(SKILL_LOADER, "render_prompt_block", return_value=""):
            return get_orchestrator_system_prompt(
                "/workspace",
                "zsh",
                plan_mode=plan_mode,
            )

    def _sub_agent_prompt(self) -> str:
        with patch.object(SKILL_LOADER, "render_prompt_block", return_value=""):
            return get_sub_agent_system_prompt(
                "Tester",
                "/workspace",
                "zsh",
            )

    def test_sub_agent_prompt_does_not_expose_delegation_concepts(self):
        prompt = self._sub_agent_prompt()

        self.assertNotIn("DelegateTasks", prompt)
        self.assertNotIn("dedicated sub-agent confirmation dialog", prompt)
        self.assertNotIn("Approve Delegation", prompt)
        self.assertNotIn("Orchestrator Execution", prompt)
        self.assertNotIn("MUST confirm with the user first", prompt)
        self.assertIn("Otherwise report the blocker clearly", prompt)

    def test_orchestrator_requires_consent_for_runtime_dependency_installation(self):
        expected = (
            "In Act Mode, if a required runtime dependency is missing during execution, "
            "ask the user whether to install it and proceed with installation only after "
            "receiving explicit consent."
        )
        for plan_mode in (False, True):
            with self.subTest(plan_mode=plan_mode):
                prompt = self._orchestrator_prompt(plan_mode=plan_mode)
                self.assertIn(expected, prompt)
                self.assertIn("Plan Mode remains read-only", prompt)

    def test_sub_agent_can_install_absent_runtime_dependencies_and_report(self):
        prompt = self._sub_agent_prompt()

        self.assertIn(
            "In Act Mode, if a required runtime dependency is not installed, you may "
            "install it as needed and report the installation to the Orchestrator.",
            prompt,
        )
        self.assertNotIn("obtain the user's explicit consent before installation", prompt)

    def test_sub_agent_reports_existing_dependency_conflicts_or_reinstallation(self):
        prompt = self._sub_agent_prompt()

        self.assertIn(
            "If an existing dependency conflicts or needs reinstallation, report it to "
            "the Orchestrator instead of reinstalling or changing it on your own.",
            prompt,
        )

    def test_prompts_omit_search_tool_names_and_detailed_terminal_search_formatting(self):
        for prompt in (
            self._orchestrator_prompt(plan_mode=False),
            self._orchestrator_prompt(plan_mode=True),
            self._sub_agent_prompt(),
        ):
            self.assertNotIn("ContentSearch", prompt)
            self.assertNotIn("FileSearch", prompt)
            self.assertIn("For file, path, and text searches, use RunTerminalCommand by default", prompt)
            self.assertIn("Do not assume a particular search program is installed", prompt)
            self.assertIn("Use RunTerminalCommand for: builds, tests, git, package management, system info, and file, path, and text searches", prompt)
            self.assertNotIn("repository searches", prompt)
            self.assertNotIn("When searching with RunTerminalCommand", prompt)
            self.assertNotIn("absolute path and an explicit type marker", prompt)
            self.assertNotIn("Desired content-search shape", prompt)
            self.assertNotIn("/absolute/path", prompt)

    def test_file_read_default_and_edit_fallback_are_consistent_across_agents(self):
        for prompt in (
            self._orchestrator_prompt(plan_mode=False),
            self._orchestrator_prompt(plan_mode=True),
            self._sub_agent_prompt(),
        ):
            self.assertIn("Omit `regions` to read the first 300 lines", prompt)
            self.assertIn("use FilePatch first", prompt)
            self.assertIn("Use FileEdit only after FilePatch repeatedly fails or produces an unsatisfactory result", prompt)

    def test_prompts_widen_file_context_after_patch_or_edit_failures(self):
        for prompt in (
            self._orchestrator_prompt(plan_mode=False),
            self._orchestrator_prompt(plan_mode=True),
            self._sub_agent_prompt(),
        ):
            self.assertIn("If FilePatch or FileEdit fails because the selected context is ambiguous", prompt)
            self.assertIn("Re-run FileRead with a wider contiguous range", prompt)
            self.assertIn("more unchanged context in the FilePatch hunk or FileEdit search_content", prompt)
            self.assertIn("correct and retry only the entries listed under `Detected failures`", prompt)
            self.assertIn("Never copy FileRead's `<line number>:` prefixes into edits.", prompt)
            self.assertIn("all hunks in one `*** Update File` section are matched together in the order supplied", prompt)
            self.assertIn("exactly one non-overlapping forward match sequence exists", prompt)
            self.assertIn("later hunks may disambiguate earlier repeated text", prompt)
            self.assertIn("An unnumbered `@@` hunk searches forward", prompt)
            self.assertIn("may select a later matching occurrence", prompt)
            self.assertIn("never one before the current hunk position", prompt)
            self.assertIn("Matching tries exact lines first", prompt)
            self.assertIn("ignores trailing whitespace", prompt)
            self.assertIn("Unicode punctuation is not normalized", prompt)
            self.assertIn("first re-run FileRead and regenerate the complete patch for the failed entries from the current content", prompt)
            self.assertIn("then retry those corrected entries with FilePatch", prompt)
            self.assertNotIn("do not resubmit the same patch", prompt)
            self.assertNotIn("do not retry the same narrow block", prompt)

    def test_plan_mode_prompt_lists_read_only_search_commands(self):
        prompt = self._orchestrator_prompt(plan_mode=True)

        self.assertIn("AskUser — bounded clarification when planning depends on user preference or scope", prompt)
        self.assertIn("grep", prompt)
        self.assertIn("rg", prompt)
        self.assertIn("find", prompt)
        self.assertIn("ls", prompt)
        self.assertIn("cat", prompt)
        self.assertIn("findstr", prompt)
        self.assertIn("Get-ChildItem", prompt)
        self.assertIn("Select-String", prompt)
        self.assertIn("only in read-only/inspection forms", prompt)
        self.assertIn("write-back flags such as `sed -i`", prompt)
        self.assertIn("not permission to modify files", prompt)

    def test_orchestrator_prompt_defines_all_delegation_dialog_outcomes(self):
        prompt = self._orchestrator_prompt(plan_mode=False)

        self.assertIn("Approve Delegation starts the selected sub-agents", prompt)
        self.assertIn("execute that batch directly and must not delegate it again", prompt)
        self.assertIn("must neither delegate nor execute that batch automatically", prompt)
        self.assertIn("return control to the user", prompt)

    def test_act_mode_uses_task_manager_only_for_multi_step_planning(self):
        prompt = self._orchestrator_prompt(plan_mode=False)

        self.assertIn("Use TaskManager for tasks that require multi-step planning", prompt)
        self.assertIn("execute simple single-step tasks directly without creating a task plan", prompt)
        self.assertNotIn("Always plan work with TaskManager first", prompt)
        self.assertIn("Execution loop for tasks that require multi-step planning", prompt)

    def test_orchestrator_prompt_limits_delegation_to_worthwhile_parallel_batches(self):
        prompt = self._orchestrator_prompt(plan_mode=False)

        self.assertIn("at least two runnable tasks", prompt)
        self.assertIn("substantial enough or sufficiently well-suited to parallel execution", prompt)
        self.assertIn("Execute single tasks, serial task chains, and batches of trivial tasks directly", prompt)
        self.assertIn("sub-agents are not a substitute for unavailable background-task execution", prompt)

    def test_plan_mode_separates_destructive_plan_reset(self):
        prompt = self._orchestrator_prompt(plan_mode=True)
        planning_line = next(
            line for line in prompt.splitlines()
            if line.startswith(" - TaskManager planning tools")
        )

        self.assertIn("CreateTasks, UpdateTasks, DeleteTasks, GetTasks", planning_line)
        self.assertNotIn("UpdateTasksContent", planning_line)
        self.assertIn("Task deletion:", prompt)
        self.assertIn(
            "DeleteTasks — removes only the explicitly listed task IDs",
            prompt,
        )
        self.assertIn("Include all dependent task IDs explicitly", prompt)

    def test_memory_actions_match_mode_tool_availability(self):
        plan_prompt = self._orchestrator_prompt(plan_mode=True)
        act_prompt = self._orchestrator_prompt(plan_mode=False)

        self.assertIn("RecallLongTermMemory — read-only long-term memory recall", plan_prompt)
        self.assertIn("ManageLongTermMemory — long-term memory changes", plan_prompt)
        self.assertNotIn("Call `ManageLongTermMemory`", plan_prompt)
        self.assertIn("Call `ManageLongTermMemory`", act_prompt)
        self.assertNotIn("RememberLongTermMemory", plan_prompt)
        self.assertNotIn("RememberLongTermMemory", act_prompt)

    def test_memory_decision_prompt_injects_configured_capacity_and_overflow(self):
        with patch("utils.memory.get_memory_size", return_value=12):
            prompt = get_memory_decision_system_prompt()

        self.assertIn("capped at 12 records", prompt)
        self.assertIn("`memory_size` from /memory-config", prompt)
        self.assertIn("automatically logically deletes the oldest active memories first", prompt)
        self.assertIn("ordered by updated_at then created_at", prompt)
        self.assertIn("Overflow eviction happens automatically on append.", prompt)
        self.assertIn("Merge same-type memories that share the same topic, future trigger, and required assistant behavior", prompt)
        self.assertIn("keep every distinctive durable fact, constraint, exception, and reuse cue", prompt)
        self.assertNotIn("Prefer UpdateLongTermMemory or no-op over appending when the set is already at capacity", prompt)

    def test_prompts_follow_the_users_language(self):
        expected = "Respond in the user's language"

        self.assertIn(expected, self._orchestrator_prompt(plan_mode=False))
        self.assertIn(expected, self._sub_agent_prompt())

    def test_orchestrator_prompt_includes_dynamic_mcp_config_path(self):
        with patch("prompts.paths.mcp_config_file", return_value="/config/mcp_config.json"):
            prompt = self._orchestrator_prompt(plan_mode=False)

        self.assertIn("MCP configuration file: /config/mcp_config.json", prompt)

    def test_mode_prompts_keep_one_current_mode_statement(self):
        plan_prompt = self._orchestrator_prompt(plan_mode=True)
        act_prompt = self._orchestrator_prompt(plan_mode=False)

        self.assertEqual(1, plan_prompt.count("You are in Plan Mode"))
        self.assertEqual(1, act_prompt.count("You are in Act Mode"))
        self.assertIn("Do not modify files, execute modification commands, or delegate tasks", plan_prompt)
        self.assertIn("stop modifications immediately and return to read-only planning", act_prompt)
        self.assertIn(
            "Before delegation, call GetTasks(runnable_only=true)",
            act_prompt,
        )
        self.assertIn("user request or goal, limits and constraints", act_prompt)
        self.assertIn("allowed and disallowed scope", act_prompt)
        self.assertIn("expected output, verification evidence", act_prompt)

    def test_each_agent_prompt_has_one_verification_policy(self):
        orchestrator_prompt = self._orchestrator_prompt(plan_mode=False)
        sub_agent_prompt = self._sub_agent_prompt()

        self.assertEqual(1, orchestrator_prompt.count("# Verification Before Completion"))
        self.assertEqual(1, sub_agent_prompt.count("# Verification Before Completion"))
        self.assertEqual(1, orchestrator_prompt.count("If verification is unavailable"))
        self.assertEqual(1, sub_agent_prompt.count("If verification is unavailable"))
        self.assertIn("Independently verify delegated reports", orchestrator_prompt)
        self.assertIn("Report the concrete evidence", sub_agent_prompt)

    def test_recovery_report_prompts_keep_compact_machine_readable_protocol(self):
        summary_prompt = get_sub_agent_summary_prompt(
            executed_steps=4,
            max_steps=40,
            todo_snapshot="[>] verify",
            conversation_text="### user:\nwork",
        )
        assistant_prompt = get_report_assistant_system_prompt()

        for prompt in (summary_prompt, assistant_prompt):
            self.assertIn("## Status", prompt)
            self.assertIn("## Completed Work", prompt)
            self.assertIn("## Verification", prompt)
            self.assertIn("## Remaining Work", prompt)
            self.assertIn("## Blockers", prompt)
            self.assertIn("COMPLETION_STATUS: completed", prompt)
            self.assertIn("COMPLETION_STATUS: not_completed", prompt)
            self.assertNotIn("extremely detailed", prompt.lower())
            self.assertNotIn("Confidence Assessment", prompt)

        self.assertIn("Executed steps: 4/40", summary_prompt)
        self.assertIn("[>] verify", summary_prompt)
        self.assertIn("Conversation transcript:\n### user:\nwork", summary_prompt)
        self.assertNotIn("stringified JSON", summary_prompt)

    def test_sub_agent_uses_todos_only_for_multi_step_tasks(self):
        prompt = self._sub_agent_prompt()

        self.assertIn("context_prompt is authoritative for task scope", prompt)
        self.assertIn("cannot expand or override the context_prompt", prompt)
        self.assertNotIn("SOLE source of truth", prompt)
        self.assertIn("Use TodoUpdate for multi-step tasks", prompt)
        self.assertIn("execute genuinely single-step tasks directly", prompt)
        self.assertNotIn("Call TodoUpdate to create", prompt)

    def test_act_mode_resolves_uncertainty_by_risk(self):
        prompt = self._orchestrator_prompt(plan_mode=False)

        self.assertIn("First use read-only inspection", prompt)
        self.assertIn("Use AskUser when an unresolved decision affects", prompt)
        self.assertIn("Do not use AskUser for facts available from tools", prompt)
        self.assertIn("user-visible behavior, data, architecture, scope, or irreversible outcomes", prompt)
        self.assertIn("For low-risk implementation details, choose the smallest reasonable option", prompt)
        self.assertNotIn("Resolve ambiguous requirements with the user before creating tasks", prompt)

    def test_compaction_prompt_preserves_execution_continuity(self):
        prompt = get_summary_user_prompt("context limit")

        for expected in (
            "modified or newly created files",
            "Remaining tasks and exact next steps",
            "Verification commands or checks and their results",
            "Explicit user constraints, preferences, and approved choices",
            "Errors, blockers, unresolved questions",
            "Current TaskManager task statuses and dependencies",
        ):
            self.assertIn(expected, prompt)
        self.assertIn("Compaction reason: context limit", prompt)

    def test_compaction_prompt_only_preserves_memories_that_clearly_affected_the_round(self):
        prompt = get_summary_user_prompt("context limit")
        reminder = "后续如果当前上下文中缺少用户请求相关的记忆，可先进行一次记忆召回，但召回内容仅供参考。"

        self.assertIn("## Applied long-term memories", prompt)
        self.assertIn("conversation span represented by the provided transcript", prompt)
        self.assertIn("later assistant decision, tool action, implementation choice, verification command, or answer", prompt)
        self.assertIn("can be specifically connected to it", prompt)
        self.assertIn("A memory being recalled, potentially relevant, mentioned, or topically similar is not evidence", prompt)
        self.assertIn("If uncertain, treat it as not applied", prompt)
        self.assertIn("Preserve each applied memory ID exactly as recalled", prompt)
        self.assertIn("Memory IDs with the same concrete effect may be grouped in one list item", prompt)
        self.assertIn("- `<memory_id>`, `<memory_id>` — <brief concrete effect>", prompt)
        self.assertIn("wrap every memory ID in backticks", prompt)
        self.assertIn("place the reminder exactly once after the list", prompt)
        self.assertIn(reminder, prompt)
        self.assertIn("This section must be the final part of the summary", prompt)
        self.assertIn("no recalled memory clearly affected the represented conversation span", prompt)
        self.assertIn("omit the heading, memory IDs, explanations, and reminder sentence entirely", prompt)

    def test_title_prompt_has_explicit_unicode_character_limit(self):
        prompt = get_title_generation_system_prompt()

        self.assertIn("MUST be between 1 and 30 Unicode characters", prompt)
        self.assertIn("counting spaces and punctuation", prompt)
        self.assertNotIn("under 15 characters recommended", prompt)
        self.assertIn("filename-safe", prompt)
        long_title = "a" * 50
        self.assertEqual(long_title, sanitize_title(long_title))

    def test_title_prompt_prioritizes_current_user_request_over_recalled_memory(self):
        prompt = get_title_generation_system_prompt()

        self.assertIn("# Current User Request", prompt)
        self.assertIn("# Potentially Relevant Memories", prompt)
        self.assertIn("Ignore recalled memory when choosing the title topic", prompt)
        self.assertIn("If no Current User Request section exists", prompt)


def test_orchestrator_prompt_has_static_project_instructions_notice(tmp_path):
    (tmp_path / "AGENTS.md").write_text("UNIQUE_PROJECT_RULE", encoding="utf-8")

    with patch.object(SKILL_LOADER, "render_prompt_block", return_value=""):
        prompt = get_orchestrator_system_prompt(str(tmp_path), "zsh", plan_mode=False)

    assert "# Project Instructions (AGENTS.md)" in prompt
    assert "These project instructions replace all previously provided project instructions." in prompt
    assert "The previously provided project instructions no longer apply." in prompt
    assert "UNIQUE_PROJECT_RULE" not in prompt


def test_orchestrator_prompt_is_stable_across_agents_md_changes(tmp_path):
    with patch.object(SKILL_LOADER, "render_prompt_block", return_value=""):
        (tmp_path / "AGENTS.md").write_text("first rules", encoding="utf-8")
        first = get_orchestrator_system_prompt(str(tmp_path), "zsh", plan_mode=False)
        (tmp_path / "AGENTS.md").write_text("second rules", encoding="utf-8")
        second = get_orchestrator_system_prompt(str(tmp_path), "zsh", plan_mode=False)

    assert first == second


def test_sub_agent_prompt_embeds_delegation_time_agents_md(tmp_path):
    instructions = tmp_path / "AGENTS.md"
    instructions.write_text("SUBAGENT_RULE", encoding="utf-8")

    with patch.object(SKILL_LOADER, "render_prompt_block", return_value=""):
        prompt = get_sub_agent_system_prompt("Tester", str(tmp_path), "zsh")

    assert "SUBAGENT_RULE" in prompt
    assert "Loaded at delegation time" in prompt
    assert f"## {instructions.resolve()}" in prompt


def test_sub_agent_prompt_omits_delegation_snapshot_without_file(tmp_path):
    with patch.object(SKILL_LOADER, "render_prompt_block", return_value=""):
        prompt = get_sub_agent_system_prompt("Tester", str(tmp_path), "zsh")

    assert f"# AGENTS.md instructions for {tmp_path.resolve()}" not in prompt


def test_title_prompt_ignores_project_instructions():
    prompt = get_title_generation_system_prompt()

    assert "Ignore project instructions under `# AGENTS.md instructions`" in prompt


if __name__ == "__main__":
    unittest.main()
