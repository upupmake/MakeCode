import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils import paths
from utils.skills import SkillInvocationError, SkillLoader


class SkillLoaderTests(unittest.TestCase):
    @staticmethod
    def _write_skill(directory: Path, name: str, description: str) -> None:
        skill_dir = directory / description
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {description}\n---\n{description}\n",
            encoding="utf-8",
        )

    @staticmethod
    def _write_skill_with_frontmatter(directory: Path, name: str, extra: str) -> None:
        skill_dir = directory / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name} description\n{extra}---\n{name} body\n",
            encoding="utf-8",
        )

    def test_loads_unique_names_using_directory_priority(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            install_dir = root / "install"
            workspace_dir = root / "workspace"
            legacy_dir = root / "legacy"
            self._write_skill(legacy_dir, "shared", "legacy")
            self._write_skill(workspace_dir, "shared", "workspace")
            self._write_skill(install_dir, "shared", "install")
            self._write_skill(legacy_dir, "legacy-only", "legacy-only")

            with patch(
                "utils.skills._skills_dirs",
                return_value=[install_dir, workspace_dir, legacy_dir],
            ):
                loader = SkillLoader()

            self.assertEqual(set(loader.skills), {"shared", "legacy-only"})
            self.assertEqual(loader.skills["shared"]["meta"]["description"], "install")

    def test_workspace_directory_overrides_legacy_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            install_dir = root / "install"
            workspace_dir = root / "workspace"
            legacy_dir = root / "legacy"
            self._write_skill(legacy_dir, "shared", "legacy")
            self._write_skill(workspace_dir, "shared", "workspace")

            with patch(
                "utils.skills._skills_dirs",
                return_value=[install_dir, workspace_dir, legacy_dir],
            ):
                loader = SkillLoader()

            self.assertEqual(loader.skills["shared"]["meta"]["description"], "workspace")

    def test_catalog_groups_skills_by_shared_source_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            install_dir = root / "install"
            workspace_dir = root / "workspace"
            self._write_skill(install_dir, "alpha", "alpha description")
            self._write_skill(install_dir / "group", "beta", "beta description")
            self._write_skill(workspace_dir, "gamma", "gamma description")

            with patch(
                "utils.skills._skills_dirs",
                return_value=[install_dir, workspace_dir],
            ):
                loader = SkillLoader()

            descriptions = loader.get_descriptions()
            install_root = f"Directory `{install_dir.absolute().as_posix()}`:"
            workspace_root = f"Directory `{workspace_dir.absolute().as_posix()}`:"
            self.assertEqual(descriptions.count(install_root), 1)
            self.assertEqual(descriptions.count(workspace_root), 1)
            self.assertNotIn("   - Directory:", descriptions)
            self.assertLess(descriptions.index(install_root), descriptions.index("**alpha**"))
            self.assertLess(descriptions.index("**alpha**"), descriptions.index("**beta**"))
            self.assertLess(descriptions.index("**beta**"), descriptions.index(workspace_root))
            self.assertLess(descriptions.index(workspace_root), descriptions.index("**gamma**"))

    def test_load_skill_note_lists_top_level_directories_and_files_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skills_dir = root / "skills"
            skill_dir = skills_dir / "layout"
            (skill_dir / "scripts" / "nested").mkdir(parents=True)
            (skill_dir / "scripts" / "run.sh").write_text("echo hi\n", encoding="utf-8")
            (skill_dir / "scripts" / "nested" / "deep.txt").write_text("deep\n", encoding="utf-8")
            (skill_dir / "references").mkdir()
            (skill_dir / "references" / "guide.md").write_text("guide\n", encoding="utf-8")
            (skill_dir / "LICENSE.txt").write_text("license\n", encoding="utf-8")
            (skill_dir / "SKILL.md").write_text(
                "---\nname: layout\ndescription: layout description\n---\nlayout body\n",
                encoding="utf-8",
            )

            loader = SkillLoader(skills_dir)
            content = loader.get_content("layout")

            self.assertIn(
                "Top-level entries in this skill directory (one level only, not expanded):",
                content,
            )
            self.assertIn("`references/`, `scripts/`", content)
            self.assertIn("`LICENSE.txt`", content)
            self.assertNotIn("run.sh", content)
            self.assertNotIn("guide.md", content)
            self.assertNotIn("deep.txt", content)
            self.assertNotIn("`SKILL.md`", content)

    def test_load_skill_note_omits_layout_without_auxiliary_entries(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skills_dir = root / "skills"
            self._write_skill_with_frontmatter(skills_dir, "plain", "")
            loader = SkillLoader(skills_dir)

            content = loader.get_content("plain")

            self.assertNotIn("Top-level entries in this skill directory", content)
            self.assertIn("plain body", content)

    def test_skips_skills_without_name_or_description(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            skills_dir = Path(temp_dir)
            invalid_documents = {
                "missing-name": "---\ndescription: missing-name\n---\nbody\n",
                "missing-description": "---\nname: missing-description\n---\nbody\n",
                "blank-name": "---\nname: '  '\ndescription: blank-name\n---\nbody\n",
                "blank-description": "---\nname: blank-description\ndescription: '  '\n---\nbody\n",
            }
            for directory, document in invalid_documents.items():
                skill_dir = skills_dir / directory
                skill_dir.mkdir()
                (skill_dir / "SKILL.md").write_text(document, encoding="utf-8")

            loader = SkillLoader(skills_dir)

            self.assertEqual(loader.skills, {})

    def test_prompt_identifies_default_user_skill_installation_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            install_config = root / "install" / ".makecode"
            workspace_root = root / "workspace"
            skills_dir = workspace_root / ".makecode" / "skills"

            with (
                patch.object(paths, "_INSTALL_MAKECODE_DIR", install_config),
                patch.object(paths, "_WORKDIR", workspace_root),
            ):
                loader = SkillLoader(skills_dir)
                for has_skills in (False, True):
                    with self.subTest(has_skills=has_skills):
                        if has_skills:
                            self._write_skill(skills_dir, "demo", "demo description")
                        prompt = loader.render_prompt_block()

                        expected = (install_config / "skills").as_posix()
                        self.assertIn(
                            f"Default installation directory for user skills: `{expected}`",
                            prompt,
                        )
                        self.assertNotIn(
                            f"Default installation directory for user skills: `{skills_dir.as_posix()}`",
                            prompt,
                        )
                        self.assertIn("Unless the user explicitly requests a workspace-local installation", prompt)
                        self.assertIn("Use the workspace `.makecode/skills/` directory only", prompt)
                        self.assertIn(
                            "move the complete directory containing its `SKILL.md`",
                            prompt,
                        )
                        self.assertIn("move the complete collection directory", prompt)

    def test_creates_install_and_workspace_skill_directories_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            install_root = root / "install"
            workspace_root = root / "workspace"

            with (
                patch.object(paths, "_INSTALL_DIR", install_root),
                patch.object(paths, "_INSTALL_MAKECODE_DIR", install_root / ".makecode"),
                patch.object(paths, "_WORKDIR", workspace_root),
            ):
                install_skills = paths.install_skills_dir()
                workspace_skills = paths.workspace_skills_dir()
                legacy_skills = paths.workspace_legacy_skills_dir()

            self.assertTrue(install_skills.is_dir())
            self.assertTrue(workspace_skills.is_dir())
            self.assertFalse(legacy_skills.exists())
            self.assertEqual(install_skills, install_root / ".makecode" / "skills")
            self.assertEqual(workspace_skills, workspace_root / ".makecode" / "skills")

    def test_uses_install_makecode_directory_for_published_install_skills(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            install_root = Path(temp_dir) / "published"

            with patch.object(paths, "_INSTALL_MAKECODE_DIR", install_root):
                install_skills = paths.install_skills_dir()

            self.assertEqual(install_skills, install_root / "skills")
            self.assertTrue(install_skills.is_dir())

    def test_switching_workspace_does_not_load_previous_legacy_skills(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            install_root = root / "install"
            previous_workspace = root / "previous"
            current_workspace = root / "current"
            self._write_skill(previous_workspace / "skills", "previous-only", "previous-only")
            self._write_skill(current_workspace / "skills", "current-only", "current-only")
            expected = (install_root / ".makecode" / "skills").as_posix()
            installation_hint = f"Default installation directory for user skills: `{expected}`"

            with (
                patch.object(paths, "_INSTALL_DIR", install_root),
                patch.object(paths, "_INSTALL_MAKECODE_DIR", install_root / ".makecode"),
                patch.object(paths, "_WORKDIR", previous_workspace),
            ):
                loader = SkillLoader()
                self.assertIn("previous-only", loader.skills)
                self.assertIn(installation_hint, loader.render_prompt_block())

                paths.set_workdir(current_workspace)
                loader.refresh_workspace()
                self.assertIn(installation_hint, loader.render_prompt_block())

            self.assertNotIn("previous-only", loader.skills)
            self.assertIn("current-only", loader.skills)

    def test_disabled_skills_are_persisted_and_excluded_from_prompt_and_load(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skills_dir = root / "skills"
            config_file = root / "disabled_skills.json"
            self._write_skill(skills_dir, "enabled-skill", "enabled description")
            self._write_skill(skills_dir, "disabled-skill", "disabled description")
            loader = SkillLoader(skills_dir, config_file)

            loader.set_skill_enabled("disabled-skill", False)

            self.assertEqual(
                json.loads(config_file.read_text(encoding="utf-8")),
                ["disabled-skill"],
            )
            self.assertIn("enabled-skill", loader.skills)
            self.assertNotIn("disabled-skill", loader.skills)
            self.assertNotIn("disabled-skill", loader.render_prompt_block())
            self.assertIn("Unknown or disabled skill 'disabled-skill'", loader.get_content("disabled-skill"))

    def test_slash_commands_include_only_enabled_non_reserved_skills(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skills_dir = root / "skills"
            config_file = root / "disabled_skills.json"
            self._write_skill(skills_dir, "enabled-skill", "enabled description")
            self._write_skill(skills_dir, "disabled-skill", "disabled description")
            self._write_skill(skills_dir, "help", "reserved description")
            config_file.write_text('["disabled-skill"]', encoding="utf-8")
            loader = SkillLoader(skills_dir, config_file)

            commands = loader.get_slash_commands({"/help"})

            self.assertEqual(commands, {"/enabled-skill": "enabled description"})

            loader.set_skill_enabled("enabled-skill", False)
            self.assertEqual(loader.get_slash_commands({"/help"}), {})

            loader.set_skill_enabled("enabled-skill", True)
            self.assertEqual(
                loader.get_slash_commands({"/help"}),
                {"/enabled-skill": "enabled description"},
            )

    def test_slash_command_expands_skill_content_and_preserves_user_query(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skills_dir = root / "skills"
            self._write_skill(skills_dir, "demo-skill", "demo description")
            loader = SkillLoader(skills_dir, root / "disabled_skills.json")

            expanded = loader.expand_slash_command("/demo-skill 处理这个请求")

            self.assertIsNotNone(expanded)
            self.assertTrue(expanded.startswith("<skill name=\"demo-skill\">"))
            self.assertIn("demo description", expanded)
            self.assertTrue(expanded.endswith("</skill>\n\nUser: 处理这个请求"))
            self.assertEqual(
                loader.expand_slash_command("/demo-skill\n处理这个请求"),
                expanded,
            )
            bare = loader.expand_slash_command("/demo-skill")
            self.assertIsNotNone(bare)
            self.assertTrue(bare.endswith("</skill>"))
            self.assertNotIn("\n\nUser:", bare)
            self.assertIsNone(loader.expand_slash_command("/demo-skill-other 处理这个请求"))

    def test_reenabling_skill_removes_it_from_disabled_list(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skills_dir = root / "skills"
            config_file = root / "disabled_skills.json"
            self._write_skill(skills_dir, "demo", "demo description")
            config_file.write_text('["demo"]', encoding="utf-8")
            loader = SkillLoader(skills_dir, config_file)

            entries = loader.get_skill_entries()
            self.assertEqual(entries[0]["enabled"], False)

            loader.set_skill_enabled("demo", True)

            self.assertEqual(json.loads(config_file.read_text(encoding="utf-8")), [])
            self.assertIn("demo", loader.skills)

    def test_applies_multiple_skill_states_with_one_config_write(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skills_dir = root / "skills"
            config_file = root / "disabled_skills.json"
            self._write_skill(skills_dir, "alpha", "alpha description")
            self._write_skill(skills_dir, "beta", "beta description")
            config_file.write_text('["beta", "removed-skill"]', encoding="utf-8")
            loader = SkillLoader(skills_dir, config_file)

            with patch("utils.skills.write_disabled_skill_names") as write_disabled:
                loader.apply_skill_enabled_states({"alpha": False, "beta": True})

            write_disabled.assert_called_once_with(
                {"alpha", "removed-skill"}, config_file
            )

    def test_disable_model_invocation_hides_skill_from_prompt_but_keeps_slash_command(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skills_dir = root / "skills"
            self._write_skill_with_frontmatter(
                skills_dir, "manual-only", "disable-model-invocation: true\n"
            )
            loader = SkillLoader(skills_dir, root / "disabled_skills.json")

            self.assertIn("manual-only", loader.skills)
            self.assertNotIn("manual-only", loader.render_prompt_block())
            self.assertNotIn("manual-only", loader.get_descriptions())
            self.assertIn("user-invocable only", loader.get_content("manual-only"))
            self.assertEqual(
                loader.get_slash_commands(),
                {"/manual-only": "manual-only description"},
            )
            expanded = loader.expand_slash_command("/manual-only 执行任务")
            self.assertIsNotNone(expanded)
            self.assertIn("manual-only body", expanded)
            self.assertTrue(expanded.endswith("User: 执行任务"))

    def test_render_user_invocation_allows_manual_only_skills(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skills_dir = root / "skills"
            self._write_skill_with_frontmatter(
                skills_dir, "manual-only", "disable-model-invocation: true\n"
            )
            loader = SkillLoader(skills_dir, root / "disabled_skills.json")

            rendered = loader.render_user_invocation("manual-only")

            self.assertTrue(rendered.startswith('<skill name="manual-only">'))
            self.assertIn("manual-only body", rendered)

    def test_render_user_invocation_rejects_unknown_and_disabled_skills(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skills_dir = root / "skills"
            config_file = root / "disabled_skills.json"
            self._write_skill(skills_dir, "demo", "demo description")
            loader = SkillLoader(skills_dir, config_file)

            self.assertEqual(
                loader.render_user_invocation("demo"),
                loader.get_content("demo"),
            )
            with self.assertRaisesRegex(
                SkillInvocationError, "Unknown or disabled skill 'missing'"
            ):
                loader.render_user_invocation("missing")

            config_file.write_text('["demo"]', encoding="utf-8")
            loader = SkillLoader(skills_dir, config_file)
            with self.assertRaisesRegex(
                SkillInvocationError, "Unknown or disabled skill 'demo'"
            ):
                loader.render_user_invocation("demo")

    def test_prompt_reports_no_skills_when_all_are_user_invocable_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skills_dir = root / "skills"
            self._write_skill_with_frontmatter(
                skills_dir, "manual-only", "disable-model-invocation: true\n"
            )
            loader = SkillLoader(skills_dir, root / "disabled_skills.json")

            prompt = loader.render_prompt_block()

            self.assertIn("No skills are currently available in this workspace.", prompt)
            self.assertNotIn("## Available Skills", prompt)
            self.assertNotIn("manual-only", prompt)

    def test_disabled_skills_config_takes_priority_over_model_invocation_flag(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            skills_dir = root / "skills"
            config_file = root / "disabled_skills.json"
            self._write_skill_with_frontmatter(
                skills_dir, "manual-only", "disable-model-invocation: true\n"
            )
            config_file.write_text('["manual-only"]', encoding="utf-8")
            loader = SkillLoader(skills_dir, config_file)

            self.assertNotIn("manual-only", loader.skills)
            self.assertEqual(loader.get_slash_commands(), {})
            self.assertIsNone(loader.expand_slash_command("/manual-only 执行任务"))
            self.assertNotIn("manual-only", loader.render_prompt_block())
            self.assertIn(
                "Unknown or disabled skill 'manual-only'",
                loader.get_content("manual-only"),
            )

    def test_disable_model_invocation_accepts_boolean_aliases(self):
        for value in ("true", "TRUE", "yes", "on", "1"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                skills_dir = root / "skills"
                self._write_skill_with_frontmatter(
                    skills_dir, "flagged", f"disable-model-invocation: {value}\n"
                )
                loader = SkillLoader(skills_dir, root / "disabled_skills.json")

                self.assertIn("user-invocable only", loader.get_content("flagged"))
        for value in ("false", "no", "off", "0", "unknown"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                skills_dir = root / "skills"
                self._write_skill_with_frontmatter(
                    skills_dir, "flagged", f"disable-model-invocation: {value}\n"
                )
                loader = SkillLoader(skills_dir, root / "disabled_skills.json")

                self.assertIn('<skill name="flagged">', loader.get_content("flagged"))

    def test_switching_workspace_refreshes_disabled_skill_configuration(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            install_root = root / "install"
            previous_workspace = root / "previous"
            current_workspace = root / "current"
            self._write_skill(install_root / ".makecode" / "skills", "shared", "shared")
            (previous_workspace / ".makecode").mkdir(parents=True)
            (previous_workspace / ".makecode" / "disabled_skills.json").write_text(
                '["shared"]', encoding="utf-8"
            )

            with (
                patch.object(paths, "_INSTALL_DIR", install_root),
                patch.object(paths, "_INSTALL_MAKECODE_DIR", install_root / ".makecode"),
                patch.object(paths, "_WORKDIR", previous_workspace),
            ):
                loader = SkillLoader()
                self.assertNotIn("shared", loader.skills)

                paths.set_workdir(current_workspace)
                loader.refresh_workspace()

            self.assertIn("shared", loader.skills)


class InstallRuntimePathTests(unittest.TestCase):
    def test_frozen_macos_runtime_files_use_application_support(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            install_root = root / "MakeCode"
            support_dir = root / "Application Support" / "MakeCode"

            with (
                patch.object(paths, "_is_frozen", True),
                patch.object(paths, "_INSTALL_DIR", install_root),
                patch.object(paths, "_INSTALL_MAKECODE_DIR", support_dir),
                patch.object(paths, "_WORKDIR", root / "workspace"),
                patch("sys.platform", "darwin"),
            ):
                skills = paths.install_skills_dir()
                cache = paths.install_ts_cache_dir()
                prompt = SkillLoader().render_prompt_block()

            self.assertEqual(skills, support_dir / "skills")
            self.assertIn(
                f"Default installation directory for user skills: `{skills.as_posix()}`",
                prompt,
            )
            self.assertEqual(cache, support_dir / "ts_cache")
            self.assertTrue(skills.is_dir())
            self.assertTrue(cache.is_dir())
            self.assertFalse((install_root / ".makecode").exists())
            self.assertFalse((install_root / "ts_cache").exists())

    def test_frozen_windows_runtime_files_stay_beside_install_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            install_root = Path(temp_dir) / "MakeCode"
            makecode_dir = install_root / ".makecode"

            with (
                patch.object(paths, "_is_frozen", True),
                patch.object(paths, "_INSTALL_DIR", install_root),
                patch.object(paths, "_INSTALL_MAKECODE_DIR", makecode_dir),
                patch("sys.platform", "win32"),
            ):
                skills = paths.install_skills_dir()
                cache = paths.install_ts_cache_dir()

            self.assertEqual(skills, makecode_dir / "skills")
            self.assertEqual(cache, install_root / "ts_cache")
            self.assertTrue(skills.is_dir())
            self.assertTrue(cache.is_dir())

    def test_frozen_linux_runtime_files_stay_beside_install_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            install_root = Path(temp_dir) / "MakeCode"
            makecode_dir = install_root / ".makecode"

            with (
                patch.object(paths, "_is_frozen", True),
                patch.object(paths, "_INSTALL_DIR", install_root),
                patch.object(paths, "_INSTALL_MAKECODE_DIR", makecode_dir),
                patch("sys.platform", "linux"),
            ):
                skills = paths.install_skills_dir()
                cache = paths.install_ts_cache_dir()

            self.assertEqual(skills, makecode_dir / "skills")
            self.assertEqual(cache, install_root / "ts_cache")
            self.assertTrue(skills.is_dir())
            self.assertTrue(cache.is_dir())


if __name__ == "__main__":
    unittest.main()
