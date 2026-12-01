"""Shared and user skill documents."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.prompt import build_prompt
from agent.registry import call_tool
from agent.skills import manage_skill, read_skill, list_skills
import agent.tools  # noqa: F401


_DOC = """---
name: {name}
description: Use when checking the catalog.
---

# Steps
Say hello.
"""


class SkillTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        root = Path(self._dir.name)
        self.shared = root / "shared"
        self.user = root / "user"
        self.sessions = root / "sessions"
        self.shared.mkdir()
        self.user.mkdir()
        self.sessions.mkdir()
        self._patches = [
            patch("agent.skills.SHARED_ROOT", self.shared),
            patch("agent.skills.USER_ROOT", self.user),
            patch("agent.skills.SESSION_SKILLS", self.sessions),
            patch("agent.skills.USERS_ROOT", root / "users"),
        ]
        for item in self._patches:
            item.start()
            self.addCleanup(item.stop)

    def _write_shared(self, name: str, body: str, category: str = "") -> None:
        dest = self.shared / category / name if category else self.shared / name
        dest.mkdir(parents=True)
        (dest / "SKILL.md").write_text(body.format(name=name), encoding="utf-8")

    def test_user_skill_overrides_shared(self):
        self._write_shared("notes", _DOC)
        created = manage_skill(
            "patch", "notes",
            content=_DOC.format(name="notes").replace(
                "Say hello.", "Say hello from the user."),
        )
        self.assertNotIn("error", created)
        listed = list_skills()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["origin"], "user")
        self.assertTrue(listed[0]["overrides_shared"])
        viewed = read_skill("notes")
        self.assertIn("from the user", viewed["content"])
        shared = (self.shared / "notes" / "SKILL.md").read_text()
        self.assertNotIn("from the user", shared)

    def test_user_skills_are_private_per_user(self):
        created = manage_skill(
            "create", "private",
            content=_DOC.format(name="private").replace("Say hello.", "Alice only."),
            user_id="alice",
        )
        self.assertNotIn("error", created)
        self.assertEqual([row["name"]
                         for row in list_skills(user_id="alice")], ["private"])
        self.assertEqual(list_skills(user_id="bob"), [])
        self.assertIn("Alice only.", read_skill("private", user_id="alice")["content"])
        self.assertIn("unknown skill", read_skill("private", user_id="bob")["error"])

    def test_create_user_skill_can_override_shared(self):
        self._write_shared("notes", _DOC)
        created = manage_skill(
            "create", "notes",
            content=_DOC.format(name="notes").replace(
                "Say hello.", "Say hello from the user."),
        )
        self.assertNotIn("error", created)
        self.assertEqual(created["origin"], "user")
        listed = list_skills()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["origin"], "user")
        self.assertTrue(listed[0]["overrides_shared"])
        self.assertIn("from the user", read_skill("notes")["content"])
        self.assertIn("Say hello.", (self.shared / "notes" / "SKILL.md").read_text())

    def test_patch_of_shared_skill_writes_a_user_copy(self):
        self._write_shared("notes", _DOC, category="core")
        result = manage_skill(
            "patch", "notes", old_string="Say hello.", new_string="Say goodbye.",
        )
        self.assertEqual(result["origin"], "user")
        self.assertIn("Say goodbye.", read_skill("notes")["content"])
        self.assertIn("Say hello.", (self.shared / "core" /
                      "notes" / "SKILL.md").read_text())
        self.assertIn("Say goodbye.", (self.user / "core" /
                      "notes" / "SKILL.md").read_text())

    def test_delete_removes_only_the_user_copy(self):
        self._write_shared("notes", _DOC)
        manage_skill("patch", "notes", old_string="Say hello.", new_string="Changed.")
        deleted = manage_skill("delete", "notes")
        self.assertEqual(deleted["deleted"], "user")
        restored = read_skill("notes")
        self.assertEqual(restored["origin"], "shared")
        self.assertIn("Say hello.", restored["content"])
        shared_only = manage_skill("delete", "notes")
        self.assertIn("error", shared_only)

    def test_linked_file_and_path_escape(self):
        self._write_shared("notes", _DOC)
        written = manage_skill(
            "write_file", "notes", file_path="references/extra.md", file_content="more",
        )
        self.assertNotIn("error", written)
        viewed = read_skill("notes", "references/extra.md")
        self.assertEqual(viewed["content"], "more")
        self.assertEqual(read_skill("notes")["linked_files"], ["references/extra.md"])
        escaped = read_skill("notes", "references/../../secrets.txt")
        self.assertIn("error", escaped)

    def test_tools_return_json(self):
        self._write_shared("notes", _DOC)
        listed = json.loads(call_tool("skills_list", {}))
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["skills"][0]["origin"], "shared")
        missing = json.loads(call_tool("skill_view", {"name": "missing"}))
        self.assertIn("error", missing)

    def test_skill_manage_tool_accepts_scope(self):
        created = json.loads(call_tool(
            "skill_manage",
            {"action": "create", "name": "local", "content": _DOC.format(name="local"),
             "scope": "session"},
            {"session_id": "one"},
        ))
        self.assertEqual(created["origin"], "session")
        self.assertTrue((self.sessions / "one" / "local" / "SKILL.md").is_file())
        promoted = json.loads(call_tool(
            "skill_manage",
            {"action": "promote", "name": "local"},
            {"session_id": "one"},
        ))
        self.assertEqual(promoted["origin"], "user")
        self.assertTrue((self.user / "local" / "SKILL.md").is_file())
        self.assertFalse((self.sessions / "one" / "local").exists())

    def test_shared_symlink_is_visible_in_every_session(self):
        real = Path(self._dir.name) / "real" / "zhohov"
        real.mkdir(parents=True)
        (real / "SKILL.md").write_text(_DOC.format(name="zhohov"), encoding="utf-8")
        (self.shared / "zhohov").symlink_to(real, target_is_directory=True)
        listed = list_skills(session_id="other")
        self.assertEqual([row["name"] for row in listed], ["zhohov"])
        self.assertEqual(listed[0]["origin"], "shared")

    def test_session_skill_stays_in_that_session(self):
        session_root = Path(self._dir.name) / "sessions"
        patcher = patch("agent.skills.SESSION_SKILLS", session_root)
        patcher.start()
        self.addCleanup(patcher.stop)
        dest = session_root / "zhohov" / "zhohov" / "references"
        dest.mkdir(parents=True)
        (dest.parent / "SKILL.md").write_text(
            "---\nname: zhohov\ndescription: >-\n  Find references, then edit.\n---\n\n# zhohov\n",
            encoding="utf-8",
        )
        (dest / "discovery.md").write_text("search first", encoding="utf-8")
        self.assertEqual(list_skills(), [])
        self.assertEqual(list_skills(session_id="other"), [])
        listed = list_skills(session_id="zhohov")
        self.assertEqual(listed[0]["name"], "zhohov")
        self.assertEqual(listed[0]["origin"], "session")
        self.assertIn("Find references", listed[0]["description"])
        viewed = json.loads(call_tool(
            "skill_view",
            {"name": "zhohov", "file_path": "references/discovery.md"},
            {"session_id": "zhohov"},
        ))
        self.assertEqual(viewed["content"], "search first")
        hidden = json.loads(
            call_tool("skill_view", {"name": "zhohov"}, {"session_id": "other"}))
        self.assertIn("error", hidden)

    def test_create_session_skill_stays_in_that_session(self):
        created = manage_skill(
            "create", "local", content=_DOC.format(name="local"),
            scope="session", session_id="one",
        )
        self.assertNotIn("error", created)
        self.assertEqual(created["origin"], "session")
        self.assertTrue((self.sessions / "one" / "local" / "SKILL.md").exists())
        self.assertEqual([row["name"]
                         for row in list_skills(session_id="one")], ["local"])
        self.assertEqual(list_skills(session_id="two"), [])

    def test_create_session_skill_can_override_user(self):
        manage_skill("create", "global", content=_DOC.format(name="global"))
        created = manage_skill(
            "create", "global",
            content=_DOC.format(name="global").replace("Say hello.", "Say session."),
            scope="session", session_id="one",
        )
        self.assertNotIn("error", created)
        self.assertEqual(created["origin"], "session")
        self.assertEqual(list_skills(session_id="one")[0]["origin"], "session")
        self.assertEqual(list_skills(session_id="two")[0]["origin"], "user")
        self.assertIn("Say session.", read_skill("global", session_id="one")["content"])
        self.assertIn("Say hello.", read_skill("global", session_id="two")["content"])

    def test_promote_session_skill_to_user(self):
        manage_skill(
            "create", "local", content=_DOC.format(name="local"),
            scope="session", session_id="one",
        )
        promoted = manage_skill("promote", "local", session_id="one")
        self.assertNotIn("error", promoted)
        self.assertEqual(promoted["origin"], "user")
        self.assertFalse((self.sessions / "one" / "local").exists())
        self.assertTrue((self.user / "local" / "SKILL.md").exists())
        self.assertEqual([row["name"]
                         for row in list_skills(session_id="two")], ["local"])
        self.assertEqual(list_skills(session_id="one")[0]["origin"], "user")

    def test_promote_conflict_needs_replace(self):
        manage_skill(
            "create", "local", content=_DOC.format(name="local"),
            scope="session", session_id="one",
        )
        manage_skill(
            "create", "local",
            content=_DOC.format(name="local").replace("Say hello.", "Say bye."),
        )
        conflict = manage_skill("promote", "local", session_id="one")
        self.assertIn("error", conflict)
        replaced = manage_skill("promote", "local", session_id="one", replace=True)
        self.assertNotIn("error", replaced)
        self.assertIn("Say hello.", read_skill("local")["content"])
        self.assertFalse((self.sessions / "one" / "local").exists())

    def test_patch_session_scope_keeps_user_copy_separate(self):
        manage_skill("create", "global", content=_DOC.format(name="global"))
        patched = manage_skill(
            "patch", "global", old_string="Say hello.", new_string="Say session.",
            scope="session", session_id="one",
        )
        self.assertNotIn("error", patched)
        self.assertEqual(patched["origin"], "session")
        self.assertIn("Say session.", read_skill("global", session_id="one")["content"])
        self.assertIn("Say hello.", read_skill("global", session_id="two")["content"])
        self.assertIn("Say hello.", (self.user / "global" / "SKILL.md").read_text())

    def test_delete_session_copy_keeps_user_copy(self):
        manage_skill("create", "global", content=_DOC.format(name="global"))
        manage_skill(
            "patch", "global", old_string="Say hello.", new_string="Say session.",
            scope="session", session_id="one",
        )
        deleted = manage_skill("delete", "global", scope="session", session_id="one")
        self.assertEqual(deleted["deleted"], "session")
        self.assertFalse((self.sessions / "one" / "global").exists())
        self.assertTrue((self.user / "global" / "SKILL.md").exists())
        self.assertIn("Say hello.", read_skill("global", session_id="one")["content"])

    def test_user_skill_is_visible_in_other_sessions(self):
        manage_skill("create", "global", content=_DOC.format(name="global"))
        self.assertEqual([row["name"]
                         for row in list_skills(session_id="one")], ["global"])
        self.assertEqual([row["name"]
                         for row in list_skills(session_id="two")], ["global"])

    def test_prompt_lists_installed_skills(self):
        self._write_shared("notes", _DOC, category="core")
        text = build_prompt()
        self.assertIn("notes", text)
        self.assertIn("[shared]", text)
        self.assertIn("skill_view", text)
        self.assertIn("scope=session", text)
        self.assertIn("promote", text)
