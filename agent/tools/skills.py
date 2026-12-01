"""Skill tools: list, view, and manage shared, user, and session skills."""

from __future__ import annotations

import json

from agent.registry import tool
from agent.skills import manage_skill, read_skill, list_skills


def _dump(payload: dict | list) -> str:
    return json.dumps(payload, ensure_ascii=False)


SKILLS_LIST_SCHEMA = {
    "type": "function",
    "name": "skills_list",
    "description": (
        "List skills by name and description. Shared skills ship with the agent; "
        "user skills persist across sessions and override a shared skill of the same name; "
        "session skills are visible only in the current session. Use skill_view to load one."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "description": "Optional category filter, for example 'devops'.",
            },
        },
        "required": [],
    },
}


SKILL_VIEW_SCHEMA = {
    "type": "function",
    "name": "skill_view",
    "description": (
        "Load a skill's SKILL.md, or one linked file under references/, templates/, "
        "scripts/, or assets/. Call skills_list first if you do not know the name."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Skill name from skills_list."},
            "file_path": {
                "type": "string",
                "description": "Optional path inside the skill, such as references/api.md. Omit for SKILL.md.",
            },
        },
        "required": ["name"],
    },
}


SKILL_MANAGE_SCHEMA = {
    "type": "function",
    "name": "skill_manage",
    "description": (
        "Create or update a skill. Actions: create (full SKILL.md with name and "
        "description frontmatter), promote (move a session skill to the user tier so every "
        "session sees it), patch (old_string/new_string, or content to replace SKILL.md), "
        "write_file and remove_file (a file under references/, templates/, scripts/, or assets/), "
        "delete (the copy in the chosen scope). Patching a shared skill writes a user copy and "
        "leaves the shared skill in place."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["create", "promote", "patch", "write_file", "remove_file", "delete"],
            },
            "name": {"type": "string", "description": "Lowercase skill name, hyphens or underscores."},
            "content": {
                "type": "string",
                "description": "Full SKILL.md for create, or a full replacement for patch.",
            },
            "category": {"type": "string", "description": "Optional category directory for create."},
            "scope": {
                "type": "string",
                "enum": ["user", "session"],
                "description": (
                    "Where to write. user (default) persists across sessions; session is visible "
                    "only in the current session. For patch, omit to edit the skill in place."
                ),
            },
            "replace": {
                "type": "boolean",
                "description": "For promote: replace an existing user skill with the same name.",
            },
            "file_path": {
                "type": "string",
                "description": "Supporting file relative to the skill, for example references/notes.md.",
            },
            "file_content": {"type": "string", "description": "Full text for write_file."},
            "old_string": {"type": "string", "description": "Exact text to replace for patch."},
            "new_string": {"type": "string", "description": "Replacement for patch. Empty string deletes the match."},
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence. Otherwise old_string must be unique.",
            },
        },
        "required": ["action", "name"],
    },
}


def _session_id(ctx: dict | None) -> str | None:
    return (ctx or {}).get("session_id")


def _user_id(ctx: dict | None) -> str | None:
    return (ctx or {}).get("user_id")


@tool(name="skills_list", schema=SKILLS_LIST_SCHEMA)
def skills_list(category: str = "", ctx: dict | None = None) -> str:
    """List skill names and descriptions."""
    rows = list_skills(category, session_id=_session_id(ctx), user_id=_user_id(ctx))
    return _dump({"skills": rows, "count": len(rows)})


@tool(name="skill_view", schema=SKILL_VIEW_SCHEMA)
def skill_view(name: str, file_path: str = "", ctx: dict | None = None) -> str:
    """Load one skill, or one of its linked files."""
    return _dump(read_skill(name, file_path, session_id=_session_id(ctx),
                            user_id=_user_id(ctx)))


@tool(name="skill_manage", schema=SKILL_MANAGE_SCHEMA)
def skill_manage(action: str, name: str, content: str | None = None, category: str = "",
                 scope: str = "", replace: bool = False, file_path: str = "",
                 file_content: str | None = None, old_string: str | None = None,
                 new_string: str | None = None, replace_all: bool = False,
                 ctx: dict | None = None) -> str:
    """Create, update, promote, or delete a skill."""
    return _dump(manage_skill(
        action, name, content=content, category=category, scope=scope, replace=replace,
        file_path=file_path, file_content=file_content, old_string=old_string,
        new_string=new_string, replace_all=replace_all, session_id=_session_id(ctx),
        user_id=_user_id(ctx),
    ))
