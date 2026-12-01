"""Skill documents. Shared skills ship with the agent; user skills override them.

A skill is a directory with SKILL.md (YAML frontmatter plus a markdown body)
and optional files under references/, templates/, scripts/, or assets/.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import shutil
import re
import uuid
from pathlib import Path

from agent.config import BASE_PATH


SHARED_ROOT = BASE_PATH / "skills"
# Legacy/file-mode roots. A signed-in user gets a private tree under data/users.
USER_ROOT = BASE_PATH / "data" / "skills"
SESSION_SKILLS = BASE_PATH / "data" / "session_skills"
USERS_ROOT = BASE_PATH / "data" / "users"


def _user_root(user_id: str | None = None) -> Path:
    if not user_id:
        return USER_ROOT
    return USERS_ROOT / _safe_id(user_id) / "skills"


def _session_skills_root(user_id: str | None = None) -> Path:
    if not user_id:
        return SESSION_SKILLS
    return USERS_ROOT / _safe_id(user_id) / "session_skills"


def _safe_id(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value or "") is None:
        raise ValueError("invalid user id")
    return value


_SUPPORT = frozenset({"references", "templates", "scripts", "assets"})
_SKIP = frozenset({"references", "templates", "scripts",
                  "assets", ".git", "__pycache__", ".trash"})
_SCOPES = frozenset({"user", "session"})
_NAME = r"^[a-z0-9][a-z0-9_-]{0,63}$"
_MAX_TEXT = 100_000
_MAX_DESC = 240


@dataclass
class Skill:
    name: str
    description: str
    category: str
    origin: str
    path: Path
    root: Path
    overrides_shared: bool = False


_selection: ContextVar[tuple | None] = ContextVar("skill_selection", default=None)


@contextmanager
def selected_skills(profile, session_id, user_id):
    value = None
    if profile is not None:
        refs = frozenset((row["name"], row["origin"]) for row in profile["skills"])
        value = session_id, user_id, refs
    token = _selection.set(value)
    try:
        yield
    finally:
        _selection.reset(token)


def profile_catalog(user_id: str | None) -> list[dict]:
    """List both origins so the profile editor can select either explicitly."""
    return [
        _public(skill)
        for root, origin in ((SHARED_ROOT, "shared"), (_user_root(user_id), "user"))
        for skill in _disambiguate(_scan(root, origin))
    ]


def skills_guidance(session_id: str | None = None, user_id: str | None = None) -> str:
    """Short prompt block: where skills live, plus the current index."""
    lines = [
        "# Skills",
        "Shared skills ship with the agent. User skills are private to your account, persist across your sessions, and override a shared skill of the same name.",
        "A session skill is visible only in that session and overrides both; use it for experiments.",
        "Call skills_list for the index and skill_view before following a skill.",
        "skill_manage creates user skills by default. scope=session writes a session skill; action=promote moves a session skill to the user tier.",
    ]
    if _selection.get() is not None:
        lines = [
            "# Skills",
            "This session uses only the skills selected in its profile.",
            "Call skills_list for the index and skill_view before following a skill.",
        ]
    rows = list_skills(session_id=session_id, user_id=user_id)
    if rows:
        lines.append("Installed:")
        for row in rows[:40]:
            where = f" ({row['category']})" if row.get("category") else ""
            lines.append(
                f"- {row['name']}{where} [{row['origin']}]: {row['description']}")
        if len(rows) > 40:
            lines.append(f"- …and {len(rows) - 40} more; call skills_list.")
    return "\n".join(lines)


def list_skills(category: str = "", session_id: str | None = None,
                user_id: str | None = None) -> list[dict]:
    rows = [_public(skill) for skill in _catalog(session_id, user_id)]
    if category:
        rows = [row for row in rows if row["category"] == category]
    return rows


def find_skill(name: str, session_id: str | None = None,
               user_id: str | None = None) -> Skill | None:
    key = (name or "").strip().strip("/")
    if not key:
        return None
    for skill in _catalog(session_id, user_id):
        if skill.name == key:
            return skill
    return None


def read_skill(name: str, file_path: str = "", session_id: str | None = None,
               user_id: str | None = None) -> dict:
    skill = find_skill(name, session_id, user_id)
    if skill is None:
        return {"error": f"unknown skill: {name}"}
    rel = (file_path or "").strip()
    if not rel:
        text = _read(skill.path)
        return {
            **_public(skill),
            "content": text,
            "linked_files": _linked(skill),
        }
    target = _support_file(skill.path.parent, rel)
    if target is None:
        return {"error": "invalid file_path"}
    if not target.is_file():
        return {"error": f"file not found: {rel}"}
    return {**_public(skill), "file": rel, "content": _read(target)}


def create_skill(name: str, content: str, category: str = "", scope: str = "user",
                 session_id: str | None = None, user_id: str | None = None) -> dict:
    err = _check_name(name)
    if err:
        return {"error": err}
    if category and _check_name(category):
        return {"error": "invalid category"}
    scope = (scope or "user").strip()
    if scope not in _SCOPES:
        return {"error": "scope must be user or session"}
    if scope == "session":
        root = _session_root(session_id, user_id)
        if root is None:
            return {"error": "session scope needs a valid session id"}
        existing = find_skill(name, session_id, user_id)
        if existing is not None and existing.origin == "session":
            return {"error": f"skill already exists: {name}"}
    else:
        # A user skill may deliberately override a shared skill; only another
        # user skill blocks the create.
        if _find_in_scope(name, "user", session_id, user_id) is not None:
            return {"error": f"skill already exists: {name}"}
        root = _user_root(user_id)
    err = _check_document(name, content)
    if err:
        return {"error": err}
    dest = _skill_dir(root, category, name)
    if dest.exists():
        return {"error": f"skill already exists: {name}"}
    dest.mkdir(parents=True)
    (dest / "SKILL.md").write_text(content, encoding="utf-8")
    skill = _find_in_scope(name, scope, session_id, user_id)
    path = _rel(skill) if skill else dest.relative_to(root).as_posix()
    return {"name": name, "origin": scope, "path": path}


def manage_skill(action: str, name: str, *, content: str | None = None,
                 category: str = "", file_path: str = "", file_content: str | None = None,
                 old_string: str | None = None, new_string: str | None = None,
                 replace_all: bool = False, scope: str = "", replace: bool = False,
                 session_id: str | None = None, user_id: str | None = None) -> dict:
    action = (action or "").strip()
    if action == "create":
        return create_skill(name, content or "", category, scope=scope or "user",
                            session_id=session_id, user_id=user_id)
    if action == "promote":
        return promote_skill(name, session_id, replace=replace, user_id=user_id)
    if action == "delete":
        return _delete(name, session_id, scope, user_id)
    if action == "patch":
        return _patch(name, content, file_path, old_string, new_string, replace_all,
                      session_id, scope, user_id)
    if action == "write_file":
        return _write_support(name, file_path, file_content, session_id, scope, user_id)
    if action == "remove_file":
        return _remove_support(name, file_path, session_id, scope, user_id)
    return {"error": "unknown action. Use create, promote, patch, write_file, remove_file, or delete"}


def promote_skill(name: str, session_id: str | None = None, replace: bool = False,
                  user_id: str | None = None) -> dict:
    """Move a session skill to the user tier so every session sees it."""
    skill = _find_in_scope(name, "session", session_id, user_id)
    if skill is None:
        return {"error": f"no session skill: {name}"}
    root = _user_root(user_id)
    dest = root / skill.path.parent.relative_to(skill.root)
    try:
        _copy_skill(skill.path.parent, dest, replace)
    except FileExistsError:
        return {"error": f"user skill already exists: {name}; pass replace=true"}
    _remove_skill_dir(skill.path.parent)
    return {
        "name": name,
        "origin": "user",
        "promoted_from": "session",
        "path": dest.relative_to(root).as_posix(),
    }


def _catalog(session_id: str | None = None, user_id: str | None = None) -> list[Skill]:
    shared = _disambiguate(_scan(SHARED_ROOT, "shared"))
    user = _disambiguate(_scan(_user_root(user_id), "user"))
    selection = _selection.get()
    if selection is not None and selection[:2] == (session_id, user_id):
        return [
            skill for skill in (*shared, *user)
            if (skill.name, skill.origin) in selection[2]
        ]
    merged: dict[str, Skill] = {skill.name: skill for skill in shared}
    for skill in user:
        skill.overrides_shared = skill.name in merged
        merged[skill.name] = skill
    root = _session_root(session_id, user_id)
    if root is not None:
        for skill in _disambiguate(_scan(root, "session")):
            skill.overrides_shared = skill.name in merged
            merged[skill.name] = skill
    return sorted(merged.values(), key=lambda skill: (skill.category, skill.name))


def _find_in_scope(name: str, scope: str, session_id: str | None = None,
                   user_id: str | None = None) -> Skill | None:
    key = (name or "").strip().strip("/")
    if not key:
        return None
    if scope == "session":
        root = _session_root(session_id, user_id)
        if root is None:
            return None
        skills = _disambiguate(_scan(root, "session"))
    elif scope == "user":
        skills = _disambiguate(_scan(_user_root(user_id), "user"))
    elif scope == "shared":
        skills = _disambiguate(_scan(SHARED_ROOT, "shared"))
    else:
        return None
    for skill in skills:
        if skill.name == key:
            return skill
    return None


def _session_root(session_id: str | None, user_id: str | None = None) -> Path | None:
    if not session_id or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id) is None:
        return None
    return _session_skills_root(user_id) / session_id


def _skill_files(root: Path) -> list[Path]:
    """SKILL.md under root. rglob does not enter a symlinked skill directory."""
    found = list(root.rglob("SKILL.md"))
    seen = {path.resolve() for path in found}
    for child in root.iterdir():
        if not child.is_symlink() or not child.is_dir():
            continue
        linked = [child / "SKILL.md"]
        linked.extend(child.rglob("SKILL.md"))
        for path in linked:
            if not path.is_file():
                continue
            key = path.resolve()
            if key in seen:
                continue
            seen.add(key)
            found.append(path)
    return found


def _scan(root: Path, origin: str) -> list[Skill]:
    if not root.is_dir():
        return []
    found = []
    for path in _skill_files(root):
        rel_parts = path.relative_to(root).parts[:-1]
        if any(part in _SKIP for part in rel_parts):
            continue
        text = _read(path, limit=4000)
        meta, body = _frontmatter(text)
        description = str(meta.get("description") or "").strip()
        if not description:
            description = next(
                (line.strip() for line in body.splitlines()
                 if line.strip() and not line.startswith("#")),
                "",
            )
        directory = path.parent.name
        name = str(meta.get("name") or directory).strip() or directory
        category = "/".join(rel_parts[:-1])
        found.append(Skill(
            name=name[:64],
            description=description[:_MAX_DESC],
            category=category,
            origin=origin,
            path=path,
            root=root,
        ))
    return found


def _disambiguate(skills: list[Skill]) -> list[Skill]:
    counts: dict[str, int] = {}
    for skill in skills:
        counts[skill.name] = counts.get(skill.name, 0) + 1
    for skill in skills:
        if counts[skill.name] > 1:
            skill.name = skill.path.parent.relative_to(skill.root).as_posix()
    return skills


def _public(skill: Skill) -> dict:
    return {
        "name": skill.name,
        "description": skill.description,
        "category": skill.category,
        "origin": skill.origin,
        "overrides_shared": skill.overrides_shared,
    }


def _frontmatter(text: str) -> tuple[dict, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    meta: dict[str, str] = {}
    index = 1
    while index < len(lines) and lines[index].strip() != "---":
        line = lines[index]
        if ":" in line and not line.startswith((" ", "\t")):
            key, _, value = line.partition(":")
            value = value.strip()
            if value[:1] in ("|", ">") and set(value[1:]) <= {"-", "+"}:
                block: list[str] = []
                index += 1
                while index < len(lines) and lines[index].startswith((" ", "\t")):
                    block.append(lines[index].strip())
                    index += 1
                joined = "\n".join(block) if value.startswith(
                    "|") else " ".join(part for part in block if part)
                meta[key.strip()] = joined.strip()
                continue
            meta[key.strip()] = value.strip("\"'")
        index += 1
    body = "\n".join(lines[index + 1:]) if index < len(lines) else ""
    return meta, body


def _check_name(name: str) -> str:
    if not name or re.fullmatch(_NAME, name) is None:
        return "name must be lowercase letters, digits, hyphens, or underscores (max 64)"
    return ""


def _check_document(name: str, content: str) -> str:
    if not content or not content.strip():
        return "content is required"
    if len(content) > _MAX_TEXT:
        return "SKILL.md is too large"
    if not content.startswith("---"):
        return "SKILL.md must start with YAML frontmatter (name and description)"
    meta, _body = _frontmatter(content)
    declared = str(meta.get("name") or "").strip()
    if declared and declared != name:
        return f"frontmatter name {declared!r} does not match {name!r}"
    if not str(meta.get("description") or "").strip():
        return "frontmatter description is required"
    return ""


def _user_skill_dir(category: str, name: str, user_id: str | None = None) -> Path:
    return _skill_dir(_user_root(user_id), category, name)


def _skill_dir(root: Path, category: str, name: str) -> Path:
    return root / category / name if category else root / name


def _result_origin(skill: Skill, scope: str = "") -> str:
    if scope:
        return scope
    return "session" if skill.origin == "session" else "user"


def _materialize(skill: Skill, scope: str = "", session_id: str | None = None,
                 user_id: str | None = None) -> Path:
    """Return the directory in the requested tier, copying the skill first."""
    target = (scope or "").strip()
    if target and target not in _SCOPES:
        raise ValueError("scope must be user or session")
    if not target:
        target = "session" if skill.origin == "session" else "user"
    if target == "session":
        root = _session_root(session_id, user_id)
        if root is None:
            raise ValueError("session scope needs a valid session id")
        if skill.origin == "session":
            return skill.path.parent
        dest = root / skill.path.parent.relative_to(skill.root)
        if not dest.exists():
            shutil.copytree(skill.path.parent, dest)
        return dest
    if skill.origin == "user":
        return skill.path.parent
    dest = _user_root(user_id) / skill.path.parent.relative_to(skill.root)
    if not dest.exists():
        shutil.copytree(skill.path.parent, dest)
    return dest


def _copy_skill(src: Path, dest: Path, replace: bool) -> None:
    if not dest.exists():
        shutil.copytree(src, dest)
        return
    if not replace:
        raise FileExistsError(dest)
    trash = dest.parent / ".trash"
    trash.mkdir(parents=True, exist_ok=True)
    backup = trash / f"{dest.name}-{uuid.uuid4().hex[:8]}"
    shutil.move(str(dest), str(backup))
    try:
        shutil.copytree(src, dest)
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        shutil.move(str(backup), str(dest))
        raise
    _remove_skill_dir(backup)


def _remove_skill_dir(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _patch(name: str, content: str | None, file_path: str, old_string: str | None,
           new_string: str | None, replace_all: bool, session_id: str | None = None,
           scope: str = "", user_id: str | None = None) -> dict:
    skill = find_skill(name, session_id, user_id)
    if skill is None:
        return {"error": f"unknown skill: {name}"}
    try:
        directory = _materialize(skill, scope, session_id, user_id)
    except ValueError as exc:
        return {"error": str(exc)}
    rel = (file_path or "").strip()
    if content is not None and not rel and old_string is None:
        err = _check_document(skill.path.parent.name, content)
        if err:
            return {"error": err}
        (directory / "SKILL.md").write_text(content, encoding="utf-8")
        return {"name": name, "origin": _result_origin(skill, scope), "updated": "SKILL.md"}
    if not old_string or new_string is None:
        return {"error": "patch needs old_string and new_string, or content to replace SKILL.md"}
    target = directory / "SKILL.md" if not rel else _support_file(directory, rel)
    if target is None:
        return {"error": "invalid file_path"}
    if not target.is_file():
        return {"error": f"file not found: {rel or 'SKILL.md'}"}
    text = target.read_text(encoding="utf-8")
    count = text.count(old_string)
    if count == 0:
        return {"error": "old_string not found"}
    if count > 1 and not replace_all:
        return {"error": f"old_string occurs {count} times; add context or set replace_all"}
    target.write_text(text.replace(old_string, new_string, -
                      1 if replace_all else 1), encoding="utf-8")
    return {"name": name, "origin": _result_origin(skill, scope), "updated": rel or "SKILL.md",
            "replaced": count if replace_all else 1}


def _write_support(name: str, file_path: str, file_content: str | None,
                   session_id: str | None = None, scope: str = "",
                   user_id: str | None = None) -> dict:
    skill = find_skill(name, session_id, user_id)
    if skill is None:
        return {"error": f"unknown skill: {name}"}
    if file_content is None:
        return {"error": "file_content is required"}
    if len(file_content) > _MAX_TEXT:
        return {"error": "file is too large"}
    try:
        directory = _materialize(skill, scope, session_id, user_id)
    except ValueError as exc:
        return {"error": str(exc)}
    target = _support_file(directory, file_path)
    if target is None:
        return {"error": "file_path must stay under references, templates, scripts, or assets"}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(file_content, encoding="utf-8")
    return {"name": name, "origin": _result_origin(skill, scope), "file": file_path}


def _remove_support(name: str, file_path: str, session_id: str | None = None,
                    scope: str = "", user_id: str | None = None) -> dict:
    skill = find_skill(name, session_id, user_id)
    if skill is None:
        return {"error": f"unknown skill: {name}"}
    try:
        directory = _materialize(skill, scope, session_id, user_id)
    except ValueError as exc:
        return {"error": str(exc)}
    target = _support_file(directory, file_path)
    if target is None:
        return {"error": "invalid file_path"}
    if not target.is_file():
        return {"error": f"file not found: {file_path}"}
    target.unlink()
    return {"name": name, "origin": _result_origin(skill, scope), "removed": file_path}


def _delete(name: str, session_id: str | None = None, scope: str = "",
            user_id: str | None = None) -> dict:
    if scope:
        if scope not in _SCOPES and scope != "shared":
            return {"error": "scope must be user, session, or shared"}
        skill = _find_in_scope(name, scope, session_id, user_id)
    else:
        skill = find_skill(name, session_id, user_id)
    if skill is None:
        return {"error": f"unknown skill: {name}"}
    if skill.origin == "shared":
        return {"error": "shared skills stay in place; write a user skill to override one"}
    _remove_skill_dir(skill.path.parent)
    return {"name": name, "deleted": skill.origin}


def _support_file(directory: Path, rel: str) -> Path | None:
    rel = (rel or "").strip().replace("\\", "/")
    if not rel or rel.startswith("/") or ".." in Path(rel).parts:
        return None
    parts = Path(rel).parts
    if not parts or parts[0] not in _SUPPORT:
        return None
    root = directory.resolve()
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        return None
    return target


def _linked(skill: Skill) -> list[str]:
    files = []
    root = skill.path.parent
    for folder in sorted(_SUPPORT):
        base = root / folder
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file():
                files.append(path.relative_to(root).as_posix())
    return files


def _read(path: Path, limit: int = _MAX_TEXT) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n…(truncated)"


def _rel(skill: Skill | None) -> str:
    if skill is None:
        return ""
    try:
        return skill.path.relative_to(skill.root).as_posix()
    except ValueError:
        return skill.path.name
