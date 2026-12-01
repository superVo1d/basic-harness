"""Deliver skill changes inside the running turn.

The system prompt carries the skill index for the whole turn. When a skill is
created, edited, promoted or deleted by a tool call, the model would otherwise
keep routing on the stale index until the next turn. This module compares the
index the turn started with against the index on disk and renders a short note
that is appended to the live conversation only. The next turn rebuilds the
system prompt from current sources, so the note is not persisted.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

NOTE_PREFIX = (
    "[System: the skills available in this conversation changed after the "
    "system prompt was built."
)
ADDED_HEAD = "Now available (load with skill_view(name) when relevant):"
REMOVED_HEAD = "No longer available:"


def snapshot(session_id: str | None,
             user_id: str | None = None) -> dict[str, dict]:
    """The current skill index as ``{name: row}``."""
    try:
        from agent.skills import list_skills

        return {
            row["name"]: row
            for row in list_skills(session_id=session_id, user_id=user_id)
        }
    except Exception:
        logger.debug("skills delta: index unavailable", exc_info=True)
        return {}


def render(added: dict[str, dict], removed: set[str]) -> str:
    parts = [NOTE_PREFIX]
    if added:
        parts.append(ADDED_HEAD)
        for name in sorted(added):
            row = added[name]
            where = f" ({row['category']})" if row.get("category") else ""
            parts.append(f"- {name}{where} [{row['origin']}]: {row['description']}")
    if removed:
        parts.append(f"{REMOVED_HEAD} {', '.join(sorted(removed))}")
    return "\n".join(parts) + "]"


def note(session_id: str | None, baseline: dict[str, dict],
         user_id: str | None = None) -> tuple[str | None, dict[str, dict]]:
    """Return ``(note, current_snapshot)``; note is None when nothing changed."""
    current = snapshot(session_id, user_id)
    added = {name: row for name, row in current.items() if name not in baseline}
    removed = set(baseline) - set(current)
    if not added and not removed:
        return None, current
    return render(added, removed), current
