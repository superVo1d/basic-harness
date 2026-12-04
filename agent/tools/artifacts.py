"""Tool for delivering a completed workspace file."""

from agent import artifacts
from agent.registry import tool

PUBLISH_ARTIFACT_SCHEMA = {
    "type": "function",
    "name": "publish_artifact",
    "description": (
        "Publish a snapshot of a finished workspace file for the user to download. "
        "Share only the returned download_url in your final answer. "
        "Do not paste local_path or an /api/v1/ path."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path relative to the workspace."},
        },
        "required": ["path"],
    },
}


@tool(name="publish_artifact", schema=PUBLISH_ARTIFACT_SCHEMA)
def publish_artifact(path: str, ctx: dict) -> dict:
    session_id = (ctx or {}).get("session_id")
    if not session_id:
        return {"error": "Publication requires a session"}
    try:
        return artifacts.publish(
            session_id, path, user_id=ctx.get("user_id"), cancel=ctx.get("cancel")
        )
    except OSError as exc:
        return {"error": f"Artifact publication failed: {exc.strerror}"}
    except ValueError as exc:
        return {"error": str(exc)}
