"""Crop an image that already lives in the session workspace."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from agent.registry import tool
from agent.tools.files import _IMAGE_EXT, _resolve
from agent.workspace import workspace_path


IMAGE_CROP_SCHEMA = {
    "type": "function",
    "name": "image_crop",
    "description": (
        "Crop an image in the session workspace and write a new file. "
        "left, top, right, and bottom are fractions of the source frame, each from 0 to 1. "
        "Ask vision_analyze for those fractions before cropping a face or an object."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Source image in the session workspace.",
            },
            "left": {"type": "number", "description": "Left edge as a fraction of the width."},
            "top": {"type": "number", "description": "Top edge as a fraction of the height."},
            "right": {"type": "number", "description": "Right edge as a fraction of the width."},
            "bottom": {"type": "number", "description": "Bottom edge as a fraction of the height."},
            "out": {
                "type": "string",
                "description": "Where to write the crop. Defaults to <name>_crop<ext> beside the source.",
            },
        },
        "required": ["path", "left", "top", "right", "bottom"],
    },
}

_FORMATS = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
    ".gif": "GIF",
}


def _fraction(value, name: str) -> float | str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return f"{name} must be a number"
    if number != number or number in (float("inf"), float("-inf")):
        return f"{name} must be between 0 and 1"
    if number < 0 or number > 1:
        return f"{name} must be between 0 and 1"
    return number


def _default_out(path: str) -> str:
    raw = Path(path)
    return str(raw.with_name(f"{raw.stem}_crop{raw.suffix.lower()}"))


def _save(image: Image.Image, target: Path) -> None:
    fmt = _FORMATS[target.suffix.lower()]
    frame = image
    if fmt == "JPEG" and frame.mode not in ("RGB", "L"):
        frame = frame.convert("RGB")
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.save(target, format=fmt)


@tool(name="image_crop", schema=IMAGE_CROP_SCHEMA)
def image_crop(
    ctx: dict,
    path: str,
    left: float,
    top: float,
    right: float,
    bottom: float,
    out: str = "",
) -> str:
    """Crop a workspace image by fractions of the frame."""
    session_id = (ctx or {}).get("session_id", "")
    source = _resolve(session_id, path)
    if source is None:
        return json.dumps({"error": "invalid path"}, ensure_ascii=False)
    destination = out.strip() if isinstance(out, str) else ""
    if not destination:
        destination = _default_out(path)
    if Path(destination).suffix.lower() not in _IMAGE_EXT:
        return json.dumps(
            {"error": "out must end in .png, .jpg, .jpeg, .webp, or .gif"},
            ensure_ascii=False,
        )
    target = _resolve(session_id, destination)
    if target is None:
        return json.dumps({"error": "invalid path"}, ensure_ascii=False)
    if target == source:
        return json.dumps({"error": "out must be a different file"}, ensure_ascii=False)
    edges = {}
    for name, value in (("left", left), ("top", top), ("right", right), ("bottom", bottom)):
        number = _fraction(value, name)
        if isinstance(number, str):
            return json.dumps({"error": number}, ensure_ascii=False)
        edges[name] = number
    if edges["right"] <= edges["left"] or edges["bottom"] <= edges["top"]:
        return json.dumps({"error": "box is empty"}, ensure_ascii=False)
    if not source.is_file():
        return json.dumps({"error": f"file not found: {path}"}, ensure_ascii=False)
    try:
        with Image.open(source) as image:
            image.load()
            width, height = image.size
            box = (
                int(edges["left"] * width),
                int(edges["top"] * height),
                int(edges["right"] * width),
                int(edges["bottom"] * height),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                return json.dumps({"error": "box is empty"}, ensure_ascii=False)
            cropped = image.crop(box)
            _save(cropped, target)
            saved_size = cropped.size
    except Exception as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)
    root = workspace_path(session_id).resolve()
    rel = target.resolve().relative_to(root).as_posix()
    return json.dumps(
        {"path": rel, "width": saved_size[0], "height": saved_size[1]},
        ensure_ascii=False,
    )
