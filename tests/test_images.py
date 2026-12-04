"""Workspace image crop, and MCP calls that send those bytes instead of a path."""

from __future__ import annotations

import base64
import json
import shutil
import unittest

from PIL import Image

import agent.tools  # noqa: F401
from agent.mcp import adapt_workspace_image, present_workspace_images
from agent.registry import call_tool
from agent.workspace import workspace_path


_SCHEMA = {
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "file_path": {"type": "string"},
            "image_url": {"type": "string"},
            "image_base64": {"type": "string"},
            "filename": {"type": "string"},
        },
    }
}


class ImageCropTests(unittest.TestCase):
    def setUp(self):
        self.session_id = f"crop{id(self):x}"[-12:]
        root = workspace_path(self.session_id)
        self.root = root
        refs = root / "refs"
        refs.mkdir(parents=True)
        image = Image.new("RGB", (100, 80), (10, 20, 30))
        image.paste((200, 10, 10), (40, 20, 70, 50))
        image.save(refs / "shot.jpg", format="JPEG")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_crop_writes_the_fraction_of_the_frame(self):
        raw = call_tool(
            "image_crop",
            {"path": "refs/shot.jpg", "left": 0.4,
                "top": 0.25, "right": 0.7, "bottom": 0.625},
            {"session_id": self.session_id},
        )
        result = json.loads(raw)
        self.assertEqual(result["path"], "refs/shot_crop.jpg")
        self.assertEqual((result["width"], result["height"]), (30, 30))
        with Image.open(self.root / "refs" / "shot_crop.jpg") as cropped:
            self.assertEqual(cropped.size, (30, 30))

    def test_out_path_and_empty_box(self):
        saved = json.loads(call_tool(
            "image_crop",
            {
                "path": "refs/shot.jpg",
                "left": 0, "top": 0, "right": 1, "bottom": 0.5,
                "out": "refs/half.png",
            },
            {"session_id": self.session_id},
        ))
        self.assertEqual(saved["path"], "refs/half.png")
        self.assertEqual(saved["height"], 40)
        rejected = json.loads(call_tool(
            "image_crop",
            {"path": "refs/shot.jpg", "left": 0.8, "top": 0.2, "right": 0.2, "bottom": 0.4},
            {"session_id": self.session_id},
        ))
        self.assertEqual(rejected["error"], "box is empty")
        escaped = json.loads(call_tool(
            "image_crop",
            {"path": "../shot.jpg", "left": 0, "top": 0, "right": 1, "bottom": 1},
            {"session_id": self.session_id},
        ))
        self.assertEqual(escaped["error"], "invalid path")


class WorkspaceImageArgsTests(unittest.TestCase):
    def setUp(self):
        self.session_id = f"img{id(self):x}"[-12:]
        root = workspace_path(self.session_id)
        self.root = root
        Image.new("RGB", (4, 4), (1, 2, 3)).save(root / "face.jpg", format="JPEG")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_workspace_file_becomes_base64(self):
        args, error = adapt_workspace_image(
            self.session_id, _SCHEMA, {"query": "баста", "file_path": "face.jpg"},
        )
        self.assertIsNone(error)
        self.assertNotIn("file_path", args)
        self.assertEqual(args["query"], "баста")
        self.assertEqual(args["filename"], "face.jpg")
        data = base64.b64decode(args["image_base64"])
        self.assertEqual(data, (self.root / "face.jpg").read_bytes())

    def test_url_moves_to_image_url_and_server_path_stays(self):
        url_args, error = adapt_workspace_image(
            self.session_id, _SCHEMA, {"file_path": "https://cdn.example/a.jpg"},
        )
        self.assertIsNone(error)
        self.assertEqual(url_args["image_url"], "https://cdn.example/a.jpg")
        self.assertNotIn("file_path", url_args)
        kept, error = adapt_workspace_image(
            self.session_id, _SCHEMA, {"file_path": "/root/basta.jpg"},
        )
        self.assertIsNone(error)
        self.assertEqual(kept["file_path"], "/root/basta.jpg")

    def test_schema_without_base64_is_unchanged(self):
        schema = {"inputSchema": {"properties": {"file_path": {"type": "string"}}}}
        args, error = adapt_workspace_image(
            self.session_id, schema, {"file_path": "face.jpg"},
        )
        self.assertIsNone(error)
        self.assertEqual(args["file_path"], "face.jpg")

    def test_workspace_paths_in_a_list_become_images(self):
        schema = {
            "inputSchema": {
                "properties": {
                    "file_paths": {"type": "array"},
                    "images": {
                        "type": "array",
                        "items": {
                            "properties": {
                                "image_base64": {"type": "string"},
                                "filename": {"type": "string"},
                            }
                        },
                    },
                }
            }
        }
        args, error = adapt_workspace_image(
            self.session_id,
            schema,
            {"file_paths": ["face.jpg", "/root/keep.png"], "task_id": 45},
        )
        self.assertIsNone(error)
        self.assertEqual(args["task_id"], 45)
        self.assertEqual(args["file_paths"], ["/root/keep.png"])
        self.assertEqual(len(args["images"]), 1)
        self.assertEqual(args["images"][0]["filename"], "face.jpg")
        data = base64.b64decode(args["images"][0]["image_base64"])
        self.assertEqual(data, (self.root / "face.jpg").read_bytes())

    def test_pasted_base64_is_refused(self):
        _args, error = adapt_workspace_image(
            self.session_id, _SCHEMA, {"image_base64": "aaaa", "file_path": "face.jpg"},
        )
        self.assertIn("file_path", error)
        listed, listed_error = adapt_workspace_image(
            self.session_id,
            {
                "inputSchema": {
                    "properties": {
                        "file_paths": {"type": "array"},
                        "images": {
                            "type": "array",
                            "items": {"properties": {"image_base64": {"type": "string"}}},
                        },
                    }
                }
            },
            {"images": [{"image_base64": "aaaa", "filename": "a.png"}]},
        )
        self.assertIn("file_paths", listed_error)
        self.assertIsNotNone(listed)


class PresentedImageSchemaTests(unittest.TestCase):
    def test_model_sees_a_workspace_path_instead_of_bytes(self):
        original = {
            "type": "object",
            "properties": {
                "file_paths": {
                    "type": "array",
                    "description": "Paths on this MCP server's disk only.",
                },
                "images": {
                    "type": "array",
                    "items": {
                        "properties": {
                            "image_base64": {"type": "string"},
                            "filename": {"type": "string"},
                        },
                        "required": ["image_base64"],
                    },
                },
            },
        }
        description = (
            "Add reference images. "
            "A client workspace file is not on that disk: send it in images as image_base64. "
            "urls go to add-by-url."
        )
        text, shown = present_workspace_images(description, original)
        self.assertIn("image_base64", original["properties"]["images"]["items"]["properties"])
        self.assertNotIn("images", shown["properties"])
        self.assertNotIn("image_base64", json.dumps(shown))
        self.assertIn("attachments/shot.png", shown["properties"]["file_paths"]["description"])
        self.assertIn("file_paths", text)
        self.assertNotIn("send it in images as image_base64", text)
        self.assertIn("Do not put image_base64", text)


class TodoSessionTests(unittest.TestCase):
    def test_lists_stay_on_their_session(self):
        import json as jsonlib
        from agent.tools.todo import todo_list
        one = jsonlib.loads(todo_list(
            [{"id": "a", "content": "first", "status": "pending"}],
            ctx={"session_id": "todo-a"},
        ))
        other = jsonlib.loads(todo_list(ctx={"session_id": "todo-b"}))
        self.assertEqual([item["id"] for item in one["todos"]], ["a"])
        self.assertEqual(other["todos"], [])


if __name__ == "__main__":
    unittest.main()
