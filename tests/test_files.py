"""Workspace file reads page by line and tell the caller where to continue."""

from __future__ import annotations

import json
import shutil
import unittest

import agent.tools  # noqa: F401
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from agent.registry import call_tool
from agent.tools.files import _MAX_READ_CHARS
from agent.workspace import workspace_path


class ReadFilePageTests(unittest.TestCase):
    def setUp(self):
        self.session_id = f"rd{id(self):x}"[-12:]
        self.root = workspace_path(self.session_id)
        (self.root / "notes.txt").write_text(
            "\n".join(f"line {n}" for n in range(1, 6)),
            encoding="utf-8",
        )

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_offset_returns_numbered_lines_and_the_next_page(self):
        first = json.loads(call_tool(
            "read_file",
            {"path": "notes.txt", "offset": 2, "limit": 2},
            {"session_id": self.session_id},
        ))
        self.assertEqual(first["content"], "2|line 2\n3|line 3")
        self.assertEqual(first["total_lines"], 5)
        self.assertEqual(first["next_offset"], 4)
        rest = json.loads(call_tool(
            "read_file",
            {"path": "notes.txt", "offset": first["next_offset"], "limit": 10},
            {"session_id": self.session_id},
        ))
        self.assertEqual(rest["content"], "4|line 4\n5|line 5")
        self.assertNotIn("next_offset", rest)

    def test_a_long_line_is_cut_and_the_next_line_stays(self):
        (self.root / "wide.txt").write_text(
            "x" * (_MAX_READ_CHARS + 50) + "\nsecond",
            encoding="utf-8",
        )
        page = json.loads(call_tool(
            "read_file",
            {"path": "wide.txt"},
            {"session_id": self.session_id},
        ))
        self.assertTrue(page["truncated"])
        self.assertIn("…[line truncated]", page["content"])
        self.assertIn("2|second", page["content"])
        self.assertNotIn("next_offset", page)
        self.assertLess(len(page["content"]), 4000)
        self.assertTrue(page["content"].startswith("1|"))


class ReadPdfTests(ReadFilePageTests):
    def setUp(self):
        super().setUp()
        writer = PdfWriter()
        page = writer.add_blank_page(width=200, height=200)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): writer._add_object(font),
            }),
        })
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 20 100 Td (Hello PDF) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
        writer.add_blank_page(width=200, height=200)
        with (self.root / "brief.pdf").open("wb") as handle:
            writer.write(handle)

    def test_reads_text_and_marks_pages_without_text(self):
        result = json.loads(call_tool(
            "read_file", {"path": "brief.pdf"},
            {"session_id": self.session_id},
        ))
        self.assertIn("Hello PDF", result["content"])
        self.assertIn("[PDF page 2]", result["content"])
        self.assertIn("may be scanned", result["content"])

    def test_rejects_broken_pdf_without_claiming_it_is_text(self):
        (self.root / "broken.pdf").write_bytes(b"%PDF-broken")
        result = json.loads(call_tool(
            "read_file", {"path": "broken.pdf"},
            {"session_id": self.session_id},
        ))
        self.assertIn("error", result)
