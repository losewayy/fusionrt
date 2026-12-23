"""Offline task scoring, independent of performance baselines and model execution."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts import check_json_task as task


class JsonTaskTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.request, self.expected = root / "request.json", root / "expected.json"
        self.request.write_bytes(b'{"prompt":"list items"}')
        self.answer = [{"id": 1, "ok": True}, {"id": 2, "data": [{"label": "x ] } y"}]}]
        self.expected.write_text(json.dumps(self.answer), encoding="utf-8")
        self.reply_path = root / "items.reply.json"
        self.choice = dict(text=json.dumps(self.answer, indent=2), finish_reason="stop")
        self.reply = dict(choices=[self.choice], id="cmpl-100-3", created=100,
                          usage=dict(completion_tokens=25, prompt_tokens=10))
        self.row = dict(name="items", id=3, phase="completed", status="completed",
                        body_sha256=hashlib.sha256(self.request.read_bytes()).hexdigest(),
                        generated_tokens=25, prompt_tokens=10, wall_ms=500)
        self.run = dict(run_id="first", rows=[self.row])

    def audit(self):
        self.reply_path.write_text(json.dumps(self.reply), encoding="utf-8")
        self.reply_path.with_name("evidence.json").write_text(json.dumps(self.run), encoding="utf-8")
        return task.check(self.request, self.expected, [self.reply_path])["samples"][0]

    def test_only_complete_answer_has_completion_time(self):
        self.choice["text"] = self.choice["text"].replace("x ]", r"\u0078 ]")
        score = self.audit()
        self.assertEqual(score["status"], "complete")
        self.assertEqual(score["completion_ms"], 500)
        self.assertEqual(score["prefix_objects_per_wall_s"], 4)
        self.choice["finish_reason"] = self.row["status"] = "length"
        self.assertEqual(self.audit()["status"], "truncated")
        self.assertIsNone(self.audit()["completion_ms"])

    def test_partial_object_is_not_work(self):
        self.choice["text"] = '[{"id":1,"ok":true},{"id":2,"data":[{"label":"x ] }'
        self.assertEqual(self.audit()["status"], "invalid")
        self.choice["finish_reason"] = self.row["status"] = "length"
        score = self.audit()
        self.assertEqual(score["status"], "truncated")
        self.assertEqual(score["valid_prefix_objects"], 1)
        self.assertEqual(score["prefix_objects_per_wall_s"], 2)
        self.assertIsNone(score["completion_ms"])

    def test_invalid_content_does_not_resync(self):
        for text, count in [
            ('[{"id":true,"ok":true},{"id":2}]', 0),
            ('[{"ok":true,"id":1}]', 0),
            ('[{"id":1,"id":1,"ok":true}]', 0),
            ('[{"id":1,"ok":true}]', 1),
            ('[{"id":1,"ok":true},bad', 1),
            (json.dumps(self.answer).replace("x ] } y", "x]}y"), 1),
            (json.dumps(self.answer) + " trailing", 2),
            ("<think>...</think>", 0),
            ("", 0),
        ]:
            with self.subTest(text=text):
                self.choice["text"] = text
                score = self.audit()
                self.assertEqual((score["status"], score["valid_prefix_objects"]), ("invalid", count))
                self.assertIsNone(score["completion_ms"])

    def test_malformed_or_unmatched_evidence(self):
        for field, value in [("wall_ms", True), ("wall_ms", 0), ("wall_ms", float("nan")),
                             ("id", 4), ("body_sha256", "0" * 64), ("status", "length"),
                             ("phase", "failed"), ("generated_tokens", 26), ("prompt_tokens", 11)]:
            with self.subTest(field=field):
                self.run["rows"] = [{**self.row, field: value}]
                with self.assertRaises(ValueError):
                    self.audit()
        self.run["rows"] = [self.row, self.row]
        with self.assertRaises(ValueError):
            self.audit()

    def test_invalid_oracle(self):
        for text in ["[]", "[1]", '[{"a":1,"a":1}]', '[{"a":NaN}]']:
            with self.subTest(text=text):
                self.expected.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.audit()

    def test_wrong_reply_or_repeated_run(self):
        self.reply["fusionrt_diagnostics"] = dict(spec_proposed=20)
        self.row["spec_proposed"] = 19
        with self.assertRaises(ValueError):
            self.audit()
        self.row["spec_proposed"] = 20
        self.row["reply_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.audit()
        del self.row["reply_sha256"]
        self.audit()
        with self.assertRaises(ValueError):
            task.check(self.request, self.expected, [self.reply_path, self.reply_path])
