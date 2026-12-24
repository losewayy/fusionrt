import json
from pathlib import Path
import tempfile
import unittest

from scripts.bench_pi_agent import fixture, judge


class PiTaskTest(unittest.TestCase):
    def test_history_is_reproducible(self):
        for rows in (6, 900, 3000):
            prompt, files, expected = fixture(rows)
            self.assertEqual(fixture(rows), (prompt, files, expected))
            self.assertEqual(prompt.count("APPROVED rc-42 "), 3)
            self.assertNotEqual(json.loads(files["routes.json"]), expected)

    def test_outcome_and_path_are_independent(self):
        _, files, expected = fixture(12)
        events = []
        for i, (name, path) in enumerate([("read", "release.txt"), ("read", "routes.json"),
                                          ("edit", "routes.json"), ("read", "routes.json")]):
            events.append(dict(type="tool_execution_start", toolName=name, toolCallId=str(i), args={"path": path}))
            events.append(dict(type="tool_execution_end", toolName=name, toolCallId=str(i), isError=False))
        events.append(dict(type="message_end", message=dict(role="assistant", stopReason="stop",
                           content=[dict(type="text", text="Updated auth, search and export.")])))
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            f = work / "routes.json"
            f.write_text(files["routes.json"])
            self.assertFalse(judge(events, work, expected)["file_ok"])
            f.write_text(json.dumps(expected))
            self.assertTrue(all(judge(events, work, expected).values()))
            self.assertFalse(judge(events[:-3], work, expected)["workflow_ok"])
            self.assertFalse(judge(events[:-1], work, expected)["answer_ok"])
            events[5]["isError"] = True
            self.assertFalse(judge(events, work, expected)["workflow_ok"])
            f.write_text('{"retry": 0, ' + json.dumps(expected)[1:])
            self.assertFalse(judge(events, work, expected)["file_ok"])
