import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_questions


class TestRunQuestions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.q_file = self.root / "qs.jsonl"
        self.q_file.write_text(
            '{"id": "q1", "question": "Q1?", "type": "factual", "reference_answer": "A1"}\n'
            '{"id": "q2", "question": "Q2?"}\n',
            encoding="utf-8",
        )
        self.results_dir = self.root / "results"
        self.env_patch = mock.patch.dict(
            os.environ,
            {
                "EMBED_MODEL": "BAAI/bge-m3",
                "LLM_MODEL": "gemini-3.5-flash-lite",
                "LLM_THINKING_LEVEL": "",
            },
            clear=False,
        )
        self.env_patch.start()

    def tearDown(self):
        self.env_patch.stop()
        self.tmp.cleanup()

    def _fake_sys(self, sys_name: str, fail_on: set[tuple[str, str]] | None = None):
        fail_set = fail_on or set()
        calls = []

        def _fn(question: str, **cfg):
            calls.append((sys_name, question, cfg))
            if (sys_name, question) in fail_set:
                return {
                    "system": sys_name,
                    "question": question,
                    "answer": "",
                    "cited_ids": [],
                    "invalid_citations": [],
                    "abstained": False,
                    "evidence": [],
                    "top_score": None,
                    "latency_s": 0.01,
                    "cache_hit": None,
                    "model": "gemini-3.5-flash-lite",
                    "error": "simulated failure",
                }
            return {
                "system": sys_name,
                "question": question,
                "answer": f"ans:{sys_name}:{question}",
                "cited_ids": ["DOC_0001_C001"] if sys_name == "S2" else [],
                "invalid_citations": [],
                "abstained": False,
                "evidence": [],
                "top_score": 0.8 if sys_name == "S2" else None,
                "latency_s": 0.01,
                "cache_hit": None,
                "model": "gemini-3.5-flash-lite",
                "error": None,
            }

        return _fn, calls

    def test_out_path_resume_retry_errors_and_metadata(self):
        out_path = self.root / "custom_dir" / "run_custom.jsonl"
        s1_fn, s1_calls = self._fake_sys("S1")
        s2_fn, s2_calls = self._fake_sys("S2", fail_on={("S2", "Q2?")})

        summary1 = run_questions.run_batch(
            file_path=self.q_file,
            systems_list=["S1", "S2"],
            top_k=5,
            out_path=out_path,
            results_dir=self.results_dir,
            systems_map={"S1": s1_fn, "S2": s2_fn},
        )
        self.assertTrue(out_path.exists())
        self.assertEqual(summary1["newly_answered"], 3)
        self.assertEqual(summary1["errored"], 1)

        rows1 = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(rows1), 4)
        self.assertEqual(rows1[0]["question_id"], "q1")
        self.assertEqual(rows1[0]["type"], "factual")
        self.assertEqual(rows1[0]["reference_answer"], "A1")
        self.assertEqual(
            rows1[0]["config"],
            {
                "system": "S1",
                "top_k": 5,
                "embed_model": "BAAI/bge-m3",
                "llm_model": "gemini-3.5-flash-lite",
                "thinking_level": "",
            },
        )

        # Resume: skips the 3 completed (error==None) pairs and retries only ("q2", "S2")
        s1_fn2, s1_calls2 = self._fake_sys("S1")
        s2_fn2, s2_calls2 = self._fake_sys("S2")
        summary2 = run_questions.run_batch(
            file_path=self.q_file,
            systems_list=["S1", "S2"],
            top_k=5,
            out_path=out_path,
            results_dir=self.results_dir,
            systems_map={"S1": s1_fn2, "S2": s2_fn2},
        )
        self.assertEqual(summary2["skipped"], 3)
        self.assertEqual(summary2["newly_answered"], 1)
        self.assertEqual(summary2["errored"], 0)
        self.assertEqual(len(s1_calls2), 0)
        self.assertEqual([(c[0], c[1]) for c in s2_calls2], [("S2", "Q2?")])

    def test_config_guard_and_resume_latest_file(self):
        self.results_dir.mkdir(parents=True, exist_ok=True)
        older = self.results_dir / "run_20260101_000001.jsonl"
        newer = self.results_dir / "run_20260101_000002.jsonl"
        older.write_text("", encoding="utf-8")
        newer.write_text(
            json.dumps({
                "question_id": "q1",
                "system": "S1",
                "error": None,
                "config": {
                    "system": "S1",
                    "top_k": 5,
                    "embed_model": "BAAI/bge-m3",
                    "llm_model": "gemini-3.5-flash-lite",
                    "thinking_level": "",
                },
            }) + "\n",
            encoding="utf-8",
        )
        os.utime(older, (time.time() - 100, time.time() - 100))
        os.utime(newer, (time.time(), time.time()))

        s1_fn, s1_calls = self._fake_sys("S1")

        # Config mismatch must raise unless allow_config_change=True
        with self.assertRaises(RuntimeError) as ctx:
            run_questions.run_batch(
                file_path=self.q_file,
                systems_list=["S1"],
                top_k=3,
                resume=True,
                results_dir=self.results_dir,
                systems_map={"S1": s1_fn},
            )
        self.assertIn("top_k", str(ctx.exception))

        # --resume picks newer and runs remaining q2
        summary = run_questions.run_batch(
            file_path=self.q_file,
            systems_list=["S1"],
            top_k=5,
            resume=True,
            results_dir=self.results_dir,
            systems_map={"S1": s1_fn},
        )
        self.assertEqual(summary["out_path"], newer)
        self.assertEqual(summary["skipped"], 1)
        self.assertEqual(summary["newly_answered"], 1)
        self.assertEqual([(c[0], c[1]) for c in s1_calls], [("S1", "Q2?")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
