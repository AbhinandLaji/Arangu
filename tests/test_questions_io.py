import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import questions_io


class TestQuestionsIO(unittest.TestCase):
    def test_jsonl_csv_txt_and_stable_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # JSONL
            jsonl_p = root / "q.jsonl"
            jsonl_p.write_text(
                '{"id": "q1", "question": "What is Kathakali?", "type": "factual", "reference_answer": "Dance-drama"}\n'
                '{"question": "What is Mizhavu?"}\n',
                encoding="utf-8",
            )
            q_jsonl = questions_io.load_questions(jsonl_p)
            self.assertEqual(len(q_jsonl), 2)
            self.assertEqual(q_jsonl[0]["id"], "q1")
            self.assertEqual(q_jsonl[0]["type"], "factual")
            self.assertEqual(q_jsonl[0]["reference_answer"], "Dance-drama")
            self.assertTrue(q_jsonl[1]["id"].startswith("q_"))

            # CSV
            csv_p = root / "q.csv"
            csv_p.write_text(
                "id,question,type,reference_answer\n"
                ",What is Mizhavu?,instrument,Copper drum\n"
                "q2,What is Koodiyattam?,artform,\n",
                encoding="utf-8",
            )
            q_csv = questions_io.load_questions(csv_p)
            self.assertEqual(len(q_csv), 2)
            self.assertEqual(q_csv[0]["id"], q_jsonl[1]["id"])  # same question -> same derived ID
            self.assertEqual(q_csv[1]["id"], "q2")
            self.assertNotIn("reference_answer", q_csv[1])

            # TXT reordering keeps identical derived IDs
            txt1 = root / "q1.txt"
            txt2 = root / "q2.txt"
            txt1.write_text("What is Kathakali?\nWhat is Mizhavu?\n", encoding="utf-8")
            txt2.write_text("What is Mizhavu?\nWhat is Kathakali?\n", encoding="utf-8")
            l1 = questions_io.load_questions(txt1)
            l2 = questions_io.load_questions(txt2)
            self.assertEqual({x["question"]: x["id"] for x in l1}, {x["question"]: x["id"] for x in l2})

    def test_missing_file_raises_clear_error(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            questions_io.load_questions(Path("does_not_exist_12345.jsonl"))
        msg = str(ctx.exception)
        self.assertIn(".jsonl", msg)
        self.assertIn(".csv", msg)
        self.assertIn(".txt", msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
