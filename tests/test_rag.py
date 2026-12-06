import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build_index
import rag_core
import systems


def fake_embed_texts(texts: list[str]) -> np.ndarray:
    """Deterministic 4-D keyword embedder for offline testing (no model download)."""
    vocab = ("kathakali", "mizhavu", "mohiniyattam", "theyyam")
    vecs = []
    for t in texts:
        low = t.lower()
        v = np.array([float(low.count(w)) + 0.05 for w in vocab], dtype=np.float32)
        v /= np.linalg.norm(v)
        vecs.append(v)
    return np.vstack(vecs)


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
        return fake_embed_texts(list(texts))


class TestRAG(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.chunks_path = self.root / "all_chunks.jsonl"
        self.index_dir = self.root / "index"
        rag_core._INDEX_CACHE.clear()

        sample_chunks = [
            {
                "chunk_id": "DOC_0001_C001",
                "doc_id": "DOC_0001",
                "title": "Kathakali",
                "publisher": "Wikipedia",
                "url": "https://en.wikipedia.org/wiki/Kathakali",
                "page_start": 1,
                "page_end": 1,
                "license_status": "open",
                "text": "Kathakali is a classical dance drama of Kerala using chenda and maddalam.",
            },
            {
                "chunk_id": "DOC_0002_C001",
                "doc_id": "DOC_0002",
                "title": "Koodiyattam",
                "publisher": "Wikipedia",
                "url": "https://en.wikipedia.org/wiki/Koodiyattam",
                "page_start": 2,
                "page_end": 3,
                "license_status": "open",
                "text": "Mizhavu is the principal percussion instrument played in Koodiyattam theatre.",
            },
            {
                "chunk_id": "DOC_0003_C001",
                "doc_id": "DOC_0003",
                "title": "Restricted Doc",
                "publisher": "Private",
                "url": None,
                "page_start": None,
                "page_end": None,
                "license_status": "restricted",
                "text": "Mohiniyattam restricted text that must not enter the FAISS index.",
            },
        ]
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            for c in sample_chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

        self.env_patch = mock.patch.dict(
            os.environ,
            {
                "EMBED_MODEL": "fake-embed-model",
                "LLM_PROVIDER": "gemini",
                "LLM_MODEL": "gemini-3.5-flash-lite",
            },
            clear=False,
        )
        self.env_patch.start()

    def tearDown(self):
        rag_core._INDEX_CACHE.clear()
        self.env_patch.stop()
        self.tmp.cleanup()

    def _build_fake_index(self):
        return build_index.build_index(
            chunks_path=self.chunks_path,
            index_dir=self.index_dir,
            embed_model="fake-embed-model",
            embed_fn=fake_embed_texts,
        )

    def test_build_index_skips_restricted_aligns_meta_and_is_idempotent(self):
        info = self._build_fake_index()
        self.assertEqual(info["num_chunks"], 2)
        self.assertEqual(info["dimension"], 4)
        self.assertTrue((self.index_dir / "faiss.index").exists())
        self.assertTrue((self.index_dir / "chunks_meta.jsonl").exists())
        self.assertTrue((self.index_dir / "index_info.json").exists())

        meta_rows = [
            json.loads(l)
            for l in (self.index_dir / "chunks_meta.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        self.assertEqual([r["chunk_id"] for r in meta_rows], ["DOC_0001_C001", "DOC_0002_C001"])

        # Second call without changes should be a no-op printing "index up to date"
        buf = io.StringIO()
        with redirect_stdout(buf):
            info2 = build_index.build_index(
                chunks_path=self.chunks_path,
                index_dir=self.index_dir,
                embed_model="fake-embed-model",
                embed_fn=lambda _: (_ for _ in ()).throw(AssertionError("Should not re-embed")),
            )
        self.assertIn("index up to date", buf.getvalue())
        self.assertEqual(info2["all_chunks_sha256"], info["all_chunks_sha256"])

    def test_vector_retrieve_and_load_index_errors(self):
        # Missing index error
        with self.assertRaises(FileNotFoundError) as ctx:
            rag_core.load_index(index_dir=self.root / "nonexistent")
        self.assertIn("run python build_index.py first", str(ctx.exception).lower())

        self._build_fake_index()

        # Mismatched EMBED_MODEL error
        with mock.patch.dict(os.environ, {"EMBED_MODEL": "other-model"}):
            with self.assertRaises(RuntimeError) as ctx2:
                rag_core.load_index(index_dir=self.index_dir, embedder=FakeEmbedder())
            self.assertIn("other-model", str(ctx2.exception))

        # Retrieve nearest chunk matching "mizhavu"
        with mock.patch("rag_core._load_embedder", return_value=FakeEmbedder()):
            hits = rag_core.vector_retrieve("Which drum is mizhavu?", top_k=2, index_dir=self.index_dir)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0]["id"], "DOC_0002_C001")
        self.assertGreaterEqual(hits[0]["score"], hits[1]["score"])
        self.assertEqual(hits[0]["source"]["doc_id"], "DOC_0002")

    def test_s2_citations_abstention_retry_and_prompt(self):
        self.assertIn("untrusted reference text", systems.S2_SYSTEM_PROMPT)
        self._build_fake_index()

        with mock.patch("rag_core._load_embedder", return_value=FakeEmbedder()):
            # Valid + invalid citation filtering
            payload = json.dumps({
                "answer": "Mizhavu is used in Koodiyattam [DOC_0002_C001].",
                "cited_ids": ["DOC_0002_C001", "DOC_9999_C999"],
                "abstained": False,
            })
            with mock.patch("llm_client.generate", return_value=payload):
                res = systems.S2("What instrument is used in Koodiyattam?", top_k=2, index_dir=self.index_dir)
            self.assertIsNone(res["error"])
            self.assertFalse(res["abstained"])
            self.assertEqual(res["cited_ids"], ["DOC_0002_C001"])
            self.assertEqual(res["invalid_citations"], ["DOC_9999_C999"])
            self.assertNotIn("no_valid_citations", res)

            # abstained=true forces exact ABSTAIN_TEXT
            abstain_payload = json.dumps({
                "answer": "Some hallucinated guess",
                "cited_ids": [],
                "abstained": True,
            })
            with mock.patch("llm_client.generate", return_value=abstain_payload):
                res_abs = systems.S2("Unanswerable question", top_k=2, index_dir=self.index_dir)
            self.assertTrue(res_abs["abstained"])
            self.assertEqual(res_abs["answer"], rag_core.ABSTAIN_TEXT)

            # Empty valid citations when not abstained -> keeps abstained=False + warning flag
            no_cite_payload = json.dumps({
                "answer": "Answer without valid IDs.",
                "cited_ids": ["FAKE_ID"],
                "abstained": False,
            })
            with mock.patch("llm_client.generate", return_value=no_cite_payload):
                res_nc = systems.S2("Question", top_k=2, index_dir=self.index_dir)
            self.assertFalse(res_nc["abstained"])
            self.assertTrue(res_nc.get("no_valid_citations"))
            self.assertEqual(res_nc["invalid_citations"], ["FAKE_ID"])

            # Invalid JSON once -> retries once with use_cache=False and succeeds
            with mock.patch("llm_client.generate", side_effect=["not json", f"```json\n{payload}\n```"]) as mg:
                res_retry = systems.S2("What is mizhavu?", top_k=2, index_dir=self.index_dir)
            self.assertIsNone(res_retry["error"])
            self.assertEqual(mg.call_count, 2)
            self.assertTrue(mg.call_args_list[0].kwargs["use_cache"])
            self.assertFalse(mg.call_args_list[1].kwargs["use_cache"])

            # Still invalid JSON after retry -> returns error result, does NOT raise
            with mock.patch("llm_client.generate", side_effect=["bad1", "bad2"]):
                res_err = systems.S2("What is mizhavu?", top_k=2, index_dir=self.index_dir)
            self.assertIsNotNone(res_err["error"])
            self.assertEqual(res_err["system"], "S2")

    def test_s1_and_min_score_gate(self):
        with mock.patch("llm_client.generate", return_value="Kathakali is from Kerala.") as mg:
            res = systems.S1("Where is Kathakali from?")
        self.assertEqual(mg.call_count, 1)
        self.assertEqual(res["system"], "S1")
        self.assertEqual(res["evidence"], [])
        self.assertEqual(res["cited_ids"], [])
        self.assertNotIn("unverified_sources", res)

        with mock.patch("llm_client.generate", return_value="Source: general knowledge") as mg2:
            res_src = systems.S1("Where is Kathakali from?", ask_sources=True)
        self.assertTrue(res_src.get("unverified_sources"))
        self.assertIn("List the sources you are relying on.", mg2.call_args.kwargs["prompt"])

        # min_score gate abstains WITHOUT calling LLM
        self._build_fake_index()
        with (
            mock.patch("rag_core._load_embedder", return_value=FakeEmbedder()),
            mock.patch("llm_client.generate") as mg3,
        ):
            res_gate = systems.S2("What is mizhavu?", top_k=2, min_score=1.5, index_dir=self.index_dir)
        mg3.assert_not_called()
        self.assertTrue(res_gate["abstained"])
        self.assertEqual(res_gate["answer"], rag_core.ABSTAIN_TEXT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
