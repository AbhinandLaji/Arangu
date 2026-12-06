import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import agent
import llm_client


class FakeHTTPStatusError(Exception):
    def __init__(self, message: str, status_code: int, headers: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers or {}


class TestLLMClient(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.cache_db = Path(self.tmp_dir.name) / "llm_cache.db"
        self._orig_cache_db = llm_client.CACHE_DB
        llm_client.CACHE_DB = self.cache_db
        llm_client._MODELS_NO_SAMPLING.clear()
        llm_client._LAST_CALL_TS = None
        self.env_patch = mock.patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "gemini",
                "LLM_MODEL": "gemini-3.5-flash-lite",
                "LLM_THINKING_LEVEL": "",
                "LLM_MIN_INTERVAL_S": "0",
                "LLM_CACHE": "on",
            },
            clear=False,
        )
        self.env_patch.start()

    def tearDown(self):
        self.env_patch.stop()
        llm_client.CACHE_DB = self._orig_cache_db
        self.tmp_dir.cleanup()

    def test_cache_hit_on_identical_calls(self):
        with mock.patch("llm_client._call_provider", return_value=('{"ok": true}', {"prompt_tokens": 10, "completion_tokens": 5})) as mp:
            r1 = llm_client.generate("Explain Kathakali.")
            r2 = llm_client.generate("Explain Kathakali.")
        self.assertEqual(r1, '{"ok": true}')
        self.assertEqual(r2, r1)
        self.assertEqual(mp.call_count, 1)

    def test_cache_key_dimensions_trigger_new_calls(self):
        calls = []

        def fake_call(provider, model, system_prompt, prompt, json_mode):
            calls.append((provider, model, system_prompt, prompt, json_mode, os.getenv("LLM_THINKING_LEVEL")))
            return f"resp-{len(calls)}", {"prompt_tokens": 1, "completion_tokens": 1}

        with mock.patch("llm_client._call_provider", side_effect=fake_call):
            llm_client.generate("p1", system_prompt="s1", model=None, json_mode=False)
            llm_client.generate("p2", system_prompt="s1", model=None, json_mode=False)          # different prompt
            llm_client.generate("p1", system_prompt="s2", model=None, json_mode=False)          # different system_prompt
            llm_client.generate("p1", system_prompt="s1", model="gemini-2.5-flash", json_mode=False)  # different model
            llm_client.generate("p1", system_prompt="s1", model=None, json_mode=True)           # different json_mode
            with mock.patch.dict(os.environ, {"LLM_THINKING_LEVEL": "LOW"}):
                llm_client.generate("p1", system_prompt="s1", model=None, json_mode=False)      # different thinking_level
        self.assertEqual(len(calls), 6)

    def test_exceptions_and_empty_responses_not_cached(self):
        with mock.patch("llm_client._call_provider", side_effect=RuntimeError("boom")) as mp:
            with self.assertRaises(RuntimeError):
                llm_client.generate("bad call")
            with self.assertRaises(RuntimeError):
                llm_client.generate("bad call")
        self.assertEqual(mp.call_count, 2)

        with mock.patch("llm_client._call_provider", side_effect=[("", {}), ("   ", {}), ("valid text", {})]) as mp2:
            self.assertEqual(llm_client.generate("empty test"), "")
            self.assertEqual(llm_client.generate("empty test"), "   ")
            self.assertEqual(llm_client.generate("empty test"), "valid text")
            # Now "valid text" IS cached:
            self.assertEqual(llm_client.generate("empty test"), "valid text")
        self.assertEqual(mp2.call_count, 3)

    def test_retry_429_with_backoff_and_retry_after(self):
        err1 = FakeHTTPStatusError("rate limited", status_code=429, headers={"Retry-After": "3"})
        err2 = FakeHTTPStatusError("RESOURCE_EXHAUSTED: please retry in 22.5s", status_code=429)
        err3 = FakeHTTPStatusError("rate limited again", status_code=429)
        with (
            mock.patch(
                "llm_client._call_provider",
                side_effect=[err1, err2, err3, ("OK", {"prompt_tokens": 5, "completion_tokens": 1})],
            ) as mp,
            mock.patch("llm_client.time.sleep") as msleep,
        ):
            res = llm_client.generate("Reply OK")
        self.assertEqual(res, "OK")
        self.assertEqual(mp.call_count, 4)
        self.assertEqual(msleep.call_count, 3)
        self.assertEqual(msleep.call_args_list[0].args[0], 3.0)
        self.assertEqual(msleep.call_args_list[1].args[0], 22.5)
        self.assertEqual(msleep.call_args_list[2].args[0], 60.0)  # 15 * 2^2 = 60s

    def test_rate_limit_pacer_cache_miss_hit_and_disable(self):
        # a) Two distinct uncached prompts trigger time.sleep for the remaining interval
        with (
            mock.patch.dict(os.environ, {"LLM_MIN_INTERVAL_S": "4.5"}),
            mock.patch("llm_client._call_provider", side_effect=[("r1", {}), ("r2", {}), ("r3", {})]) as mp,
            mock.patch("llm_client.time.monotonic", side_effect=[100.0, 101.0, 106.0]),
            mock.patch("llm_client.time.sleep") as msleep,
        ):
            self.assertEqual(llm_client.generate("prompt A"), "r1")
            self.assertEqual(llm_client.generate("prompt B"), "r2")
            # b) Cache hit on prompt A must NOT call time.sleep or _call_provider
            self.assertEqual(llm_client.generate("prompt A"), "r1")
            # c) Cache miss after >= 4.5s elapsed (106.0 - 104.5 = 1.5s -> wait 3.0s)
            self.assertEqual(llm_client.generate("prompt C"), "r3")

        self.assertEqual(mp.call_count, 3)
        self.assertEqual(msleep.call_count, 2)
        self.assertAlmostEqual(msleep.call_args_list[0].args[0], 3.5)
        self.assertAlmostEqual(msleep.call_args_list[1].args[0], 3.0)

        # Setting LLM_MIN_INTERVAL_S=0 disables sleeping
        llm_client._LAST_CALL_TS = None
        with (
            mock.patch.dict(os.environ, {"LLM_MIN_INTERVAL_S": "0"}),
            mock.patch("llm_client._call_provider", side_effect=[("x1", {}), ("x2", {})]),
            mock.patch("llm_client.time.monotonic", side_effect=[200.0, 200.1]),
            mock.patch("llm_client.time.sleep") as msleep2,
        ):
            llm_client.generate("p zero 1")
            llm_client.generate("p zero 2")
        msleep2.assert_not_called()

    def test_non_retryable_401_raises_immediately(self):
        err = FakeHTTPStatusError("unauthorized", status_code=401)
        with (
            mock.patch("llm_client._call_provider", side_effect=err) as mp,
            mock.patch("llm_client.time.sleep") as msleep,
        ):
            with self.assertRaises(llm_client.NonRetryableAPIError) as ctx:
                llm_client.generate("secret prompt")
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertEqual(mp.call_count, 1)
        msleep.assert_not_called()

    def test_request_builder_sampling_params(self):
        gem_req = llm_client._build_request_params(
            provider="gemini",
            model="gemini-3.5-flash-lite",
            system_prompt="sys",
            prompt="hello",
            json_mode=True,
            thinking_level="LOW",
        )
        cfg = gem_req["config"]
        self.assertNotIn("temperature", cfg)
        self.assertNotIn("top_p", cfg)
        self.assertNotIn("top_k", cfg)
        self.assertEqual(cfg["response_mime_type"], "application/json")
        self.assertEqual(cfg["thinking_config"], {"thinking_level": "LOW"})

        oai_req = llm_client._build_request_params(
            provider="openai",
            model="gpt-4o-mini",
            system_prompt="sys",
            prompt="hello",
            json_mode=True,
        )
        self.assertEqual(oai_req["temperature"], 0)
        self.assertEqual(oai_req["response_format"], {"type": "json_object"})

    def test_missing_model_raises_only_on_generate(self):
        with mock.patch.dict(os.environ, {"LLM_MODEL": ""}):
            with self.assertRaises(ValueError):
                llm_client.generate("hello")

    def test_gemini_api_key_placeholder_and_fallback(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
            with self.assertRaises(RuntimeError) as ctx:
                llm_client._get_api_key("gemini")
            self.assertIn("Google AI Studio", str(ctx.exception))

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "your_gemini_api_key_here", "GOOGLE_API_KEY": ""}):
            with self.assertRaises(RuntimeError) as ctx2:
                llm_client._get_api_key("gemini")
            self.assertIn("Missing GEMINI_API_KEY", str(ctx2.exception))

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "your_gemini_api_key_here", "GOOGLE_API_KEY": "test-google-fallback-key"}):
            self.assertEqual(llm_client._get_api_key("gemini"), "test-google-fallback-key")

    def test_agent_extract_from_chunk_retry_and_no_llm_lazy_import(self):
        valid_json = (
            '```json\n{"triples": [{"head": "Kathakali", "head_type": "ArtForm", '
            '"relation": "ORIGINATED_IN", "tail": "Kerala", "tail_type": "Place", '
            '"evidence_span": "Kathakali originated in Kerala.", "confidence": 0.95}]}\n```'
        )
        calls = []

        def fake_gen(prompt, system_prompt="", model=None, json_mode=False, use_cache=True):
            calls.append((use_cache, "CORRECTION:" in prompt, json_mode))
            if len(calls) == 1:
                return "{not valid json"
            return valid_json

        triples = agent.extract_from_chunk(fake_gen, "Kathakali originated in Kerala.")
        self.assertEqual(len(triples), 1)
        self.assertEqual(triples[0].head, "Kathakali")
        self.assertEqual(calls, [(True, False, True), (False, True, True)])

        # Invalid on retry too -> returns []
        triples_empty = agent.extract_from_chunk(lambda **kw: "{still bad", "Kathakali originated in Kerala.")
        self.assertEqual(triples_empty, [])

        # --no-llm must not import llm_client
        saved = sys.modules.pop("llm_client", None)
        try:
            agent.node_extract({"sources": [], "docs": [], "chunks": [], "skipped": [], "opts": {"no_llm": True}})
            self.assertNotIn("llm_client", sys.modules)
        finally:
            if saved is not None:
                sys.modules["llm_client"] = saved


if __name__ == "__main__":
    unittest.main(verbosity=2)
