"""Public mock-engine retry controls. No GPU inference; requires the server binary and a tokenizer GGUF."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_http import ROOT, call, chat, config_file, mock_server, parse_body, server_exe, wait_ready

FAULT = "[[LAMINA_MOCK_NONFINITE]]"


class OutputDirectory(unittest.TestCase):
    def setUp(self):
        root = Path(os.environ.get("LAMINA_TEST_OUTPUT", ROOT / "build" / "test-artifacts"))
        root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix="nonfinite-", dir=root)
        self.addCleanup(self.tmp.cleanup)
        old = os.environ.get("TEMP")
        os.environ["TEMP"] = self.tmp.name
        self.addCleanup(lambda: os.environ.pop("TEMP", None) if old is None else os.environ.__setitem__("TEMP", old))


@unittest.skipUnless(server_exe().is_file(), "LAMINA_SERVER names no built server")
class InvalidConfig(OutputDirectory):
    def test_types_refuse_before_tokenizer_load(self):
        for value in (None, 0, 1, "false", [], {}):
            with self.subTest(value=value):
                proc = subprocess.run([str(server_exe()), "--engine", "mock", "--port", "0", "--tokenizer",
                                       "missing-tokenizer.gguf", "--config", config_file(nonfinite_retry=value)],
                                      cwd=ROOT, capture_output=True, text=True, timeout=10)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn('"nonfinite_retry" must be true or false', proc.stdout + proc.stderr)
                self.assertNotIn("tokenizer could not be read", proc.stdout + proc.stderr)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF") and server_exe().is_file(), "built server/tokenizer required")
class PublicRetry(OutputDirectory):
    def start(self, **config):
        port, proc, log = mock_server(self, "--config", config_file(**config), "--script", FAULT,
                                      "--script", "</think>\n\nRecovered.")
        wait_ready(port, proc, "lamina-server", log)
        return port

    def metrics(self, port):
        status, ctype, raw = call(port, "GET", "/metrics", None, {})
        self.assertEqual(status, 200, raw)
        return parse_body(ctype, raw)

    def test_default_and_true_retry_once_and_keep_failure_count(self):
        for config in ({}, {"nonfinite_retry": True}):
            with self.subTest(config=config):
                port = self.start(**config)
                status, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(), {})
                self.assertEqual(status, 200, raw)
                self.assertIn("Recovered.", parse_body(ctype, raw)["choices"][0]["message"]["content"])
                metrics = self.metrics(port)
                self.assertEqual(metrics["requests"][0]["nonfinite_failures"], 1)
                self.assertEqual(metrics["requests"][0]["nonfinite_retries"], 1)
                self.assertEqual(metrics["totals"]["nonfinite_failures"], 1)
                self.assertEqual(metrics["totals"]["nonfinite_retries"], 1)

    def test_normal_request_has_explicit_zero_counters(self):
        port, proc, log = mock_server(self, "--script", "</think>\n\nNormal.",
                                      "--config", config_file(nonfinite_retry=False))
        wait_ready(port, proc, "lamina-server", log)
        status, _, raw = call(port, "POST", "/v1/chat/completions", chat(), {})
        self.assertEqual(status, 200, raw)
        metrics = self.metrics(port)
        for figures in (metrics["requests"][0], metrics["totals"]):
            self.assertEqual(figures["nonfinite_failures"], 0)
            self.assertEqual(figures["nonfinite_retries"], 0)

    def test_false_preserves_error_and_does_not_consume_next_script(self):
        port = self.start(nonfinite_retry=False)
        status, _, raw = call(port, "POST", "/v1/chat/completions", chat(), {})
        self.assertEqual(status, 503, raw)
        self.assertIn(b"mock engine non-finite logits (#879)", raw)
        self.assertNotIn(b"twice in a row", raw)
        request = self.metrics(port)["requests"][0]
        self.assertEqual(request["finish"], "error")
        self.assertEqual(request["nonfinite_failures"], 1)
        self.assertEqual(request["nonfinite_retries"], 0)
        status, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(), {})
        self.assertEqual(status, 200, raw)
        self.assertIn("Recovered.", parse_body(ctype, raw)["choices"][0]["message"]["content"])

    def test_batch_terminal_kind_counts_only_the_affected_request(self):
        for script, failures, message in (
            ("[[LAMINA_MOCK_BATCH_NONFINITE]]", 1, b"non-finite batch logits; refusing to continue poisoned state"),
            ("[[LAMINA_MOCK_BATCH_ABORT]]", 0, b"batch engine aborted after another slot's non-finite logits"),
        ):
            with self.subTest(script=script):
                port, proc, log = mock_server(self, "--script", script,
                    "--config", config_file(nonfinite_retry=False))
                wait_ready(port, proc, "lamina-server", log)
                status, _, raw = call(port, "POST", "/v1/chat/completions", chat(), {})
                self.assertEqual(status, 503, raw)
                self.assertIn(message, raw)
                request = self.metrics(port)["requests"][0]
                self.assertEqual(request["finish"], "error")
                self.assertEqual(request["nonfinite_failures"], failures)
                self.assertEqual(request["nonfinite_retries"], 0)

    def test_two_failures_stop_after_one_retry(self):
        port, proc, log = mock_server(self, "--script", FAULT, "--script", FAULT, "--script", "</think>\n\nRecovered.")
        wait_ready(port, proc, "lamina-server", log)
        status, _, raw = call(port, "POST", "/v1/chat/completions", chat(), {})
        self.assertEqual(status, 503, raw)
        self.assertIn(b"twice in a row", raw)
        request = self.metrics(port)["requests"][0]
        self.assertEqual(request["nonfinite_failures"], 2)
        self.assertEqual(request["nonfinite_retries"], 1)

    def test_partial_nonfinite_is_error_with_retry_enabled_or_disabled(self):
        for enabled in (False, True):
            with self.subTest(nonfinite_retry=enabled):
                port, proc, log = mock_server(self, "--script", "[[LAMINA_MOCK_NONFINITE_AFTER_ONE]]",
                    "--config", config_file(nonfinite_retry=enabled))
                wait_ready(port, proc, "lamina-server", log)
                status, _, raw = call(port, "POST", "/v1/chat/completions", chat(), {})
                self.assertEqual(status, 503, raw)
                self.assertIn(b"non-finite batch logits", raw)
                request = self.metrics(port)["requests"][0]
                self.assertEqual(request["finish"], "error")
                self.assertEqual(request["output_tokens"], 1)
                self.assertEqual(request["nonfinite_failures"], 1)
                self.assertEqual(request["nonfinite_retries"], 0)

    def test_fatal_batch_fault_never_retries_or_restarts_on_next_request(self):
        port, proc, log = mock_server(self, "--script", "[[LAMINA_MOCK_BATCH_NONFINITE]]",
            "--script", "</think>\n\nMust not run.", "--config", config_file(nonfinite_retry=True))
        wait_ready(port, proc, "lamina-server", log)
        status, _, raw = call(port, "POST", "/v1/chat/completions", chat(), {})
        self.assertEqual(status, 503, raw)
        self.assertIn(b"non-finite batch logits", raw)
        request = self.metrics(port)["requests"][0]
        self.assertEqual(request["nonfinite_failures"], 1)
        self.assertEqual(request["nonfinite_retries"], 0)
        status, _, raw = call(port, "POST", "/v1/chat/completions", chat(), {})
        self.assertEqual(status, 503, raw)
        self.assertIn(b"failed closed", raw)
        metrics = self.metrics(port)
        self.assertEqual(metrics["totals"]["nonfinite_failures"], 1)
        self.assertEqual(metrics["totals"]["nonfinite_retries"], 0)


PARTIAL = "[[LAMINA_MOCK_NONFINITE_AFTER_ONE]]"   # one token ("PUBLIC"), then the slot ends alone ("nonfinite", not fatal)
# The same reply run again from its prompt: the mock's partial script sends this text's first token ("PUBLIC").  It
# ends a sentence: a reply that stops inside its thinking without one is taken for naming the stop marker in its text
# (literal_markers, names_stop_marker) and continues with another pass, which takes the mock's next script - so each
# request here is exactly one pass and its run again, and the scripts pair up as written.
ANSWER = "PUBLIC partial answer."
RECOVER = {"env": {"LAMINA_BATCH_NAN_RECOVER": "1"}}


def stream_text(events):
    """The streamed reply's text pieces in order (content and reasoning), without ids or times."""
    out = []
    for ev in events:
        data = ev.get("data")
        if not isinstance(data, dict):
            continue
        for choice in data.get("choices") or []:
            delta = choice.get("delta") or {}
            for key in ("reasoning_content", "content"):
                if delta.get(key):
                    out.append((key, delta[key]))
    return out


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF") and server_exe().is_file(), "built server/tokenizer required")
class PublicResume(OutputDirectory):
    """LAMINA_BATCH_NAN_RECOVER=1: a slot that ended alone after it delivered tokens runs its pass again; the
    delivered tokens come back first, are checked and are not sent again (docs/FLASH_BATCH.md)."""

    def server(self, *scripts, **config):
        args = [a for s in scripts for a in ("--script", s)]
        if config:
            args += ["--config", config_file(**config)]
        port, proc, log = mock_server(self, *args)
        wait_ready(port, proc, "lamina-server", log)   # (before the next config_file overwrites the file)
        return port

    def metrics(self, port):
        status, ctype, raw = call(port, "GET", "/metrics", None, {})
        self.assertEqual(status, 200, raw)
        return parse_body(ctype, raw)

    def test_resumed_reply_equals_the_clean_one(self):
        clean = self.server(ANSWER)
        resumed = self.server(PARTIAL, ANSWER, PARTIAL, ANSWER, nonfinite_retry=False, **RECOVER)   # (one pair each)
        for stream in (False, True):
            with self.subTest(stream=stream):
                body = chat(temperature=0, stream=stream)
                bodies = []
                for port in (clean, resumed):
                    status, ctype, raw = call(port, "POST", "/v1/chat/completions", body, {})
                    self.assertEqual(status, 200, raw)
                    self.assertNotIn(b"non-finite", raw)
                    bodies.append(parse_body(ctype, raw))
                if stream:
                    self.assertEqual(stream_text(bodies[0]), stream_text(bodies[1]))
                    self.assertTrue(stream_text(bodies[1]))
                else:
                    self.assertEqual(bodies[0]["choices"][0]["message"], bodies[1]["choices"][0]["message"])
                    self.assertEqual(bodies[0]["usage"]["completion_tokens"], bodies[1]["usage"]["completion_tokens"])
        totals = self.metrics(resumed)["totals"]
        self.assertEqual(totals["nonfinite_failures"], 2)
        self.assertEqual(totals["nonfinite_resumes"], 2)
        self.assertEqual(totals["nonfinite_resumes_verified"], 2)
        self.assertEqual(totals["nonfinite_retries"], 0)

    def test_a_different_token_ends_the_request_with_an_error(self):
        port = self.server(PARTIAL, "Different words", **RECOVER)
        status, _, raw = call(port, "POST", "/v1/chat/completions", chat(temperature=0), {})
        self.assertEqual(status, 503, raw)
        self.assertIn(b"other than the one it had delivered", raw)
        request = self.metrics(port)["requests"][0]
        self.assertEqual(request["finish"], "error")
        self.assertEqual(request["nonfinite_resumes"], 1)

    def test_sampled_requests_resume_with_their_own_seed_or_the_servers(self):
        # unseeded: the server gave the pass a seed (the engine's own clock source) and kept it for the run again
        port = self.server(PARTIAL, ANSWER, PARTIAL, ANSWER, **RECOVER)
        for body, seeded in ((chat(temperature=0.7), 1), (chat(temperature=0.7, seed=7), 0)):
            with self.subTest(seed=body.get("seed")):
                status, _, raw = call(port, "POST", "/v1/chat/completions", body, {})
                self.assertEqual(status, 200, raw)
                self.assertNotIn(b"non-finite", raw)
        metrics = self.metrics(port)
        self.assertEqual(sorted(r["nonfinite_resumes"] for r in metrics["requests"]), [1, 1])
        # one server seed for the unseeded request's pass, kept for its run again; none for the seeded one
        self.assertEqual(sorted(r["nonfinite_server_seeds"] for r in metrics["requests"]), [0, 1])
        self.assertEqual(metrics["totals"]["nonfinite_resumes_verified"], 2)

    def test_two_requests_resume_back_to_back(self):
        # one resume per request, not per server: the second request's fault is resumed too
        port = self.server(PARTIAL, ANSWER, PARTIAL, ANSWER, nonfinite_retry=False, **RECOVER)
        for i in range(2):
            with self.subTest(request=i):
                status, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(temperature=0), {})
                self.assertEqual(status, 200, raw)
                self.assertNotIn(b"non-finite", raw)
        metrics = self.metrics(port)
        self.assertEqual([r["nonfinite_resumes"] for r in metrics["requests"]], [1, 1])
        self.assertEqual(metrics["totals"]["nonfinite_resumes_verified"], 2)

    def test_a_fault_in_a_later_pass_of_a_resumed_request_ends_it(self):
        # the bound is per request across its passes: the unended reply names the stop marker and continues with a
        # second pass, whose fault (the next script) is the request's second one
        port = self.server(PARTIAL, "PUBLIC partial answer", PARTIAL, ANSWER, **RECOVER)
        status, _, raw = call(port, "POST", "/v1/chat/completions", chat(temperature=0), {})
        self.assertEqual(status, 503, raw)
        self.assertIn(b"cannot be run again (it already ran again once)", raw)
        self.assertEqual(self.metrics(port)["requests"][0]["nonfinite_resumes"], 1)

    def test_status_counts_resumes_and_fallbacks_only_with_the_switch(self):
        port = self.server(PARTIAL, ANSWER, **RECOVER)
        status, _, raw = call(port, "POST", "/v1/chat/completions", chat(temperature=0), {})
        self.assertEqual(status, 200, raw)
        status, ctype, raw = call(port, "GET", "/v1/status", None, {})
        self.assertEqual(status, 200, raw)
        block = parse_body(ctype, raw)["nonfinite"]
        self.assertEqual((block["failures"], block["resumes"], block["resumes_verified"], block["fallbacks"]), (1, 1, 1, 0))
        plain = self.server(ANSWER)
        status, ctype, raw = call(plain, "GET", "/v1/status", None, {})
        self.assertEqual(status, 200, raw)
        self.assertNotIn("nonfinite", parse_body(ctype, raw))

    def test_a_second_fault_in_the_request_ends_it(self):
        port = self.server(PARTIAL, PARTIAL, ANSWER, **RECOVER)
        status, _, raw = call(port, "POST", "/v1/chat/completions", chat(temperature=0), {})
        self.assertEqual(status, 503, raw)
        self.assertIn(b"cannot be run again (it already ran again once)", raw)

    def test_before_the_first_token_the_switch_runs_it_again_when_the_retry_is_off(self):
        for retry, resumes, retries in ((False, 1, 0), (True, 0, 1)):   # (True: #879's retry, as before)
            with self.subTest(nonfinite_retry=retry):
                port = self.server(FAULT, "</think>\n\nRecovered.", nonfinite_retry=retry, **RECOVER)
                status, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(temperature=0), {})
                self.assertEqual(status, 200, raw)
                self.assertIn("Recovered.", parse_body(ctype, raw)["choices"][0]["message"]["content"])
                request = self.metrics(port)["requests"][0]
                self.assertEqual(request["nonfinite_failures"], 1)
                self.assertEqual(request["nonfinite_resumes"], resumes)
                self.assertEqual(request["nonfinite_retries"], retries)

    def test_without_the_switch_the_partial_fault_stays_an_error(self):
        port = self.server(PARTIAL, ANSWER, nonfinite_retry=True)
        status, _, raw = call(port, "POST", "/v1/chat/completions", chat(temperature=0), {})
        self.assertEqual(status, 503, raw)
        self.assertIn(b"non-finite batch logits", raw)
        self.assertNotIn("nonfinite_resumes", self.metrics(port)["requests"][0])


if __name__ == "__main__":
    unittest.main()
