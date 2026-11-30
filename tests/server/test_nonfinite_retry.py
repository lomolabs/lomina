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


if __name__ == "__main__":
    unittest.main()
