"""LAMINA_MARKER_HOLD=1 (docs/MARKER_HOLD.md): a stop marker a reply names in its text waits for the next token. A stop
token drawn right after it ends the turn at the marker and the text is not sent; any other token sends it first, so the
reply is the one the server sends without the switch. Mock engine only; requires the server binary and a tokenizer GGUF.

The mock engine runs one script per pass and ends each with the stop token, so a script that leaves a code fence open
makes the server name the marker (literal_markers) and start another pass, which takes the next script."""
import os
from pathlib import Path
import tempfile
import unittest

from test_http import ROOT, call, chat, config_file, mock_server, parse_body, server_exe, wait_ready
from test_nonfinite_retry import stream_text

MARKER = "<|im_end|>"
OPEN = "A thought.</think>\n\nA block:\n```\nx\n```\n```\nEND"   # three fence lines: the reply ends inside a fence
HOLD = {"LAMINA_MARKER_HOLD": "1"}
RECOVER = {"LAMINA_BATCH_NAN_RECOVER": "1"}
FAULT = "[[LAMINA_MOCK_NONFINITE]]"                 # the pass ends non-finite before its first token
PARTIAL = "[[LAMINA_MOCK_NONFINITE_AFTER_ONE]]"     # one token ("PUBLIC"), then the pass ends non-finite
# the existing marker scripts (test_http.MarkerNames): every named marker is followed by more text
CONTINUING = ["The marker is `<|im_end|>", "` in its text. Also \"<|endoftext|>", "\" here.</think>\n\nThe `<|im_end|>",
              "` token ends a turn.",
              "A thought.</think>\n\nHe said \"hello\"",
              "A last sentence.",
              "Fenced:\n```\nhello<|im_end|>", "\n```\nDone.</think>\n\nA block:\n```\nx\n```"]


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF") and server_exe().is_file(), "built server/tokenizer required")
class MarkerHold(unittest.TestCase):
    def setUp(self):
        root = Path(os.environ.get("LAMINA_TEST_OUTPUT", ROOT / "build" / "test-artifacts"))
        root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix="marker-hold-", dir=root)
        self.addCleanup(self.tmp.cleanup)
        old = os.environ.get("TEMP")
        os.environ["TEMP"] = self.tmp.name
        self.addCleanup(lambda: os.environ.pop("TEMP", None) if old is None else os.environ.__setitem__("TEMP", old))

    def server(self, scripts, env=None, **config):
        args = [a for s in scripts for a in ("--script", s)]
        if env or config:
            args += ["--config", config_file(**({"env": env} if env else {}), **config)]
        port, proc, log = mock_server(self, *args)
        wait_ready(port, proc, "lamina-server", log)   # (before the next config_file overwrites the file)
        return port

    def ask(self, port, status=200, **kw):
        code, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(temperature=0, **kw), {})
        self.assertEqual(code, status, raw)
        return parse_body(ctype, raw)

    def answer(self, port, **kw):
        choice = self.ask(port, **kw)["choices"][0]
        return choice["finish_reason"], choice["message"].get("reasoning_content"), choice["message"].get("content")

    def totals(self, port):
        code, ctype, raw = call(port, "GET", "/metrics", None, {})
        self.assertEqual(code, 200, raw)
        return parse_body(ctype, raw)["totals"]

    # ---- the loop the switch ends
    def test_off_the_reply_names_the_marker_until_the_cap(self):
        finish, _, content = self.answer(self.server([OPEN, ""]))
        self.assertEqual(finish, "stop")
        self.assertEqual(content, "A block:\n```\nx\n```\n```\nEND" + MARKER * 64)

    def test_on_a_stop_right_after_the_marker_ends_the_turn_there(self):
        port = self.server([OPEN, ""], env=HOLD)
        self.assertEqual(self.answer(port), ("stop", "A thought.", "A block:\n```\nx\n```\n```\nEND"))
        streamed = self.server([OPEN, ""], env=HOLD)
        events = self.ask(streamed, stream=True)
        self.assertEqual("".join(text for key, text in stream_text(events) if key == "content"),
                         "A block:\n```\nx\n```\n```\nEND")
        self.assertEqual(self.totals(port)["marker_withdrawals"], 1)

    def test_on_while_thinking(self):
        script = "In thought:\n```\nx"   # an open fence inside the thinking
        self.assertEqual(self.answer(self.server([script, ""], env=HOLD)), ("stop", "In thought:\n```\nx", None))
        finish, reasoning, content = self.answer(self.server([script, ""]))
        self.assertEqual((finish, reasoning, content), ("stop", "In thought:\n```\nx" + MARKER * 64, None))

    # ---- byte-identical whenever the reply goes on
    def test_a_reply_that_goes_on_is_the_same_with_and_without(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                bodies = [self.ask(self.server(CONTINUING, env=env), stream=stream) for env in (None, HOLD)]
                if stream:
                    self.assertEqual(stream_text(bodies[0]), stream_text(bodies[1]))
                    self.assertTrue(stream_text(bodies[1]))
                else:
                    self.assertEqual(bodies[0]["choices"][0], bodies[1]["choices"][0])
                    self.assertEqual(bodies[0]["usage"]["completion_tokens"], bodies[1]["usage"]["completion_tokens"])

    def test_every_marker_answer_matches_the_unheld_one(self):
        off, on = self.server(CONTINUING), self.server(CONTINUING, env=HOLD)
        for i in range(4):   # the four replies of test_http.MarkerNames, one after another on each server
            with self.subTest(reply=i):
                self.assertEqual(self.answer(off), self.answer(on))
        self.assertEqual(self.totals(on)["marker_withdrawals"], 0)
        self.assertNotIn("marker_withdrawals", self.totals(off))

    # ---- stop strings
    def test_a_stop_string_that_could_end_inside_the_marker_keeps_the_old_path(self):
        # ">" ends the marker's text: the hold is not used, and the stop string ends the reply as without the switch
        for env in (None, HOLD):
            with self.subTest(env=env):
                self.assertEqual(self.answer(self.server([OPEN, ""], env=env), stop=["D|>"]),
                                 self.answer(self.server([OPEN, ""]), stop=["D|>"]))

    def test_a_stop_string_outside_the_marker_keeps_the_hold(self):
        port = self.server([OPEN, ""], env=HOLD)
        self.assertEqual(self.answer(port, stop=["QQ"]), ("stop", "A thought.", "A block:\n```\nx\n```\n```\nEND"))
        # and a reply that goes on is cut by its stop string as without the switch ("." and "a" are not in a marker's
        # text, so the hold is used)
        for stop in (["turn."], ["ends a"]):
            with self.subTest(stop=stop):
                self.assertEqual(self.answer(self.server(CONTINUING, env=HOLD), stop=stop),
                                 self.answer(self.server(CONTINUING), stop=stop))

    # ---- errors and LAMINA_BATCH_NAN_RECOVER
    def test_an_error_while_holding_sends_the_text_first(self):
        # the pass after the marker ends non-finite before a token; without a rerun the request fails, and the text
        # the server held went out before the error, as without the switch
        bodies = [self.ask(self.server([OPEN, FAULT], env=env, nonfinite_retry=False), stream=True)
                  for env in (None, HOLD)]
        self.assertEqual(stream_text(bodies[0]), stream_text(bodies[1]))
        self.assertTrue(stream_text(bodies[1]))

    def test_a_rerun_before_the_first_token_keeps_the_hold(self):
        port = self.server([OPEN, FAULT, ""], env={**HOLD, **RECOVER}, nonfinite_retry=False)
        self.assertEqual(self.answer(port), ("stop", "A thought.", "A block:\n```\nx\n```\n```\nEND"))
        totals = self.totals(port)
        self.assertEqual((totals["marker_withdrawals"], totals["nonfinite_resumes"]), (1, 1))

    def test_a_rerun_after_the_first_token_is_the_same_with_and_without(self):
        scripts = [OPEN, PARTIAL, "PUBLIC\n```\nDone."]   # the run again delivers "PUBLIC" first and closes the fence
        for stream in (False, True):
            with self.subTest(stream=stream):
                bodies = [self.ask(self.server(scripts, env={**env, **RECOVER}, nonfinite_retry=False), stream=stream)
                          for env in ({}, HOLD)]
                if stream:
                    self.assertEqual(stream_text(bodies[0]), stream_text(bodies[1]))
                else:
                    self.assertEqual(bodies[0]["choices"][0], bodies[1]["choices"][0])
                    self.assertIn(MARKER + "PUBLIC", bodies[1]["choices"][0]["message"]["content"])

    # ---- off by default, and the config's "env" or the process environment turn it on
    def test_off_by_default(self):
        self.assertNotIn("marker_withdrawals", self.totals(self.server([OPEN, ""])))


if __name__ == "__main__":
    unittest.main()
