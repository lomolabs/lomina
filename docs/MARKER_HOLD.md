# LAMINA_MARKER_HOLD: a named stop marker's text waits for the next token

Off by default. `LAMINA_MARKER_HOLD=1` in the server's environment or in the config's `"env"` turns it on. It acts only
where `literal_markers` (on by default) already acts.

## The loop it ends

The model writes `<|im_end|>` and `<|endoftext|>` as the one token that ends a turn, also when it quotes them. So when
a stop token is drawn where the reply looks like a quote (`names_stop_marker`: inside a code span or fence, after an
opening quote, in a call's open parameter, mid-thought), the server sends the marker's text in plain tokens and the
reply goes on (`literal_markers`, up to `kMarkerNames` = 64 a reply).

The fence test counts the lines that start with three backticks. A reply with an odd count, for example one that
opens a fence it never closes, looks like a quote at its real end too. The text then does not change the count, the
model draws the stop token again, and the reply ends with the marker's text 64 times. On the test host every
`literal_markers` activation in our server logs was this loop, in serving and in test runs. One agent reply
with 11 fence lines ended with its last line followed by 64 `<|im_end|>`.

## What the switch changes

When the server names a marker, the marker's text tokens join the reply and the next pass's prompt as before: the
same tokens, the same token count, the same engine work. Only their text waits: it is not yet parsed, cut at stop
strings or sent. The next token decides.

- **A stop token:** the model ended its turn at the marker. The turn ends there with `"stop"`. The held tokens leave
  the reply's count and its token list, and their text is never sent. The stop token counts as a plain stop's does.
  `marker_withdrawals` counts these in `/metrics` (request history and totals, only with the switch).
- **Any other token:** the held text goes out first, through the same parser and stop-string cut, in the same order,
  with the token counts it had when it joined. Then the token is handled as before.
- **No next token** (the request is cancelled, the client leaves, the engine ends the pass, an error): the held text
  goes out before the end or the error, as it went out without the switch.

## Exactness

The model's input and output tokens are the same with and without the switch up to the first stop token drawn right
after a named marker's text. The server only changes when the held text is parsed and sent:

1. **Engine:** the prompt of every pass, the tokens drawn, `max_new - n` and the sampling are unchanged. The hold
   moves no token into or out of a pass.
2. **Text:** the parser, the detokenizer and the stop-string matcher get the same pieces in the same order. Nothing
   else is fed between the held text and the next token, so every event is the same. Only the time the held text is
   sent moves, to the next token (keep-alive pings are timing-dependent as before).
3. **Counts:** `n` and the reply's token list change when the tokens join, as before. `thinking_n`, `answered`, the
   reasoning text for `reasoning_loop_recovery` and the progress note change when the text is parsed, with the same
   parser state as before, since nothing is parsed in between.
4. **Stop strings:** a stop string can end inside the held text only if its last character occurs in that text. Then
   the hold is not used and the text goes out as before. Otherwise the text's parse cuts nothing that it would not
   cut later, so holding it changes nothing. A stop string that a later piece completes cuts at the same place.
5. **The only difference** is when the next token is a stop token. Without the switch the reply then names the marker
   again, and in the observed cases it did so until the cap. With the switch the turn ends at the first marker.

So a reply that goes on after a named marker is byte-identical. A reply that would have looped ends at the marker,
without the 64 copies of its text.

## LAMINA_BATCH_NAN_RECOVER

A pass that ends non-finite before its first token is run again with the hold still in place, and its first token
decides. A pass that faulted after its first token had already sent the held text, so the tokens its run again checks
are the ones the client read, as before.

## The next turn

The slot (or the solo path's held state) holds the withdrawn marker tokens, which the client never got. The next turn's
prompt therefore differs from the held tokens right after the reply's last sent token. A batch slot cannot resume
there. It restores its turn checkpoint at the start of that reply and reads the reply again, as for any turn whose
history the client changed. That costs one read of the reply (a few seconds for a few thousand tokens). Without the
switch the loop cost up to 64 passes and a reply with 64 marker copies, which the client resends in the next prompt.

## Tests

`tests/server/test_marker_hold.py` (mock engine, CPU only):

- off: a reply that ends inside a fence ends with the marker's text 64 times;
- on: it ends at the marker, also streamed and while thinking;
- the `test_http.MarkerNames` replies (every named marker followed by more text) are identical on and off, streamed
  and not, with the same token counts;
- stop strings: one that could end inside the marker keeps the old path; others keep the hold and cut as before;
- an error while holding sends the same stream as off;
- `LAMINA_BATCH_NAN_RECOVER`: a fault before the first token keeps the hold; a fault after it is identical on and off.
