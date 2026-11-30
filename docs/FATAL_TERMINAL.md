# Fail-closed batch terminals

Flash-Next batch failures end the engine. Their DONE/BDONE records carry
`engine_fatal=1` beside the original scoped error. The server retires ingress
when its pump sees this field, while allowing existing consumers to drain their
own terminal records. Resource destruction can finish later. Closed channels
reject new writes, and a fatal engine cannot implicitly reload; restart the
server after investigating the failure.

A non-finite reply after any emitted token ends as an error, never a successful
length finish. Zero-token automatic retry remains supported only for an
explicitly recoverable, nonfatal engine failure when `nonfinite_retry=true`.
Fatal terminals never retry, regardless of that setting. Peer failures retain
their own engine-error classification and zero own numerical-failure count.

`engine_retiring_test` runs the real LaminaEngine pump/admission implementation
against a CPU-only scripted program whose teardown is deliberately held. It
checks one original numerical failure, three failed waiters, immediate ingress
retirement, no implicit reload, and complete slot/admission settlement before
teardown ends. Child processes are forbidden by the fixture. The public HTTP
mock tests additionally check partial-answer errors and fatal retry suppression.
These controls do not diagnose or correct the numerical origin of a GPU fault.
