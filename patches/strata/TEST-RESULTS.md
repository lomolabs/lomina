# Strata test results for S01

Strata's own test suites, run on S01 and on a stock tree of the same commit, on a Xeon Gold 6138 (Skylake-SP, AVX-512 without VNNI). [TESTING.md](TESTING.md) has the commands. The kernel parity runs and the speed numbers are in the [S01 notes](S01-avx512bw-kquant-expert-rows.md).

What ran:

- `ctest` of the `cpu-check-native` preset (Strata's CPU test build): every test it registers on this machine.
- `tools/check`, Strata's whole check, with the steps this machine can run. Not run here: `py-optional` (needs torch) and the four Node steps (`host-typecheck`, `host-test`, `host-build`, `snapshot`, need Node.js 24). The GPU tests are not part of the CPU preset and were not run.

Two bases:

- **3c18849d1**: the base S01 was made and measured on (8 December 2026).
- **7db50583**: Strata main as of 10 December 2026, 94 commits later. S01 applies there with `git am -3`.

## ctest, `cpu-check-native`

| base | stock | with S01 |
|---|---|---|
| 3c18849d1 | 242 tests: 232 passed, 1 failed, 9 skipped | 243 tests: 233 passed, 1 failed, 9 skipped |
| 7db50583 | 246 tests: 236 passed, 1 failed, 9 skipped | 247 tests: 237 passed, 1 failed, 9 skipped |

The extra test is S01's `kqbw_parity`, and it passes. The one failure is `home_cpus_test` on every build, stock included; it fails on this machine with or without S01. `isa_guard_check` passes with S01. It checks that AVX-512 code lives only in the listed wide-ISA files, and S01 adds its new file to that list.

## tools/check

| step | stock 3c18849d1 | S01 on 3c18849d1 | stock 7db50583 | S01 on 7db50583 |
|---|---|---|---|---|
| cmake-cpu | not run | 203 passed, 1 failed | 207 passed, 1 failed | 207 passed, 1 failed |
| py-serve | not run | 2,741 passed | 2,746 passed | 2,745 passed, 1 failed |
| py-tools | 2,709 passed, 15 failed | 2,709 passed, 15 failed | 2,725 passed, 15 failed | 2,725 passed, 15 failed |
| py-tests | 0 passed, 29 failed | 0 passed, 29 failed | 0 passed, 29 failed | 0 passed, 29 failed |
| docs | 7 passed | 7 passed | 7 passed | 7 passed |
| app-gate | not run | 7 passed | 7 passed | 7 passed |

- On 3c18849d1 the stock run of `tools/check` covered only py-tests, py-tools and docs, so cmake-cpu, py-serve and app-gate have no stock result on that base. On 7db50583 both trees ran every step.
- cmake-cpu is Strata's `cpu-check` preset (without native experts, 208 tests on 3c18849d1 and 212 on 7db50583), a different build from the ctest table above. Its one failure is `home_cpus_test` again, on every build.
- py-tests: the 29 terminal UI tests fail on every build here, stock included. We did not look into why.
- py-serve on S01 at 7db50583: the one failure is `serve.test_connection_deadline.PeerStall::test_a_stream_nobody_reads_does_not_hold_the_turn`, a timing test of the Python server, which S01 does not touch. Run 5 more times on its own on each tree, it failed once on stock and once with S01.
- py-tools: on each base the same 15 tests fail on stock and with S01, most of them Mac setup plans (`test_setup_mac`, `test_setup_hy4`). These py-tools runs set `STRATA_MTP_MAX_MIN=0`, see the next section.
- docs includes the settings register check, so S01's four new `STRATA_KQBW*` entries are in place.

## py-tools and `STRATA_MTP_MAX_MIN=0`

Without that setting, py-tools ended with "pytest wrote no result file (exit 6)" after about 10 minutes in 7 of our 9 runs, on stock and with patches alike. The cause is in Strata's tests: `terminal/tools/test_mtp_fetch.py` calls `mtp_fetch.fetch()` inside the pytest process, and `fetch()` starts its download `Watchdog` thread, which nothing stops. 300 seconds after the test's last byte the watchdog decides the download stalled and calls `os._exit(6)`, which ends the whole pytest run. A machine that finishes the rest of py-tools within 5 minutes never sees it. `STRATA_MTP_MAX_MIN=0` turns the give-up off, so the run completes.

## Which revision of S01 ran

The patch went through three fix rounds after review. The kernel file is the same in all four revisions apart from a `static_assert` message, and on this CPU all four turn the rows on the same way.

- Revision 1: the one we measured for speed, KL and the kernel bench.
- Revision 2: S01 off on CPUs with AVX-512 VNNI and under `STRATA_FORCE_ISA`, stubs for builds without x86, `kqbw_realparity` without POSIX file calls.
- Revision 3: the Metal stubs, S01 off in the ggml-cpu pool build, input and write checks in the test tool.
- Revision 4, the file in this folder: the pool-build gate written more plainly, and the test tool refuses an empty or non-numeric expert list and a layers file with no expert layer.

| result | revision |
|---|---|
| ctest on 3c18849d1, kqbw_parity, kqbw_realparity on real weights, the `STRATA_FORCE_ISA` check, docs (settings register), the stub syntax check | 4 |
| ctest on 7db50583 | 3 |
| py-tools on both bases | 2 |
| the other `tools/check` rows | 1 |
| speed, KL, `kqbw_parity --bench` | 1 |
| speed, RTX 3060 S01 arms of the 11 December session with Strata's batch switches | 2 |
