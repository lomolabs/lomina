# Numerical reference paths

These diagnostics target the arithmetic of the pinned llama.cpp dependency, commit
`3cf03257f219afbe7334045ff7c6a06ac68c627d`. They do not change the model's tensors or skip experts.

## Exact expert arithmetic

`--expert-math exact` uses CPU activation formats and the pinned x86 AVX2 dot-product accumulation order for
GPU-resident experts. Supported gate/up pairs are Q4_K/Q5_K/Q6_K with Q8_K activations and Q8_0 with Q8_0
activations. The down projection may be Q8_0 with Q8_0 activations or Q5_1 with Q8_1 activations. In particular,
Flash-Next UD-Q6_K_XL layers with Q6_K or Q8_0 gate/up and Q8_0 down now have an Exact dispatch.

The Q6_K implementation preserves the AVX2 lane assignment of the signed scales and the `-32 * bsums` offset,
then uses eight persistent FP32 FMA accumulators and ggml's horizontal reduction order. Q8_0 input and hidden
quantization multiplies by `127 / max` and rounds ties to even, before storing the FP16 scale.

This contract is specific to the pinned x86 AVX2/FMA backend. ARM and other CPU backends can sum differently.
The new GPU paths require bitwise parity validation on the intended CUDA build and hardware; a CPU reference
test alone does not establish GPU parity or model-level agreement.

CPU check (no model or CUDA required):

```sh
cmake --build build --target exact_q6_test
ctest --test-dir build -R '^exact_q6_test$' --output-on-failure
```

This checks Q6_K's unpacking against ggml's independent dequantizer, including signed extremes, and 1, 2 and 10
superblocks. On x86, the floating-point result must also equal the compiled ggml dot bitwise. On ARM, it requires
numerical agreement and reports bitwise differences explicitly.

CUDA check (no model required, x86 AVX2/FMA CPU backend):

```sh
cmake --build build --target native_expert_parity
ctest --test-dir build -R '^native_expert_parity_k_quants$' --output-on-failure
# Or directly:
build/native_expert_parity --synthetic-exact q4_K/q5_1 q5_K/q8_0 q6_K/q8_0 q8_0/q8_0
```

The test requires Exact support for every named pair; falling back to Fast is a failure. It compares input
activation bytes, gate/up/down dots, hidden activation bytes and final expert output against the CPU pool's
contract. Q8_0's half-integer threshold fixture remains a separate gate.

## Precise RoPE tables

`LAMINA_ROPE_TABLE=1` selects the existing session table for the native decode and prompt rotary kernels. The
table computes frequencies, positions and trigonometry on the host in float64, then stores FP32 cos/sin values.
This avoids the long-position error of the analytic fast-math angle. It deliberately changes rounding relative
to the default analytic path; it is a diagnostic option, not a promise of bitwise agreement with llama.cpp CUDA.

The host builder is also available without CUDA. Its arithmetic is unchanged by the split into `lamina_rope`.

```sh
cmake --build build --target rope_table_test
ctest --test-dir build -R '^rope_table_test$' --output-on-failure
```

The CPU test checks unscaled, linear and YaRN tables at positions 0, 1, 32767, 32768, 131071, 262143 and 262144,
and requires elastic chunks to match the corresponding full table bitwise. The reference formula uses long
double where the platform provides extra precision.

```sh
cmake --build build --target rope_table_gpu_parity
ctest --test-dir build -R '^rope_table_gpu_parity$' --output-on-failure
# The CTest registration sets the required environment variable; direct invocation needs it:
LAMINA_ROPE_TABLE=1 build/rope_table_gpu_parity
```

The CUDA test requires the table path to be active and checks decode and prompt rotations against the host
table, with text and unequal image M-RoPE coordinates through position 262144. Untouched head dimensions must
remain exact. It requires 64 MiB for the device angle tables. GPU compilation and execution are separate gates
from the CPU table test.

## Opt-in FP32 GDN correction sums

`LAMINA_GDN_FP32_CORRECTION=1` selects an experimental variant of the chunkwise prompt GDN kernel. It changes
only the accumulation of the QK high/low FP16 cross terms from FP16 sums to FP32 sums. The high/low split,
K/Q/T/P operands, FP16 tensor-core products and FP32 recurrent state keep their existing formats. The shared
memory layout is unchanged. The default kernel retains the FP16 correction sums.

The environment setting is read once before graph capture; set it before starting the process. This does not
make the whole GDN computation FP32. It may change rounding and register use and needs a quality/speed comparison
on the intended GPU before use in production.

```sh
cmake --build build --target verify_parity
ctest --test-dir build -R '^verify_parity$' --output-on-failure
```

The GDN fixture runs both correction precisions on identical inputs and initial state, reports each output/state
error against decode, and retains the existing 4e-3 relative bound. It covers 1..1024 tokens, 15/16/17-token chunk
boundaries and a 1024-token case with weak decay. It also requires bitwise conv output/history and agreement
between the output norm's FP16-only and FP32-returning forms. Nonfinite values fail the error metric.

Before enabling the option, compare both modes' model next-token distributions against the pinned llama.cpp
reference along the same continuation (mean KL and argmax agreement), and measure long-prompt latency and memory
on the same GPU. The default's before/after `--window-hashes` must remain bitwise equal on fixed `--spec-follow`
tokens, a fixed expert cache and `--adapt-every 0`. The candidate is not GPU-qualified by its source or CPU tests.
