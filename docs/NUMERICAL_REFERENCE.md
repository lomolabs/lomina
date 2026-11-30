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
