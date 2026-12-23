# blood-nn-metal

Reusable Apple Metal neural-network primitives for Blood 0.0.19, packaged as
`nn_metal`. Requires macOS on a Metal-capable GPU with 32-lane SIMD groups and
at least 256 threads per threadgroup. The
[blood-metal](https://github.com/0xZKnw/blood-metal) FFI dependency is pinned in
`package.lock` (`bea2805845553347b49a84c7d8587ea07be5619a`, path `metal`,
`allow_ffi: true`). `make test` and `make check` fetch the pinned dependency on
first use, so they need network access initially.

```sh
make test   # blood pkg fetch && blood test nn_metal --release
make check  # blood pkg fetch && blood check nn_metal
make bench  # blood pkg fetch && blood build q4bench.main --release && ./q4_bench
```

The Makefile uses `~/.blood/bin/blood` by default; set `BLOOD=/path/to/blood`
to select another compiler.

## API overview

Create one compiled bundle per device and reuse it. All methods append work to
a caller-owned `metal.Encoder`; the caller ends the encoder, commits the command
buffer, waits before CPU reads, and closes all buffers and the bundle after
queued work completes. Operations are single-dispatch per call (plus a buffer
memory barrier) and do not allocate host heap in the encode path.

```blood
let dev = metal.Device.system_default()?
let ops = nn_metal.Ops.new(dev)?
// ... allocate buffers and create encoder ...
ops.embed(enc, table, x, token, vocab, dim)?
ops.norm_batch(enc, x, weight, y, dim, 1.0e-5f32, batch)?
enc.end()?
// commit, wait, read, then close buffers and ops
```

Dimensions are passed per call; the package contains no model-specific hidden,
vocabulary, feed-forward or convolution sizes. Validated logical tensor views
must be positive and have at most 4,294,967,295 elements. Products are checked
before dispatch so 32-bit GPU indexing cannot overflow. Buffers may be longer
than required; extra elements are ignored. Operands and outputs must be
distinct and non-overlapping unless a method documents an in-place update.

- `Ops.new(dev) -> Ops` compiles the MSL library with fast math disabled and
  keeps the compiled pipelines (embedding single/batch, norm, residual,
  fused residual+norm, conv single/batch, SwiGLU, single-row head, and
  2/4/8/16-row head batch). `Ops.close(move ops)` releases them.
- `embed(ops, enc, table, x, token, vocab, dim)` copies raw BF16 row `token`
  from row-major `[vocab, dim]` into FP32 `x [dim]`. `token < vocab`.
  `embed_row(..., token, vocab, dim, row)` writes the same output to x row
  `row` at byte offset `row * dim * 4`, requiring x to hold `row + 1` rows.
  `embed_batch(..., tokens, vocab, dim, batch)` gathers `batch` in `1..=128`
  token rows into contiguous FP32 rows with one dispatch (bit-identical to
  `embed_row` per row).
- `norm(ops, enc, x, weight, y, dim, eps)` computes
  `y[i] = BF16(weight[i]) * (x[i] * rsqrt(mean(x^2) + eps))` over one FP32 row
  with raw BF16 `weight [dim]`. `eps` must be finite and non-negative.
  `norm_batch(..., dim, eps, batch)` processes `batch` contiguous row-major
  rows, one threadgroup per row. `norm_row(..., dim, eps, row)` reads x row
  `row` and writes only the first FP32 output row `y [dim]` (the caller may
  pass a larger y buffer).
- `residual(ops, enc, x, branch, weight, dim, eps)` updates FP32 x in place:
  `x[i] += BF16(weight[i]) * RMSNorm(branch)[i]`. `residual_batch(..., dim,
  eps, batch)` applies the same update to `batch` contiguous rows. x and
  branch must be distinct. `residual_norm_batch(..., post_weight,
  norm_weight, y, dim, eps, batch)` fuses that update with a following
  RMSNorm of x into y in one dispatch, preserving the two-kernel arithmetic
  bit-for-bit.
- `conv(ops, enc, projected, filter, state, y, pos, dim, width)` performs one
  depthwise ring-convolution token step. `projected` is FP32 `[3 * dim]` laid
  out as `[b | c | gate_x]`; `filter` is raw BF16 row-major `[dim, width]`;
  `state` is FP32 `[width, dim]` holding `b * x` in ring slot `pos % width`;
  `y` is distinct FP32 `[dim]`. With tap 0 oldest and tap `width - 1` current:
  `y[ch] = c[ch] * sum_tap filter[ch, tap] * bx[pos - (width - 1) + tap]`.
  `conv_row(..., pos, dim, width, row)` reads projected row `row` (`[row,
  3 * dim]`), writes FP32 y row `row` (`[row, dim]`), and shares the same
  `[width, dim]` state ring. Buffers are bound at the validated row offsets.
  `conv_batch(..., pos, dim, width, batch)` applies consecutive rows
  `pos..pos+batch-1` in one dispatch (width 7 filtered) while preserving the
  sequential causal ring order and final state; batch 1 routes to `conv_row`.
- `swiglu(ops, enc, w1, w3, y, dim)` computes `y = silu(w1) * w3` over FP32
  `dim` elements using `precise::exp` and the sign-stable branch. The batched
  variant is `swiglu_batch(..., dim, batch)` over `batch` contiguous rows
  (`batch * dim` elements).
- `head(ops, enc, x, table, logits, vocab, dim)` computes logits `[vocab]` by
  dotting FP32 `x` with each raw FP16 row of row-major `table [vocab, dim]`,
  with FP32 accumulation of each row in its own SIMD group and eight rows per
  threadgroup. x may be a larger buffer (for example a batched norm output);
  only the first `dim` elements are read. `logits` is FP32 `[vocab]`.
- `head_batch(ops, enc, x, table, logits, vocab, dim, batch)` scores row-major
  FP32 `x [batch, dim]` against the shared raw FP16 `table [vocab, dim]` into
  row-major FP32 `logits [batch, vocab]`. Every output row is bit-identical to
  `head` called on that input row (same lane accumulation order, tail handling
  and `simd_sum` reduction). It reuses each `half4` weight read in registers
  across fixed unrolled 2/4/8/16-row specializations selected for the batch
  size, with one dispatch; batches above 16 tile over the grid in 16-row
  chunks and batches of one use the single-row pipeline. It requires `batch > 0`
  and checks both `batch * dim` and `batch * vocab` against 32-bit indexing.


## Affine Q4 TensorOps projections (`Q4`)

`Q4.new(dev) -> Q4` compiles four additional pipelines with fast math disabled:
a BF16-to-affine-Q4 packer, an FP32-to-BF16 activation caster padded to 16 rows,
and two projection kernels (`p0` sequential and `p1` depth-128 pair pipelined)
built on MetalPerformancePrimitives TensorOps with the winning geometry
**M=16, TileN=256, K=64, 256 threads / 8 SIMD groups, bfloat × uint4b_format →
float**. Compilation uses Metal 4.0 language mode
(`CompileOptions.set_language_version(.V4_0)`), `<metal_tensor>`,
`<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` and
`mpp::tensor_ops`. `Q4.new` fails with `metal.Error` if Metal 4.0/TensorOps or
the platform headers are unavailable (macOS 26 or newer is required by the
Metal shim). `Q4.close(move q)` releases all four pipelines. The Q4 methods
use the same caller-owned encoder contract as `Ops` and do not allocate host
heap in the encode path.

- `q4_weight_bytes(out_dim, in_dim) -> u64` and
  `q4_param_bytes(out_dim, in_dim) -> u64` validate the shape and return the
  packed weight byte size (`out * in / 2`) and the byte size of each of the
  two BF16 parameter arrays (`out * (in / 64) * 2`).
- `pack(q, enc, source, weights, scales, biases, out_dim, in_dim)` reads a
  row-major BF16 weight matrix `source [out_dim, in_dim]` and writes affine Q4
  weights and separate BF16 scales/biases. `out_dim` must be a positive
  multiple of 256, `in_dim` a positive multiple of 64, and `out_dim * in_dim`
  must fit `MAX_ELEMS`. Each 64-value input group computes `min`/`max` in FP32;
  the stored BF16 bias is round-to-nearest-even `min`, the stored BF16 scale is
  `(max - bias)/15`, and each weight is quantized with
  `q = clamp(rint((w - bias) / scale), 0, 15)` (`q = 0` when `scale == 0`).
  Packed weights are unsigned bytes with the even-K nibble in bits 0..3 and
  the odd-K nibble in bits 4..7, laid out as
  `[out_dim/256][in_dim/64][256][32]` bytes (tile, input group, row in tile,
  32 packed bytes along the group). `scales` and `biases` are raw BF16 `u16`
  arrays indexed `[tile][group][row in tile]`.
- `cast_activation(q, enc, x, y, in_dim, batch)` converts row-major FP32
  `x [batch, in_dim]` (`in_dim % 64 == 0`, `batch` 1..16) to round-to-nearest-
  even BF16 into `y [16, in_dim]`, zeroing rows `batch..15`. The output is
  **always padded to 16 rows**, including for `batch <= 8` (the batch≤8 → pad
  16 trick that feeds the M=16 TensorOps geometry); `y` must hold
  `16 * in_dim * 2` bytes.
- `project(q, enc, activation, weights, scales, biases, output, batch,
  out_dim, in_dim)` computes FP32 row-major
  `output [batch, out_dim] = activation * dequant(weights)`. The activation
  buffer is the 16-row padded BF16 output of `cast_activation`. Each output
  column uses the affine group-64 identity
  `sum_g ((sum_{k in g} x[k] q[k]) * scale[g] + (sum_{k in g} x[k]) * bias[g])`.
  It uses `matmul2d_descriptor(16, 256, 64, false, true, false)` with
  `execution_simdgroups<8>` and FP32 cooperative accumulation over 16×256
  tiles (weight tensor `dextents{64, 256}`, strides `{1, 64}`). One dispatch
  (`grid = out_dim / 256`, 256 threads) covers batch 1..16 and writes only
  rows `row < batch` into the validated `batch * out_dim` FP32 output buffer;
  rows `batch..15` of the M=16 tile are never stored. `p1` keeps two
  cooperative partial accumulators for each pair of 64-input groups
  (depth-128 pipelining, matching `dflash_q4_mpp.h`); `Q4.project` selects
  `p1` when `out_dim <= 2048` (for example 512×2048, 2048×2048, 2048×6144,
  2048×10240) and `p0` otherwise (6144×2048, 128000×2048).
- `batch` must be 1..16 and all buffer lengths are checked before encoding;
  `out_dim`, `in_dim`, `batch * in_dim`, `batch * out_dim`, `16 * in_dim`, and
  `out_dim * in_dim` are validated against `MAX_ELEMS` as applicable. Source,
  packed weights, scales, biases, activation, and output buffers must be
  distinct and non-overlapping. Packing, activation casting, and projection
  are one dispatch each plus a buffer memory barrier.

`MAX_ELEMS` is exported as `nn_metal.MAX_ELEMS`.

## Layout, validation and limits

- FP32 activation buffers are row-major; lengths are checked in bytes before
  any pipeline or buffer binding is changed. Successful row-oriented methods
  use sub-buffer offsets (`row * stride * 4` bytes) plus a bounds check against
  the full contiguous buffer, or dispatch one row per threadgroup for batched
  norm/residual and a flat contiguous dispatch for batched SwiGLU. `head_batch`
  uses one 2D dispatch with eight vocabulary rows per threadgroup in x and a
  batch tile in y.
- BF16 weights are raw little-endian `u16` words interpreted as the upper half
  of an IEEE FP32 word. FP16 tables are raw Metal `half` values read as `half4`
  when `dim` is a multiple of four and with scalar half loads otherwise; no
  alignment assumption is made for arbitrary widths. `head_batch` uses aligned
  vector loads for aligned dimensions, scalar-constructed `float4` loads for
  unaligned row strides, and scalar tail terms for the remaining lanes.
- Each operation uses 256 threads per threadgroup and validated SIMD-32
  pipelines. Kernel loops use `ulong` indices to avoid counter wrap near
  `UINT32_MAX`. `norm` and `residual` use `precise::rsqrt` with the caller's
  epsilon; `swiglu` uses `precise::exp`; fast math is disabled for the library.
- Validation failures fail with `metal.Error` before encoding that dispatch,
  leaving the encoder usable for later calls. Host encode methods keep fixed
  stack parameter blocks; no heap allocation is required per successful encode
  (covered by a `@budget(max_heap_allocs: 0)` test).
- Buffers must be at least the required byte size; longer buffers are accepted.
  Batch and row methods require row-major contiguous storage and reject views
  that would exceed 32-bit element indexing. The caller is responsible for
  ordering stateful `conv`/`conv_row` calls and not pairing distinct weights.
- Q4 pack/cast/project use the same `metal.Error` validation style; pack and
  projection reject non-multiple-of-256 outputs, non-multiple-of-64 inputs,
  batches outside 1..16, and undersized buffers (including activation/cast
  buffers shorter than 16 rows) before changing encoder state. The Q4 packer
  and projection use explicit BF16 round-to-nearest-even and `ulong` offsets;
  projection outputs FP32 directly without a final BF16 store.
- The API is single-token primitives plus contiguous row batches; it does not
  implement model execution, attention, quantization or checkpoint loading.

## Tests

`nn_metal/nn_metal_tests.blood` compares every operation, including row and
batched entry points, against independent CPU references on odd and boundary
shapes: BF16 embedding, RMSNorm and residual (single, batched, row view, varied
eps), sign-changing SwiGLU, multi-step ring convolution wrap and row offsets,
batch coverage for `embed_batch` across 1..128 tokens with untouched-row
sentinels, `residual_norm_batch` bit-for-bit against `residual_batch` followed
by `norm_batch`, and `conv_batch` bit-for-bit against sequential `conv_row`
for widths 7 and 5 including ring wrap, plus their validation rejections,
FP16 head for aligned/unaligned widths and partial row groups, bit-for-bit
`head_batch` parity with per-row `head` across 1/2/3/4-row, 8/16-row tiles and
larger tiled batches with every width tail remainder, validation errors, and a
zero-host-allocation encode path. `nn_metal/q4_tests.blood` adds GPU tests for
the affine Q4 primitive: an exact known matrix with explicit nibble-order and
tile/group layout byte checks, bit-exact pack comparison against an independent
CPU packer on random BF16 weights, dequantization error bounds, FP32 projection
comparison against a dequantized CPU reference across one/two/eight groups,
group counts not divisible by four, multiple output tiles, both p1
(`out_dim <= 2048`) and p0 (`out_dim > 2048`, including 2304×192) paths, and
batches 1/3/5/7/8/9/13/16, BF16 tie-to-even activation casting with 16-row
padding (batch 4 and 11) and tail columns, output-row sentinel bounds over
rows `batch..16`, rejection of invalid dimensions/batches/8-row activation
buffers, and a zero-host-allocation encode path.

## Benchmark

`bench/main.blood` (package `q4bench`) is a paired microbenchmark for the Q4
projection (M=16 / TileN=256, p1 for `out_dim <= 2048` and p0 above) against
the scalar `compact_mul` kernel used by the current draft baseline on Apple M5.
It prepares synthetic finite weights for both layouts on the GPU, casts one
16-row padded activation, checks output sanity, and reports the median of
9 interleaved GPU-timestamp samples (3 warmups) for batches 4 and 16 over the
draft shapes `512..6144/10240` and the `128000 x 2048` vocabulary head. It
also measures a 512 MiB streaming-read memory ceiling (`stream_read`) and
prints the realized memory traffic bandwidth and ratio to the one-pass memory
floor (MPP reads each weight once for batch 1..16; compact_mul still uses two
8-row blocks for batch 16). Run it with `make bench`; it shares the machine's
GPU and is not part of `make test`.


## Layout

- `nn_metal/package.blood` — package manifest with the pinned Metal dependency.
- `nn_metal/nn_metal.blood` — public `Ops` API, validation and MSL kernels.
- `nn_metal/nn_metal_tests.blood` — GPU-vs-CPU and validation tests.
- `nn_metal/q4_metal.blood` — affine Q4 pack/cast/project API, validation and
  Metal 4 TensorOps kernels.
- `nn_metal/q4_tests.blood` — affine Q4 GPU correctness/contract tests.
- `bench/package.blood`, `bench/main.blood` — Q4 vs compact_mul and memory
  ceiling microbenchmark (`q4bench`).
- `package.lock` — lockfile for the pinned `metal` dependency.
- `workspace.blood`, `Makefile` — workspace and build/test/benchmark entry points.
