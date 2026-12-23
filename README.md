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
  keeps the ten compiled pipelines (embedding, norm, residual, conv, SwiGLU,
  single-row head, and 2/4/8/16-row head batch). `Ops.close(move ops)` releases
  them.
- `embed(ops, enc, table, x, token, vocab, dim)` copies raw BF16 row `token`
  from row-major `[vocab, dim]` into FP32 `x [dim]`. `token < vocab`.
  `embed_row(..., token, vocab, dim, row)` writes the same output to x row
  `row` at byte offset `row * dim * 4`, requiring x to hold `row + 1` rows.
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
  branch must be distinct.
- `conv(ops, enc, projected, filter, state, y, pos, dim, width)` performs one
  depthwise ring-convolution token step. `projected` is FP32 `[3 * dim]` laid
  out as `[b | c | gate_x]`; `filter` is raw BF16 row-major `[dim, width]`;
  `state` is FP32 `[width, dim]` holding `b * x` in ring slot `pos % width`;
  `y` is distinct FP32 `[dim]`. With tap 0 oldest and tap `width - 1` current:
  `y[ch] = c[ch] * sum_tap filter[ch, tap] * bx[pos - (width - 1) + tap]`.
  `conv_row(..., pos, dim, width, row)` reads projected row `row` (`[row,
  3 * dim]`), writes FP32 y row `row` (`[row, dim]`), and shares the same
  `[width, dim]` state ring. Buffers are bound at the validated row offsets.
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
- The API is single-token primitives plus contiguous row batches; it does not
  implement model execution, attention, quantization or checkpoint loading.

## Tests

`nn_metal/nn_metal_tests.blood` compares every operation, including row and
batched entry points, against independent CPU references on odd and boundary
shapes: BF16 embedding, RMSNorm and residual (single, batched, row view, varied
eps), sign-changing SwiGLU, multi-step ring convolution wrap and row offsets,
FP16 head for aligned/unaligned widths and partial row groups, bit-for-bit
`head_batch` parity with per-row `head` across 1/2/3/4-row, 8/16-row tiles and
larger tiled batches with every width tail remainder, validation errors, and a
zero-host-allocation encode path. Tests are correctness/contract tests, not
benchmarks.

## Layout

- `nn_metal/package.blood` — package manifest with the pinned Metal dependency.
- `nn_metal/nn_metal.blood` — public `Ops` API, validation and MSL kernels.
- `nn_metal/nn_metal_tests.blood` — GPU-vs-CPU and validation tests.
- `package.lock` — lockfile for the pinned `metal` dependency.
- `workspace.blood`, `Makefile` — workspace and build/test entry points.
