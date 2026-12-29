<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ixapta-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/ixapta-logo-light.svg">
    <img alt="Ixapta" src="assets/ixapta-logo-light.svg" width="96">
  </picture>
</p>

# ComfyUI-Ixapta

All-in-one ComfyUI custom-node meta-package for the **Ixapta** video and diffusion transformer acceleration suite.
It registers **14 ComfyUI nodes** across **6 modular packages** under the `Ixapta/*` node menu hierarchy.

- **Partial-install friendly:** install all six packages or only the ones you need. Missing component packages are recorded in `MISSING_PACKAGES` and skipped with a single concise info log.
- **Fail-closed safety:** real import errors inside an installed package always propagate, and duplicate node keys across packages raise `RuntimeError` immediately.
- **Zero import-hook hacks:** no `sys.path` mutation and no `importlib` monkeypatching.

## At-a-Glance Summary (6 Packages / 14 Nodes)

All figures below come directly from each package's published benchmarks. Scope, comparator, hardware, and caveats are noted in each row and detailed per node below.

| Package | Nodes | Primary Use Case | Headline Speedup | Headline VRAM / Memory Savings |
|---|---:|---|---|---|
| [`gguf-gemm`](https://github.com/Ixapta/gguf-gemm) | 2 | Fused GGUF Q4_K / Q6_K / Q8_0 linear layers for Wan 2.2, Flux, SD3.5, HunyuanVideo | **1.27x–2.44x** (median **1.71x**) vs. `ComfyUI-GGUF`, outlier-safe *(RTX 3090, layer-level)*; **1.26x–2.52x** (median **1.58x**) plain INT8 *(L4, layer-level)* | **2.57–21.04 MiB** (RTX 3090) / **6.03–13.65 MiB** (L4) scratch vs. **18–135 MiB** dequantized FP16 weight per layer |
| [`causal-vae3d`](https://github.com/Ixapta/causal-vae3d) | 2 | Zero-seam halo-exact causal 3D video VAE decode (Wan 2.1/2.2, HunyuanVideo, CogVideoX) | **2.61x–3.81x** vs. diffusers `enable_tiling()` *(NVIDIA L4, Wan 2.1 BF16, end-to-end VAE decode)* | **2.51 GB** peak VRAM at 1080p 81f (**3.22x less** than `enable_tiling()` at 8,099 MB; default streaming OOMs) *(L4)* |
| [`hotswap-lora`](https://github.com/Ixapta/hotswap-lora) | 3 | Stacked (up to 8), regional-masked, and lock-free hot-swapped unmerged LoRAs for Wan 2.2, Flux.1/2, SD3.5, HunyuanVideo, LTX-2 | **4.78x–5.61x** vs. PEFT `set_adapters` *(stack)*; **8.65x–18.58x** vs. dense masks *(regional)*; **3.68x** faster cold swap vs. dense merge *(L4, LoRA pass)* | **-59.3% to -63.9%** peak memory vs. PEFT `set_adapters`; **-97.2% (-16.41 GiB)** slab pool vs. 4 merged base copies (480 MB vs. 17,280 MB) *(L4)* |
| [`blocksparse-attn3d`](https://github.com/Ixapta/blocksparse-attn3d) | 2 | Exact 64-token 3D block-sparse video DiT self-attention (70%–90% sparsity) | **3.84x–12.10x** vs. Dense FA2 and **2.20x–3.50x** vs. FlexAttention exact64 *(RTX 3090, Path A)*; **2.95x–9.07x** Path A / up to **13.87x** Path B2 *(L4, attention kernel)* | **-1.88 GB** peak VRAM delta at 720p FP16 with zero register spills *(RTX 3090)* |
| [`slabstream`](https://github.com/Ixapta/slabstream) | 2 | Static VRAM ring-buffer async block streaming for 12B–14B video/image DiTs under tight VRAM caps *(experimental)* | **3.10x–4.67x** vs. naive offload and **1.05x–1.70x** vs. diffusers sync group offload *(L4, synthetic 12B–14B forward step)*; **99.6%** lower MoE handoff stall (+215.7 ms → +0.49 ms) | Fits 12B–14B synthetic workloads inside **10–16 GB VRAM caps** with **0 bytes fragmentation**; IXSB v3 lossless BF16 codec shrinks weights to **0.6710x** at **134.30 GB/s** decode *(L4)* |
| [`fused-lora-bwd`](https://github.com/Ixapta/fused-lora-bwd) | 3 | In-graph NF4 LoRA fine-tuning with fused backward kernels and int8 activation caching *(pre-1.0)* | **1.30x–1.33x** vs. `bnb_nf4` (uncheckpointed) and **1.31x–1.33x** vs. `bnb_nf4_ckpt` (matched checkpointing) *(L4, 4-block Wan / 16-block Flux stacks)* | **-39.3% to -48.7%** peak VRAM vs. `bnb_nf4` (no ckpt); **-50.2% to -54.2%** vs. `bf16_compile` (**-66.1% to -78.0%** with ckpt) *(L4, partial stacks)* |

---

## Per-Node Guide (All 14 Nodes)

### 1. [`gguf-gemm`](https://github.com/Ixapta/gguf-gemm) — `Ixapta/GGUF` (2 Nodes)

#### 1.1 Ixapta GGUF Outlier-Safe Config
- **Node ID:** `IxiGGUFOutlierSafeConfig` · **Category:** `Ixapta/GGUF`
- **Wiring:** `preset`, `rms_threshold` (default `3.5`), `max_threshold` (default `9.0`), `max_outlier_cols` (default `64`) → `config` (`IXAPTA_GGUF_CONFIG`)
- **Use case:** Selects the quantization routing preset (`outlier_safe_default`, `fast_int8_all`, etc.) and outlier guardrails for `IxiGGUFDiTGEMMPatcher`. Wire this in when you want to override Q8_0 routing (`fast_int8_all` enables INT8 on Q8_0 layers instead of the default exact FP16 Path A) or tune outlier thresholds in reference runs.
- **Speedup & memory savings:** Configuration helper node (no standalone kernel benchmark). Configures the outlier-safe path executed by `IxiGGUFDiTGEMMPatcher`, which preserves **1.27x–2.44x (median 1.71x)** layer speedup on RTX 3090 while computing up to 64 large activation channels separately (falling back to exact FP16 Path A if >64 channels exceed thresholds). On Wan 2.2 Q4_K (RTX 3090), outlier safety cuts relative L2 error from **6.42% → 0.49%** (**13.16x** reduction) at 32 channels × 30× scale, **6.38% → 0.05%** at 64 skewed channels × 25×, and **4.54% → 0.05%** on Student-t (df=3) activations (20/20 stress cases ≤1.5% relative L2, ≥0.9999 cosine). *Caveat: the compiled CUDA kernels only support the default threshold values; presets control routing.*

#### 1.2 Ixapta GGUF DiT GEMM Patcher
- **Node ID:** `IxiGGUFDiTGEMMPatcher` · **Category:** `Ixapta/GGUF`
- **Wiring:** `model` (`MODEL`), optional `config` (`IXAPTA_GGUF_CONFIG`), `backend_mode` (default `CUDA_V5_NATIVE`) → `model` (`MODEL`), `report` (`STRING` JSON per-layer route report)
- **Use case:** Drop directly after a ComfyUI-GGUF model loader on RTX 30 series (`sm_86`) or RTX 40 series / L4 (`sm_89`) GPUs to execute packed Q4_K, Q6_K, and Q8_0 DiT linear layers via fused CUDA GEMMs without ever allocating a dequantized FP16 weight matrix in VRAM.
- **Speedup & memory savings:**
  - **Layer-level speedup (RTX 3090 `sm_86`, Wan 2.2 & Flux linear shapes):** **1.27x–2.44x (median 1.71x, 42/42 wins)** vs. `city96/ComfyUI-GGUF` on the default outlier-safe path; plain INT8 achieves **1.37x–2.54x (median 1.76x)** vs. `ComfyUI-GGUF`, **1.27x–2.16x (median 1.59x)** vs. Fast-CUDA-Dequant+cuBLAS, and **1.24x–2.18x (median 1.58x)** vs. Dense FP16 cuBLAS, peaking at **152.8 TF** (`Flux-ffn-up 8192×12288×3072 Q4_K`).
  - **Layer-level speedup (NVIDIA L4 `sm_89`, plain INT8):** **1.26x–2.52x (median 1.58x, 45/45 wins)** vs. `ComfyUI-GGUF`, **1.22x–1.76x (median 1.42x)** vs. Fast-CUDA-Dequant+cuBLAS, and **0.89x–1.61x (median 1.31x, 43/45 wins)** vs. Dense FP16 cuBLAS, peaking at **91.3 TF** (`Wan2.2-attn 4096×5120×5120 Q4_K`).
  - **Temporary VRAM per layer:** **2.57–21.04 MiB** v5 scratch on RTX 3090 (**6.03–13.65 MiB** on L4) vs. **18–135 MiB** for a dequantized FP16 weight matrix.
  - *Scope & caveats:* Linear-layer benchmarks only — not end-to-end iteration speedups (attention, RoPE, LayerNorm, and VAE decode run unchanged). Layers with a LoRA attached automatically fall back to original ComfyUI-GGUF code (inspect `report` to see exact per-layer routes). Default Q8_0 layers run on FP16 Path A unless `fast_int8_all` is selected.

---

### 2. [`causal-vae3d`](https://github.com/Ixapta/causal-vae3d) — `Ixapta/VAE3D` (2 Nodes)

#### 2.1 Wavefront VAE Decode
- **Node ID:** `IxiVAEDecodeWavefront` · **Category:** `Ixapta/VAE3D`
- **Wiring:** `samples` (`LATENT`), `vae` (`VAE`), optional `wavefront_config` (`IXAPTA_VAE3D_CONFIG`), `preset` (`SPEED` / `BALANCED` / `ULTRA_LOW_VRAM_8GB`, default `BALANCED`) → `images` (`IMAGE`)
- **Use case:** Drop-in replacement for ComfyUI's standard/tiled VAE Decode on causal 3D video VAEs (Wan 2.1/2.2 RMSNorm, and HunyuanVideo/CogVideoX two-pass GroupNorm). Computes exact convolution halo rows per horizontal strip so strips join with **zero tiling seams** — eliminating the visible grid artifacts of feathered tiling while preventing OOM at 720p–1080p.
- **Speedup & memory savings (NVIDIA L4 `sm_89`, Wan 2.1 `AutoencoderKLWan` BF16, end-to-end VAE decode vs. diffusers `enable_tiling()`):**
  - **480p 81f** (`enable_tiling()`: 25,466 ms / 1,210 MB; ComfyUI feathered tiled: 23,997 ms / 1,423 MB): `SPEED` (1 strip) **6,993 ms (3.64x)** / 4,151 MB; `BALANCED` (2 strips) **8,335 ms (3.06x)** / 2,381 MB; `ULTRA_LOW_VRAM_8GB` (3 strips) **8,682 ms (2.93x)** / 1,878 MB.
  - **720p 81f** (`enable_tiling()`: 59,432 ms / 2,287 MB; ComfyUI feathered tiled: 55,934 ms / 4,340 MB; diffusers default streaming: 39,704 ms / 10,633 MB): `SPEED` (1 strip) **15,583 ms (3.81x)** / 9,371 MB; `BALANCED` (3 strips) **18,505 ms (3.21x)** / 3,908 MB; `BALANCED` (4 strips) **19,846 ms (2.99x)** / 3,235 MB; `ULTRA_LOW_VRAM_8GB` (6 strips) **22,778 ms (2.61x)** / **2,078 MB (1.10x less VRAM than `enable_tiling()`, 5.12x less than default streaming)**.
  - **720p 121f** (`enable_tiling()`: 89,048 ms / 3,235 MB; default streaming: 60,385 ms / 10,851 MB): `BALANCED` (4 strips) **29,666 ms (3.00x)** / 3,493 MB.
  - **1080p 81f** (`enable_tiling()`: 139,080 ms / 8,099 MB; default streaming: **OOM**): `BALANCED` (6 strips) **43,729 ms (3.18x)** / **5,092 MB (1.59x less VRAM)**; `ULTRA_LOW_VRAM_8GB` (9 strips) **53,015 ms (2.62x)** / **2,512 MB (2.51 GB — 3.22x less VRAM than `enable_tiling()`)**.
  - **Zero-seam fidelity:** BF16 3-strip matches 1-strip at **77.31 dB PSNR** (+43.2 dB over `enable_tiling()` at 34.08 dB vs. untiled); FP32 4-strip matches 1-strip at **127.65 dB** (121.51 dB vs. untiled diffusers).
  - *Scope & caveats:* GPU timings are from Wan 2.1 VAE (96–384 channels) on Modal L4 (Wan 2.2 / HunyuanVideo / CogVideoX two-pass GroupNorm support has no GPU timings yet; Python decoder and ComfyUI nodes have only been tested offline against the NumPy reference). At 480p and most 720p runs, `enable_tiling()` uses less VRAM than `SPEED`/`BALANCED`; 1080p low-VRAM mode moves finished strips to pinned host RAM and was measured on an L4 rather than a physical 8 GB card.

#### 2.2 Wavefront Decode Config
- **Node ID:** `IxiVAEDecodeWavefrontConfig` · **Category:** `Ixapta/VAE3D`
- **Wiring:** `preset`, `num_strips_override` (`0` = preset default), `sub_t` (`0` = preset default), `trunk_residency`, `output_residency`, `norm_strategy` → `wavefront_config` (`IXAPTA_VAE3D_CONFIG`)
- **Use case:** Fine-tunes strip count, temporal sub-chunking (`sub_t`), host-vs-GPU tensor residency (e.g. spilling finished output strips to pinned host RAM), and RMSNorm vs. two-pass GroupNorm normalization when the built-in `SPEED` / `BALANCED` / `ULTRA_LOW_VRAM_8GB` presets are not exact enough for your GPU's remaining VRAM headroom.
- **Speedup & memory savings:** Configuration helper node (no standalone kernel benchmark). Directly controls the speed-vs-VRAM operating point of `IxiVAEDecodeWavefront` — for example, scaling 720p 81f from `SPEED` (1 strip, **3.81x**, 9,371 MB) down to `ULTRA_LOW_VRAM_8GB` (6 strips, **2.61x**, **2,078 MB**) or 1080p 81f from 6 strips (**3.18x**, 5,092 MB) down to 9 strips (**2.62x**, **2,512 MB**).

---

### 3. [`hotswap-lora`](https://github.com/Ixapta/hotswap-lora) — `Ixapta/MultiLoRA` (3 Nodes)

#### 3.1 Multi-LoRA Stack
- **Node ID:** `IxiMultiLoRAStackPatcher` · **Category:** `Ixapta/MultiLoRA`
- **Wiring:** `model` (`MODEL`), optional `pool` (`HOTSWAP_POOL`), `lora_stack` (`LORA_STACK`), `target_suffixes`, `rank_policy` (default `PAD_TO_8`), `lora_1..8` & `strength_1..8` → `MODEL`
- **Use case:** Stack up to **8 unmerged LoRAs** per DiT linear layer (or bind an active `HOTSWAP_POOL`) without merging them into the base weights. Keeps quantized FP8 / INT4 / NF4 base weights intact and avoids duplicating base weights across prompts or requests on Wan 2.2, Flux.1/Flux.2, SD3.5, HunyuanVideo, and LTX-2.
- **Speedup & memory savings (NVIDIA L4 `sm_89`, CUDA 12.4, PyTorch 2.6.0, Triton 3.2.0, synthetic weights):**
  - **vs. PEFT 0.14.0 `set_adapters` (LoRA pass without base layer):** **4.78x–5.61x faster** and **-59.3% to -63.9% peak memory**:
    - Wan 2.2 FFN (`M=8192, K=4`): 4.157 ms vs. 19.893 ms (**4.78x** vs. `set_adapters`, **5.61x** vs. merge), **827.6 MB vs. 2,033.9 MB (-59.3%)**.
    - Flux FFN (`M=16384, K=4`): 7.098 ms vs. 36.236 ms (**5.10x** vs. `set_adapters`, **1.69x** vs. merge), **949.5 MB vs. 2,626.9 MB (-63.9%)**.
    - Wan 2.2 Attn (`M=8192, K=8`): 3.294 ms vs. 18.473 ms (**5.61x** vs. `set_adapters`, **5.89x** vs. merge), **608.7 MB vs. 1,616.0 MB (-62.3%)**.
  - **Batched / stacked multi-LoRA (Workload A, LoRA pass):** **1.39x–6.23x** vs. PyTorch loop (up to **5.73x** on Wan 2.2 FFN `K=4` stack and **6.23x** on Flux FFN `K=4` stack), **1.10x–1.72x** vs. compiled BMM, and **1.08x–2.55x** vs. Triton SGMV.
  - **With base layers (Workload C, 20 Flux blocks / 80 layers, 4 × rank-32 LoRAs):** **401.89 ms** vs. **424.06 ms** loop step (**1.06x** full block-stack step; **1.43x** on the LoRA portion; base step without LoRA is 350.66 ms).
  - *Scope & caveats:* Kernel ranks must be multiples of 8 (`PAD_TO_8` pads others with zeros). LoRAs run as an epilogue after the base layer rather than fusing into its GEMM (which preserves FP8/INT4/NF4 bases). Published tables are from the research kernel pending packaged-wheel GPU re-verification.

#### 3.2 Regional LoRA Mask Couple
- **Node ID:** `IxiRegionalLoRAMaskCouple` · **Category:** `Ixapta/MultiLoRA`
- **Wiring:** `model` (`MODEL`), `masks` (`MASK`), `grid_height`, `grid_width`, optional `frames` (default `1` for images; set >1 for 3D video), `prefix_tokens`, plus `pool`/`lora_stack`/`lora_1..8` & `strength_1..8` → `MODEL`, `REGIONAL_PLAN`
- **Use case:** Assign distinct character, object, or style LoRAs to separate soft or overlapping spatial masks across 2D Flux images or 3D Wan video token grids (up to 64 distinct mask overlap groups) in a single unmerged pass, without splitting generations or running separate dense masked passes.
- **Speedup & memory savings (NVIDIA L4 `sm_89`, Workload B — soft overlapping masks, LoRA pass without base layer):**
  - **8.65x–18.58x faster than dense masks** and **4.25x–7.72x faster than gather/scatter**:
    - Flux 1024 (`M=4096, K=4` regions, BF16): **1.663 ms** (**8.65x** vs. dense 14.389 ms; **4.25x** vs. gather/scatter 7.076 ms).
    - Flux 1024 (`M=4096, K=8` regions, BF16): **1.664 ms** (**17.16x** vs. dense 28.558 ms; **6.30x** vs. gather/scatter 10.488 ms).
    - Wan 2.2 Video (`M=16384, K=4` regions, BF16): **2.897 ms** (**9.00x** vs. dense 26.068 ms; **5.40x** vs. gather/scatter 15.645 ms).
    - Wan 2.2 Video (`M=16384, K=8` regions, FP16): **2.798 ms** (**18.58x** vs. dense 51.981 ms; **7.72x** vs. gather/scatter 21.595 ms).
  - **Memory:** Executes on the same unmerged fused multi-LoRA path (no base-weight cloning; see `IxiMultiLoRAStackPatcher` for -59.3% to -63.9% vs. PEFT `set_adapters`). *Caveat: supports at most 64 distinct token mask overlap groups.*

#### 3.3 Hot-Swap LoRA Pool
- **Node ID:** `IxiHotSwapLoRAPool` · **Category:** `Ixapta/MultiLoRA`
- **Wiring:** `model` (`MODEL`), optional existing `pool` (`HOTSWAP_POOL`), `max_rank` (default `32`), `num_adapters` (default `4`), plus `lora_stack`/`lora_1..8` & `strength_1..8` → `HOTSWAP_POOL`
- **Use case:** Allocates a double-buffered, lock-free GPU slab pool and stages/commits new LoRA adapters directly on the compute stream so multi-shot or batch-serving workflows can swap LoRA sets between generations without reloading or re-merging base DiT weights. Wire its `HOTSWAP_POOL` output into `IxiMultiLoRAStackPatcher` or `IxiRegionalLoRAMaskCouple`.
- **Speedup & memory savings (NVIDIA L4 `sm_89`, Workload C — 20 Flux blocks / 80 layers, 4 requests × rank-32 LoRA):**
  - **VRAM savings:** **480 MB** slab pool vs. **17,280 MB** (computed) for 4 separate merged base-weight copies — **-97.2% (-16.41 GiB)**.
  - **Cold swap latency:** **20.52 ms p50 / 20.58 ms p99** vs. **75.45 ms p50 / 75.50 ms p99** dense merge (**3.68x faster**).
  - **Atomic commit stall:** **3.072 µs p50 / 4.096 µs p99** (near CUDA timer resolution).
  - *Scope & caveats:* Staging/pool management node whose runtime execution happens inside `IxiMultiLoRAStackPatcher` or `IxiRegionalLoRAMaskCouple`. A live swap copies 240 MB over PCIe into active GDDR6, adding **+3.0%** to that single step (**414.14 ms** vs. **401.89 ms** steady-state).

---

### 4. [`blocksparse-attn3d`](https://github.com/Ixapta/blocksparse-attn3d) — `Ixapta/Attention` (2 Nodes)

#### 4.1 Ixapta 3D Block-Sparse Mask Config
- **Node ID:** `IxiBlockSparse3DMaskConfig` · **Category:** `Ixapta/Attention`
- **Wiring:** `mask_family` (e.g. `STA`), `routing` (default `online_tile_pooled`), `sparsity_target` (default `0.8`), optional `grid_t`/`grid_h`/`grid_w`, `block_t`/`block_h`/`block_w` (default `1×8×8` = 64 tokens), `precision`, `backend` → `bsa_config` (`BSA3D_CONFIG`)
- **Use case:** Configures the 3D spatiotemporal sparsity pattern, online tile-pooled routing, block shape, precision, and target sparsity (e.g., 70%–90%) for long video self-attention before feeding `bsa_config` into `IxiBlockSparse3DAttentionPatcher`.
- **Speedup & memory savings:** Configuration helper node (no standalone kernel benchmark). Sets the sparsity fraction `s` that drives the attention-kernel speedup (`Sparsity Factor 1/(1-s) × Kernel Efficiency`) executed by `IxiBlockSparse3DAttentionPatcher` — scaling Path A dense speedup on RTX 3090 from **3.87x–4.03x** at 70% sparsity up to **11.97x–12.10x** at 90% sparsity.

#### 4.2 Ixapta 3D Block-Sparse Attention Patcher
- **Node ID:** `IxiBlockSparse3DAttentionPatcher` · **Category:** `Ixapta/Attention`
- **Wiring:** `model` (`MODEL`), `bsa_config` (`BSA3D_CONFIG`), optional `block_name`, `block_number`, `transformer_index`, `min_seq_len` (default `256`) → `patched_model` (`MODEL`)
- **Use case:** Wire between your video DiT model loader and sampler to accelerate long unmasked 3D self-attention sequences (480p/720p video grids) over retained 64-token blocks via ComfyUI's `attn1` and `optimized_attention_override` hooks, while automatically delegating cross-attention, masked calls, or short sequences (`< min_seq_len`) to the prior attention backend.
- **Speedup & memory savings (Attention-kernel benchmarks, FP16, 24-head Medium 16k & 40-head 480p/720p video profiles):**
  - **RTX 3090 (`sm_86`, `PathA_f16pv_fast`):** Across both precisions and video workloads, **3.84x–12.10x vs. Dense FA2** and **2.20x–3.50x vs. FlexAttention exact64**:
    - **480p FP16** (Dense FA2 298.302 ms; Flex exact64 197.042 / 147.865 / 86.199 ms): **4.03x** at 70% (74.058 ms), **6.08x** at 80% (49.055 ms), **12.10x** at 90% (24.652 ms).
    - **720p FP16** (Dense FA2 1,642.031 ms; Flex exact64 946.923 / 649.754 / 365.771 ms): **3.87x** at 70% (424.499 ms), **5.87x** at 80% (279.898 ms), **11.97x** at 90% (137.175 ms).
    - **Peak VRAM delta (RTX 3090):** **-1.88 GB** at 720p FP16 with zero register spills.
  - **NVIDIA L4 (`sm_89`, Path A / B1 / B2 vs. Dense FA2 / FlexAttention comparators; 4/4 `compute-sanitizer` clean):**
    - **Medium 16k FP16** (Dense FA2 53.031 ms): Path A **2.95x / 4.23x / 7.82x** at 70% / 80% / 90% (17.963 / 12.54 / 6.782 ms); Path B2 reaches **13.157 / 9.504 / 6.275 ms** (**4.03x–8.45x**).
    - **480p FP16** (Dense FA2 359.074 ms): Path A **3.01x / 4.42x / 8.63x** (119.481 / 81.221 / 41.604 ms); Path B2 reaches **75.852 / 54.031 / 31.697 ms** (**4.73x–11.33x**).
    - **720p FP16** (Dense FA2 1,960.37 ms): Path A **3.08x / 4.59x / 9.07x** (636.569 / 427.478 / 216.222 ms); Path B2 reaches **378.679 / 259.827 / 141.336 ms** (**5.18x–13.87x**).
  - *Scope & caveats:* Attention-kernel timings (not end-to-end diffusion steps). Native fast path is scoped to `HEAD_DIM=128` (FP16/BF16); Path B1 FP8 QK is opt-in on `sm_89+`; visual quality metrics (PSNR/LPIPS/VBench/FVD) on real video diffusion checkpoints remain pending for v1.0.

---

### 5. [`slabstream`](https://github.com/Ixapta/slabstream) — `Ixapta/SlabStream` (2 Nodes)

#### 5.1 SlabStream VRAM Config
- **Node ID:** `SlabStreamVRAMConfig` · **Category:** `Ixapta/SlabStream`
- **Wiring:** `vram_budget_gb` (default `12.0`), `activation_reserve_gb` (default `1.6`), `ring_depth` (default `3`, range `2–8`), `residency`, `lora_policy`, `micro_slab_mode` → `SLABSTREAM_CONFIG`
- **Use case:** Explicitly caps GPU VRAM usage, reserves activation headroom, chooses ring-buffer staging depth, and sets resident vs. copacked LoRA storage policy before handing the config to `SlabStreamModelPatcher`.
- **Speedup & memory savings:** Configuration helper node (no standalone kernel benchmark). Defines the strict VRAM envelope (**10–16 GB caps** tested on 12B–14B synthetic models) and static ring-buffer geometry that let `SlabStreamModelPatcher` stream blocks with **0 bytes of VRAM fragmentation**.

#### 5.2 SlabStream Model Patcher
- **Node ID:** `SlabStreamModelPatcher` · **Category:** `Ixapta/SlabStream`
- **Wiring:** `model` (`MODEL`), optional `slabstream_config` (`SLABSTREAM_CONFIG`), `vram_budget_gb` (default `12.0`) → `MODEL`
- **Use case:** Runs large 12B–14B+ video or image DiTs (supporting FP8, packed FP4, INT8, BF16, FP16, and FP32 storage) on VRAM-constrained GPUs by cloning a private module tree and streaming blocks asynchronously through a preallocated static VRAM ring buffer (overlapping PCIe transfers with compute and avoiding ComfyUI's eager per-weight pinning). Apply **after** loading LoRA adapters.
- **Speedup & memory savings (NVIDIA L4 `sm_89`, archived synthetic workloads — Experimental / Research Preview):**
  - **Video 14B (`S=2048`), 12 GB VRAM cap:** **1,419.69 ms/step** — **4.43x faster vs. naive offload**, **1.61x faster vs. diffusers synchronous group offload**.
  - **Video 14B (`S=2048`), 16 GB VRAM cap:** **1,346.16 ms/step** — **4.67x faster vs. naive**, **1.70x faster vs. diffusers**.
  - **Video 14B (`S=4096`), 12 GB VRAM cap:** **2,454.68 ms/step** — **3.10x faster vs. naive**, **1.05x faster vs. diffusers** (+3.9% above floor).
  - **Image 12B (`1024×1024`), 10 GB VRAM cap:** **1,627.86 ms/step** — **3.82x faster vs. naive**, **1.35x faster vs. diffusers** (+7.7% above floor).
  - **Video MoE handoff stall:** predictive prefetch cuts stall from **+215.7 ms (reactive) → +0.49 ms (predictive)** (**99.6% reduction**).
  - **Lossless BF16 weight compression (IXSB v3):** **0.6710x** compressed/raw size (~32.9% smaller) at **134.30 GB/s** decode with **zero bit errors**.
  - **Exactness & hygiene:** **0.0 max absolute error**, **0 bytes fragmentation**, 4/4 `compute-sanitizer` CLEAN.
  - *Scope & caveats:* Experimental / Research Preview (`CONDITIONAL-GO`). All figures are from synthetic workloads on Modal L4; real Hugging Face / ComfyUI checkpoint parity, physical 12–16 GB cards with desktop/WDDM overhead, and head-to-head comparisons vs. ComfyUI Dynamic VRAM and Kijai block-swap are still pending before launch.

---

### 6. [`fused-lora-bwd`](https://github.com/Ixapta/fused-lora-bwd) — `Ixapta/LoRA Training` (3 Nodes)

#### 6.1 Ixapta LoRA ModelPatcher
- **Node ID:** `IxiLoRABwdModelPatcher` · **Category:** `Ixapta/LoRA Training`
- **Wiring:** `model` (`MODEL`), `rank` (default `16`), `alpha` (default `16.0`), `backend_mode` (`V4BackendMode`) → `MODEL`, `IXAPTA_LORA_PATCH`
- **Use case:** Prepares a loaded frozen NF4/DiT model for in-ComfyUI LoRA fine-tuning by patching eligible linear layers (whose `d_in` and `d_out` are multiples of 64) into swizzled 64×64 NF4-brick fused forward/backward LoRA adapters with int8 activation caching.
- **Speedup & memory savings:** Setup/patching node (no standalone inference speedup). Enables the single-copy NF4 forward/backward weight reuse and int8 activation cache that power the **1.30x–1.33x** training speedup and **-39.3% to -54.2%** peak VRAM savings measured in `IxiLoRABwdTrainStep`. *Caveat: layers whose `d_in` or `d_out` is not a multiple of 64 are skipped without LoRA; reload the model to change rank.*

#### 6.2 Ixapta LoRA TrainStep
- **Node ID:** `IxiLoRABwdTrainStep` · **Category:** `Ixapta/LoRA Training`
- **Wiring:** `patch` (`IXAPTA_LORA_PATCH`), `noisy` (`LATENT`), `target` (`LATENT`), `timestep` (default `500.0`), `conditioning` (`CONDITIONING`), `learning_rate` (default `1e-4`) → `IXAPTA_LORA_PATCH`, `FLOAT` (MSE loss)
- **Use case:** Executes one in-graph MSE LoRA training step inside ComfyUI (temporarily exiting ComfyUI's `inference_mode` and cloning inference tensors for autograd) using fused NF4 backward kernels that avoid recomputing activations by keeping `X` as int8.
- **Speedup & memory savings (NVIDIA L4 `sm_89`, 72 W, CUDA 12.6, PyTorch 2.6, bitsandbytes 0.51.0, peft 0.22.0 — partial transformer stacks):**
  - **Wan 2.2 14B (4 blocks):**
    - `ixapta_v4` (**431.76 ms/step**, **2,258.1 MB**): **1.30x faster** and **-39.3% VRAM** vs. `bnb_nf4` (560.83 ms, 3,719.8 MB); **1.05x** *(treat as tie)* and **-50.2% VRAM** vs. `bf16_compile` (454.88 ms, 4,532.0 MB); **1.81x faster** (+22.4% VRAM) vs. `bnb_nf4_ckpt` (781.02 ms, 1,844.6 MB).
    - `ixapta_v4_ckpt` (**597.86 ms/step**, **1,537.5 MB**): **1.31x faster** and **-16.6% VRAM** vs. `bnb_nf4_ckpt` (matched checkpointing); **-58.7% VRAM** (0.94x speed) vs. `bnb_nf4`; **-66.1% VRAM** (0.76x speed) vs. `bf16_compile`.
  - **Flux.1-Dev 12B (16 blocks):**
    - `ixapta_v4` (**909.67 ms/step**, **4,631.6 MB**): **1.33x faster** and **-48.7% VRAM** vs. `bnb_nf4` (1,211.68 ms, 9,021.6 MB); **1.06x** *(treat as tie)* and **-54.2% VRAM** vs. `bf16_compile` (961.32 ms, 10,122.3 MB); **1.84x faster** (+110.4% VRAM) vs. `bnb_nf4_ckpt` (1,669.63 ms, 2,201.0 MB).
    - `ixapta_v4_ckpt` (**1,255.61 ms/step**, **2,225.2 MB**): **1.33x faster** (+1.1% VRAM) vs. `bnb_nf4_ckpt` (matched checkpointing); **-75.3% VRAM** (0.97x speed) vs. `bnb_nf4`; **-78.0% VRAM** (0.77x speed) vs. `bf16_compile`.
  - **Correctness:** Gradient cosine similarity ≥**0.99994** (linear/QKV) and ≥**0.99981** (FFN); 10-step AdamW relative loss diff ≤**0.001914**; 0 `compute-sanitizer` errors; 0 register spills across 15 kernels.
  - *Scope & caveats:* Pre-1.0 (`0.1.0`). All numbers are from partial stacks on one L4, not full models or other GPUs (built for `sm_86/89/90/120`, benchmarked only on `sm_89`). Treat the 1.05x/1.06x margins over `bf16_compile` as a tie until variance/IQR is recorded. `IxiLoRABwdTrainStep` updates weights with plain SGD per node call.

#### 6.3 Ixapta LoRA ExportSafetensors
- **Node ID:** `IxiLoRABwdExportSafetensors` · **Category:** `Ixapta/LoRA Training`
- **Wiring:** `patch` (`IXAPTA_LORA_PATCH`), `filename` (default `ixapta_lora`), `adapter_format` (`PEFT_DIFFUSERS`, `AI_TOOLKIT`, `MUSUBI_TUNER`, `KOHYA_SS`) → `STRING` (saved `.safetensors` path; `OUTPUT_NODE = True`)
- **Use case:** Saves the trained LoRA adapter from `IxiLoRABwdTrainStep` directly into ComfyUI's output directory as a portable `.safetensors` file ready for ComfyUI, Diffusers/PEFT, AI-Toolkit, Musubi Tuner, or Kohya SS.
- **Speedup & memory savings:** Export helper node (no standalone kernel benchmark). Completes the `fused-lora-bwd` training graph and outputs standard `.safetensors` adapters that can immediately be loaded into `hotswap-lora` nodes for **4.78x–5.61x** faster unmerged inference.

---

## Recommended Workflow Combos

- **Fast long-video generation on 24 GB cards (RTX 3090 / 4090) with GGUF models:** Wire `ComfyUI-GGUF Loader` → `Ixapta GGUF Outlier-Safe Config` + `Ixapta GGUF DiT GEMM Patcher` (1.71x median layer speedup, 2.57–21.04 MiB scratch) → `Ixapta 3D Block-Sparse Mask Config` + `Ixapta 3D Block-Sparse Attention Patcher` (3.84x–12.10x attention speedup, -1.88 GB peak VRAM at 720p) → Sampler → `Wavefront VAE Decode` (2.61x–3.81x faster zero-seam decode; 2.51 GB peak VRAM at 1080p 81f in `ULTRA_LOW_VRAM_8GB`). *(Note: if you attach LoRAs to GGUF layers, `IxiGGUFDiTGEMMPatcher` automatically falls back to ComfyUI-GGUF on those layers.)*
- **12B–14B video/image models under tight 10–16 GB VRAM budgets:** Load a full-precision/FP8/FP4 model (and any LoRAs first), then wire `SlabStream VRAM Config` + `SlabStream Model Patcher` (3.10x–4.67x vs. naive offload, 0 bytes fragmentation) → `Ixapta 3D Block-Sparse Attention Patcher` → Sampler → `Wavefront Decode Config` + `Wavefront VAE Decode` (`ULTRA_LOW_VRAM_8GB`).
- **Multi-character / multi-style regional video & rapid shot switching:** Stage character/style adapters once via `Hot-Swap LoRA Pool` (-97.2% VRAM vs. 4 merged base copies, 3.07 µs commit stall) → connect to `Regional LoRA Mask Couple` (8.65x–18.58x vs. dense masks across 2D Flux or 3D Wan token grids) or `Multi-LoRA Stack` (4.78x–5.61x vs. PEFT `set_adapters`, up to 8 LoRAs) → pair with `Wavefront VAE Decode` for seamless video output.
- **In-ComfyUI LoRA fine-tuning → instant unmerged inference:** Wire `Ixapta LoRA ModelPatcher` → `Ixapta LoRA TrainStep` (1.30x–1.33x faster and -39.3% to -48.7% VRAM vs. `bnb_nf4` on L4 partial stacks) → `Ixapta LoRA ExportSafetensors`, then feed the exported `.safetensors` directly into `Multi-LoRA Stack` or `Hot-Swap LoRA Pool` without restarting ComfyUI or merging base weights.

---

## Installation

Needs **Python 3.12+** in the Python environment used by ComfyUI.

### 1. ComfyUI Manager

1. Open **ComfyUI Manager -> Install via Git URL** (or search **ComfyUI-Ixapta** in the ComfyUI Registry).
2. Enter:
   ```text
   https://github.com/Ixapta/ComfyUI-Ixapta
   ```
3. Restart ComfyUI.

### 2. Manual `git clone` into `ComfyUI/custom_nodes`

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/Ixapta/ComfyUI-Ixapta.git
```

Then install all six backend packages into ComfyUI's Python environment (either from PyPI via `requirements.txt` or directly from GitHub):

```bash
# From PyPI (all 6 packages)
pip install -r ComfyUI-Ixapta/requirements.txt

# Or directly from GitHub (install all, or pick only the packages you need)
pip install \
  git+https://github.com/Ixapta/gguf-gemm.git \
  git+https://github.com/Ixapta/causal-vae3d.git \
  git+https://github.com/Ixapta/hotswap-lora.git \
  git+https://github.com/Ixapta/blocksparse-attn3d.git \
  git+https://github.com/Ixapta/slabstream.git \
  git+https://github.com/Ixapta/fused-lora-bwd.git
```

### 3. `pip install` (Meta-Package & Selective Extras)

```bash
# Full suite
pip install "comfyui-ixapta[all]"

# Or select specific components
pip install "comfyui-ixapta[gguf,vae3d,attention]"
```

Available extras: `gguf`, `vae3d`, `multilora`, `attention`, `slabstream`, `lora-bwd`, `all`.

## Inspecting Loaded Packages

At runtime, `ComfyUI-Ixapta` exports `LOADED_PACKAGES`, `MISSING_PACKAGES`, `PACKAGE_SPECS`, `NODE_CLASS_MAPPINGS`, and `NODE_DISPLAY_NAME_MAPPINGS` so workflows and diagnostics can inspect which component packages are active without probing internal state.

## License

MIT — Copyright (c) 2026 Ixapta. See [LICENSE](LICENSE).
