# Qwen4-35B-A3B on a single RTX 5090

The Linux x86-64 port starts from the [GB10 Qwen4 release at 90a49a5a](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10/commit/90a49a5a0d329b6206ccd728e6a4f7e2a318bff6). The GitHub fork's parent is [Wallawalla47/Infernix](https://github.com/Wallawalla47/Infernix). Implementation commits 17bba5084 through 7a2982a59 change 34 files relative to the GB10 release, with 1,321 insertions and 143 deletions. Most additions restore the prior Infernix AVX kernels from the parent of df1e62a7. The CUDA kernel toolkit has no changes in this port.

## Platform changes

| Area | Change |
| --- | --- |
| Build | Added an SM120a preset and selected system libjpeg on x86-64. The native Spark build uses SM121a and its pinned ARM library. |
| CPU experts and transfers | Restored AVX2, AVX-VNNI and AVX-512 VNNI dispatch alongside NEON. The W4A4 CPU path now handles the 2,048 × 512 Qwen4 expert shape. The x86 host fences write-combining stores before signaling the GPU. |
| Discrete VRAM | The RTX launcher requests fully resident expert banks and sizes the KV pool separately from the host-side n-gram table. The runtime's memory check runs before materializing weights. The host expert cache also supports this model. |
| Chat API | Both the OpenAI spelling `none` and the Qwen4 spelling `off` disable reasoning. The frontend probes the artifact's template and supplies the literal it accepts. |

When incorporating newer Spark changes, retain its ARM and integrated-memory defaults. Check changes to expert geometry and CPU/GPU residency against the discrete path before enabling them on the RTX preset.

## Local validation on December 4, 2026

The tested build was 7a2982a59 on an RTX 5090 (32 GB), Ubuntu x86-64, GCC 13 and CUDA compiler 13.4.92. Both files matched the SHA-256 digests in the [pinned FastQ-RHT16 release](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/tree/deb9d512b63b1ee10494c1d23ac57fb9d96f6c83). This was the standard model.

- Sixteen selected CTest cases passed across the expert CPU paths, GPU kernels, routing, hyper-connections, fast-path selection and template rendering. The Qwen4 W4A4 test checked the 2,048 × 512 shape with 1, 2, 4, 12 and 32 input columns against an independent FP64 calculation.
- The default launcher served one concurrent request, native MTP, a 262,144-token context, INT8 KV and vision. Engine startup took 42.9 seconds. The engine reported 20.10 GiB for device weights and 3.01 GiB for KV. The memory plan also budgets workspace and headroom.
- HTTP tests covered arithmetic, Russian text, image input, structured tool selection, streaming and reasoning enabled/disabled. The server returned the embedded verification code at 16,911 and 252,042 input tokens. The latter request had zero cached tokens and finished in 15.55 seconds. This tests retrieval on synthetic records.
- Three sequential streaming requests each had 43 prompt tokens and generated 160 tokens, with reasoning disabled, temperature zero and zero cached prompt tokens. The server logged 385.6, 393.2 and 407.6 decode tokens/s. Client rates including prefill and HTTP overhead were 364.3, 373.9 and 386.5 tokens/s. These figures apply to this workload.
- With the resident profile, the planner estimated 34.9 GiB including headroom for a 1,048,576-token context, exceeding available VRAM.
- A separate offload smoke test set `INFERNIX_EXPERTS_ON_GPU=0`, a 32,768-token window and 12 GiB VRAM headroom. Two cold requests returned the expected answers. They took approximately 1.2 and 0.53 seconds for two and three output tokens respectively. Those short requests establish functionality only.


## Full native window with experts in host RAM

The same build and weights processed a 1,047,947-token request with `INFERNIX_EXPERTS_ON_GPU=0`, `--expert-ram-layout full` and both `--max-context` and `--kv-capacity` set to 1,048,576. The test used one lane, INT8 KV, the same 1,024-token prefill chunk, native MTP, vision and 1.5 GiB of VRAM headroom.

- The planner counted 16.9 GiB of routed weights, 25.3 GiB of total host allocations and a 12.0 GiB full KV pool in VRAM. During prefill the GPU cache contracted from 10,239 to 2,990 expert slots.
- The test inserted a fresh random code 37.5% of the way through synthetic log records. With zero cached prompt tokens the model returned the exact code in 72.08 seconds. It generated 14 output tokens.
- A follow-up on the same records had 1,047,955 input tokens and reused 1,044,480 from the prefix cache. It generated 160 tokens in 1.47 seconds end to end. The API reported 227.9 decode tokens/s. This timing includes substantial prefix reuse; the cold request above measured full prefill.
- For comparison with the earlier 43-token streaming benchmark, three short non-streaming requests generated 160 tokens each. The server log reported 268.9, 369.3 and 374.4 decode tokens/s. The resident profile logged a median of 393.2 on the same prompts. These are single-session measurements.
