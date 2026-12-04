# ComfyUI-Ideogram46

Native ComfyUI support for the **Ideogram 4.6 dev** open weights: text-to-image and
precise multi-reference image editing, using ComfyUI's own model management, samplers
and loaders.

Ideogram 4.6 dev is ComfyUI's built-in Ideogram 4 transformer plus reference-image
conditioning. This pack adds the 4.6 parts on top of `comfy.ldm.ideogram4`:

- the 4.6 model (`ref_latent_proj`, `reference_latent_indicator`, the
  `[text][references][image]` sequence with Qwen-VL MRoPE positions), registered with
  ComfyUI's model detection, so **Load Diffusion Model** loads it;
- **Ideogram 4.6 Conditioning**: prompt + up to 5 reference inputs → conditioning,
  empty latent, output size. Picks the right chat template (edits omit the generation
  prompt), snaps references to the 32 px token grid like the reference pipeline;
- **Ideogram 4.6 Scheduler**: the `V4_6_TURBO_12` schedule (12 steps, mu 1.25,
  std 2.25, resolution shift alpha 0.25);
- **Ideogram 4.6 Snapback**: resizes an edit to its reference's exact size and restores
  the pixels the edit did not change.

Sampling is CFG-free: use **BasicGuider** (or cfg 1.0) with the **euler** sampler.

## Files

| ComfyUI folder | File | From |
|---|---|---|
| `diffusion_models/` | `ideogram46_bf16.safetensors` (or `_fp8`, `_nf4_as_bf16`) | `tools/convert_ideogram46.py` |
| `vae/` | `ideogram46_vae.safetensors` | `tools/convert_ideogram46.py` |
| `text_encoders/` | `qwen3vl_8b_fp8_scaled.safetensors` (stock Qwen3-VL-8B) | the same file ComfyUI uses for Ideogram 4 |

**Use the converted VAE.** The 4.6 VAE is not `flux2-vae`, and its latent statistics
must be reordered for ComfyUI; the converter does that. The original
`vae/diffusion_pytorch_model.safetensors` of the weights repo gives wrong latents.

The text encoder is stock Qwen3-VL-8B-Instruct (verified against the 4.6 checkpoint),
so no 4.6-specific text encoder file is needed. Load it with **Load CLIP**, type
`ideogram4`.

## Converting the weights

### In ComfyUI (no command line)

1. Download Ideogram 4.6 dev from Hugging Face (`Ideogram-4.6-dev`, `-fp8` or `-nf4`).
2. Open **Templates → ComfyUI-Ideogram46 → Ideogram 4.6 - Convert Weights**.
3. Paste the path of the download (the folder with `transformer/` and `vae/`) into
   `weights_folder`, pick `bf16` or `fp8`, and click **Run**.
4. Press **R** (or reload the page) so the loaders list the new files.

The node writes into `models/diffusion_models` and `models/vae` of this ComfyUI, shows a
progress bar, and can be cancelled (no half-written file stays behind). Existing files
are skipped unless `overwrite` is on. Its report also says whether the text encoder is
installed.

### Command line

```bash
python tools/convert_ideogram46.py --src C:/GitHub/Ideogram-4.6-dev --comfy-models C:/GitHub/ComfyUI/models --format bf16
python tools/convert_ideogram46.py --src C:/GitHub/Ideogram-4.6-dev --comfy-models C:/GitHub/ComfyUI/models --format fp8 --skip-vae
```

Works from the bf16, fp8 or nf4 weights repo (NF4 is dequantized with plain torch, no
bitsandbytes). Output is streamed tensor by tensor, so little RAM is needed. `fp8`
quantizes the attention and MLP weights of every block (ComfyUI scaled fp8, ~10 GB);
the rest stays bf16. A file converted from NF4 is named `ideogram46_nf4_as_bf16`: it is
exactly the NF4 model, not the full-precision one.

The workflows load `ideogram46_bf16`. In a same-seed comparison on an RTX 4090, fp8 was
about 25% faster and nearly identical to bf16, and NF4 changed layout and details visibly.
Pick fp8 in **Load Diffusion Model** for speed.

## Workflows

`example_workflows/` has editor workflows (text-to-image, edit, convert weights). ComfyUI lists them
under **Templates** (custom nodes → ComfyUI-Ideogram46); you can also drag a file onto the
canvas. `workflows/` has the same graphs in API format, for scripts and apps
(`tools/run_workflow.py` posts one to `/prompt`). The edit graph:

```
Load Image ─┬─────────────────────────────────────────────┐
            ▼                                             ▼
Load CLIP ─► Ideogram 4.6 Conditioning ─► BasicGuider ─► SamplerCustomAdvanced ─► VAE Decode ─► Ideogram 4.6 Snapback ─► Save
Load VAE ──┘        │ width/height ─► Ideogram 4.6 Scheduler ─┘ (sigmas)   ▲ latent
                    └───────────────────────────────────────────────────────┘
```

### Apps that fill CLIP Text Encode

Ideogram 4.6 Conditioning has an optional `conditioning` input: connect a standard **CLIP
Text Encode** (same CLIP, type `ideogram4`) and the node's own prompt field is ignored.
For edits the node drops the trailing `<|im_start|>assistant\n` (3 tokens) from that
encoding. Qwen3-VL is causal, so the result equals encoding the edit template directly; an
edit run both ways with the same seed gives bit-identical images. `workflows/app/` has
API-format graphs for this route, with the size from a `ResolutionSelector`
(multiple 16).

Prompting: plain text works; structured JSON captions work better (see the reference
repo's `docs/prompting.md`). For multiple references, refer to them by position ("put
the jacket from image 1 on the model from image 2").

## Verification

`tests/` compares this implementation with the reference code (Ideogram-4.6-dev-code):

- transformer forward with 0, 1 and 2 references: max error 1.9e-6 in fp32 (bf16: one
  bf16 ulp);
- VAE encode/decode through ComfyUI with the converted VAE: 2.6e-6 / 6e-7;
- scheduler sigmas vs the reference sampler loop: 1e-6; reference size snapping and
  snapback match the reference.

```bash
COMFYUI_PATH=/path/to/ComfyUI IDEOGRAM46_REF_SRC=/path/to/Ideogram-4.6-dev-code/src \
IDEOGRAM46_WEIGHTS=/path/to/Ideogram-4.6-dev IDEOGRAM46_VAE=/path/to/ideogram46_vae.safetensors \
python -m pytest
```

Differences from the reference pipeline that remain by design: ComfyUI draws its noise
differently, so the same seed gives a different image; no caption verifier and no
magic prompt (write JSON captions yourself or with an LLM node).

## License

The Ideogram 4.6 dev weights are under the Ideogram 4.6 Non-Commercial license.
