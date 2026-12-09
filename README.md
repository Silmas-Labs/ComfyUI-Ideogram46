# ComfyUI-Ideogram46

> [!IMPORTANT]
> **ComfyUI now supports Ideogram 4.6 natively** ([PR #18322](https://github.com/Comfy-Org/ComfyUI/pull/18322),
> included in **ComfyUI v0.48.0** and newer). Update ComfyUI, then use its built-in nodes and Ideogram's official
> ComfyUI files ([ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)).
> Core also has a Magic Prompt node.
>
> **Tip for core:** to use reference images for a new image at another size or aspect ratio, feed the
> sampler an **EmptyFlux2LatentImage** at the size you want and set the same width and height on the
> **Ideogram4Scheduler**. The output size comes from the latent, not from the reference.
>
> This pack does **not load** on ComfyUI v0.48.0 or newer. It is only needed for older versions.
>
> **Converted your weights with this pack?**
> - `ideogram46_bf16.safetensors` is identical to Ideogram's `ideogram_4.6_bf16.safetensors`.
>   Keep it, no new download needed: it works with the core nodes as it is.
> - Use **`flux2-vae.safetensors`** as the VAE with the core nodes, not `ideogram46_vae.safetensors`.
>   The pack's VAE contains Ideogram's latent normalization, which core now applies itself,
>   so with core it gives washed-out, too-bright images.
> - `ideogram46_fp8` with core is untested.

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
  std 2.25, resolution shift alpha 0.25), with a `denoise` input for img2img and
  inpainting;
- **Ideogram 4.6 Snapback**: resizes an edit to its reference's exact size and restores
  the pixels the edit did not change.

- **Ideogram 4.6 Convert Weights**: turns the Hugging Face download into ComfyUI files,
  inside ComfyUI.

Sampling is CFG-free: use **BasicGuider** (or cfg 1.0) with the **euler** sampler.

This is a community project, not an official Ideogram product.

## Install

Requirements: a ComfyUI recent enough to support **Ideogram 4** natively (tested with
ComfyUI 0.47.0), and a GPU that runs Ideogram 4 (an RTX 4090 with 24 GB runs bf16 and fp8;
ComfyUI offloads what does not fit).

1. Put this folder into `ComfyUI/custom_nodes/`, either way:
   - **ZIP**: on GitHub, **Code → Download ZIP**, unpack into `custom_nodes/` (the folder
     may be called `ComfyUI-Ideogram46-main`, which is fine);
   - **git**: `git clone https://github.com/Silmas-Labs/ComfyUI-Ideogram46` inside `custom_nodes/`.
2. Restart ComfyUI. The nodes appear under **Ideogram 4.6**.
3. Download Ideogram 4.6 dev from Hugging Face (`ideogram-ai/Ideogram-4.6-dev`, or the
   `-fp8` / `-nf4` repos) and accept its license there.
4. Convert it once with the **Ideogram 4.6 - Convert Weights** template (below).
5. Put the Qwen3-VL 8B text encoder that ComfyUI uses for Ideogram 4
   (`qwen3vl_8b_fp8_scaled.safetensors`) into `models/text_encoders/`, if it is not there
   yet. The converter's report tells you.
6. Open **Templates → Extensions → ComfyUI-Ideogram46 → Ideogram 4.6 - Text to Image** or **- Edit**.

No extra Python packages are needed. If `opencv-python-headless` is installed (ComfyUI
Manager installs it from `requirements.txt`), Snapback uses OpenCV exactly like the
reference code; otherwise it uses scipy, which ships with ComfyUI (differences of at
most 1/255 per pixel).

## Files

| ComfyUI folder | File | From |
|---|---|---|
| `diffusion_models/` | `ideogram46_bf16.safetensors` (or `_fp8`, `_nf4_as_bf16`) | the Convert Weights node or `tools/convert_ideogram46.py` |
| `vae/` | `ideogram46_vae.safetensors` | the Convert Weights node or `tools/convert_ideogram46.py` |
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
2. Open **Templates → Extensions → ComfyUI-Ideogram46 → Ideogram 4.6 - Convert Weights**.
3. Paste the path of the download (the folder with `transformer/` and `vae/`) into
   `weights_folder`, pick `bf16` or `fp8`, and click **Run**.
4. Press **R** (or reload the page) so the loaders list the new files.

The node writes into `models/diffusion_models` and `models/vae` of this ComfyUI, shows a
progress bar, and can be cancelled (no half-written file stays behind). Existing files
are skipped unless `overwrite` is on. Its report also says whether the text encoder is
installed.

### Command line

```bash
python tools/convert_ideogram46.py --src /path/to/Ideogram-4.6-dev --comfy-models /path/to/ComfyUI/models --format bf16
python tools/convert_ideogram46.py --src /path/to/Ideogram-4.6-dev --comfy-models /path/to/ComfyUI/models --format fp8 --skip-vae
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
under **Templates → Extensions → ComfyUI-Ideogram46**; you can also drag a file onto the
canvas. `api_workflows/` has the same graphs in API format, for scripts and apps (not named
`workflows/`, which ComfyUI would list as templates)
(`tools/run_workflow.py` posts one to `/prompt`). The edit graph:

```
Load Image ───────────────┬─────────────────────────────────────────────┐
                          ▼                                             ▼
Load CLIP ─► CLIP Text Encode ─► Ideogram 4.6 Conditioning ─► BasicGuider ─► SamplerCustomAdvanced ─► VAE Decode ─► Ideogram 4.6 Snapback ─► Save
Load VAE ────────────────┘        │ width/height ─► Ideogram 4.6 Scheduler ─┘ (sigmas)   ▲ latent
                                  └───────────────────────────────────────────────────────┘
```

The prompt goes into the **CLIP Text Encode** node (plain text or a JSON caption). In
text-to-image, ComfyUI's built-in **Resolution Selector** sets the size (aspect ratio and
megapixels, sides multiples of 16); an edit takes the size of its first image. The
templates are built that way so that **Export (API)** gives a workflow that apps which fill
CLIP Text Encode and Resolution Selector can run as it is.

**Keep the Scheduler's width/height connected** to the Conditioning node's outputs, as in
the templates. The schedule shifts with the output size; a Scheduler set to a smaller size
than the image being made removes noise too early, which over-processes ("burns") large
outputs while 1 MP still looks fine.

**JSON captions and dynamic prompts.** CLIP Text Encode's text field has dynamic prompts:
when you queue or export, ComfyUI's frontend turns every `{a|b}` into a random choice and
removes `//` comments, which would strip all braces from a JSON caption. This pack ships a
small frontend extension (`web/json_captions.js`) that sends the text exactly as written
when the whole field is a JSON object; any other text, including real dynamic prompts,
is processed as before. After installing or updating the pack, reload the browser page.

### Apps that fill CLIP Text Encode

Ideogram 4.6 Conditioning has an optional `conditioning` input: connect a standard **CLIP
Text Encode** (same CLIP, type `ideogram4`) and the node's own prompt field is ignored.
Without it, the node encodes its own prompt field.
For edits the node drops the trailing `<|im_start|>assistant\n` (3 tokens) from that
encoding. Qwen3-VL is causal, so the result equals encoding the edit template directly; an
edit run both ways with the same seed gives bit-identical images. `api_workflows/EmberForge/`
has API-format graphs for this route, made for the EmberForge app, with the size from a
`ResolutionSelector` (multiple 16):

- `Ideogram46-Sample.json`: text-to-image;
- `Ideogram46-Edit-Sample.json`, `Ideogram46-Edit-Multi-Sample.json`: edits with one or up
  to five images;
- `Ideogram46-Edit-Upscale-Sample.json`: an edit of a **small** image: 4x-UltraSharp,
  then scaled to 4 MP before the edit (see [Output size of edits](#output-size-of-edits));
- `Ideogram46-Img2Img-Sample.json`: img2img at `denoise` 0.5, the image scaled to 4 MP.
  The result is only as sharp as the input: a small image scaled up stays soft.

Prompting: plain text works; structured JSON captions work better (see the reference
repo's `docs/prompting.md`). For multiple references, refer to them by position ("put
the jacket from image 1 on the model from image 2").

Seed variety is low: 4.6 dev is distilled, so different seeds of one prompt give similar
images, especially for short prompts. Ideogram's own pipeline gets its variety from the
magic-prompt step, which writes a different caption per seed. For variety here, vary
the caption, not the seed.

### Output size of edits

With `size_from = first reference` (the default), an edit comes out at the size of
`image_1`, the image being edited; images 2–5 are only references and don't change the
size. This is how Ideogram's pipeline works, and it lets Snapback restore the unchanged
pixels exactly. At that size the model keeps `image_1` very closely, blur included, so
a small `image_1` gives a small or soft result:

- small `image_1`, larger output (`size_from = width/height`): sharp, but the model
  invents the missing detail and drifts from the original;
- `image_1` enlarged with plain bicubic: faithful, but soft;
- `image_1` enlarged with an AI upscaler (for example **Load Upscale Model** with
  4x-UltraSharp → **Upscale Image (using Model)** → **Upscale Image** to the target
  size): sharp and faithful. Use this for small photos.

### Img2img and inpainting

Feed **VAE Encode** of your image into the sampler's `latent_image` (instead of the
Conditioning node's empty latent), set the output size to the image's size
(`size_from = width/height`, or `first reference` with the image as `image_1`), and lower
`denoise` on the Ideogram 4.6 Scheduler. It works like the denoise of ComfyUI's
BasicScheduler: the steps stay at 12 and start later in a longer schedule. For
inpainting, put **Set Latent Noise Mask** between VAE Encode and the sampler.

A test at 1536×1024 with a text prompt only: 0.3 keeps the image and redraws fine
detail, 0.5 keeps the layout and redraws details, 0.75 keeps the rough layout, 1.0 is a
new image. With the image also connected as `image_1`, the model follows it much more
closely at the same `denoise`.

### Prompt and reference strength (experimental)

Ideogram 4.6 Conditioning has two optional inputs, `prompt_strength` and
`reference_strength` (default 1.0 = the reference behavior). They scale the prompt's and
the reference images' features inside the model. It is not a linear weight: lower
`prompt_strength` blurs the prompt's specifics but keeps the kind of instruction (an edit
or a style transformation). That helps large edits: at 3–4K, detail words such as "pores"
or "crisp specular highlights" can be overdone into rough, burned-looking texture, which
1K doesn't show. For a 4K enhancement edit, `prompt_strength` 0.1 gave a clean result. A
minimal prompt is no substitute, because without a clear instruction the model only
copies `image_1`. Low values can also loosen the edit itself: at 1K, 0.1 turned the same
enhancement into a new image with another pose and framing. Use it for large edits and
compare with 1.0. Contributed by [Ltamann](https://github.com/Ltamann).

## Speed and resolution

Ideogram 4.6 dev renders any size with both sides multiples of 16, each side at least
256 px, at most 4096×4096 px in total (16.8 MP), aspect ratios up to 6:1. Resolution
Selector's 16 MP can come out a little over that limit (2:3 gives 3344×5024); the
Conditioning node then uses the nearest size that fits (3328×5008). Measured on an
RTX 4090 (24 GB) with the bf16 model, 12 steps, model already loaded:

| Output | Megapixels | Time |
|---|---|---|
| 1024×1024 | 1.0 | ≈ 10 s (fp8 ≈ 8 s) |
| 2512×1680 (edit, with SageAttention) | 4.2 | ≈ 45 s |
| 3840×2160 (PyTorch attention) | 8.3 | ≈ 150 s |
| 4096×4096 (PyTorch attention) | 16.8 | ≈ 540 s |
| 3328×5008 (2:3, with SageAttention) | 16.7 | ≈ 190 s |
| 3328×5008 (2:3, PyTorch attention) | 16.7 | ≈ 510 s |

Time grows faster than the pixel count (attention over all image tokens), so above about
4 MP each step up costs much more, and an attention node such as SageAttention matters
most there: at 16 MP it cut a step from ≈ 35 s to ≈ 14 s. Nothing ran out of memory;
ComfyUI offloads what does not fit.

For everyday use, 4–8 MP is the sweet spot; for larger images, upscale afterwards. 16 MP
works but is slow and beyond what the model was trained for.

## Bit depth

**Save Image** writes 8-bit PNGs. VAE Decode outputs floating point, and ComfyUI's core
**Save Image (Advanced)** node keeps that precision: 16-bit PNG, or 16/32-bit float EXR.
Two limits apply:

- **It does not remove banding.** In smooth gradients the model's own output is already
  stepped, with flat stretches and drops of about one 8-bit level, much like an 8-bit image.
  A 16-bit file stores those steps more precisely; it does not smooth them. For 8-bit
  delivery, a little grain or dither after decoding hides banding better.
- **It is not HDR.** ComfyUI clamps the decoded image to 0–1 and the model produces
  display-referred sRGB, so an EXR holds the same SDR image in a float container, with no
  values above 1.0.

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

## Contributors

- [Ltamann](https://github.com/Ltamann): prompt and reference strength.

## License

The code is licensed under the [Apache License 2.0](LICENSE). Parts are ported from
Ideogram's Apache-2.0 inference code; see [NOTICE](NOTICE).

The Ideogram 4.6 dev **weights are not included** and have their own license: the
Ideogram Non-Commercial Model Agreement (non-commercial use, plus commercial use under
US$1M annual revenue, counting yours and your client's; hosting it as a service needs a
separate agreement). Download them from Ideogram and accept that agreement before use.
