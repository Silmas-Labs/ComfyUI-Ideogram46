from __future__ import annotations

import logging

import torch
from typing_extensions import override

import comfy.model_management
import node_helpers
from comfy_api.latest import ComfyExtension, io

from . import sampling
from .sampling import image_to_uint8, resize_uint8, uint8_to_image

MAX_REFERENCE_INPUTS = 5

T2I_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
# With reference images the reference pipeline leaves out the generation prompt.
EDIT_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n"
# "<|im_start|>assistant\n" is always these 3 tokens at the end of a T2I-template encoding.
GENERATION_PROMPT_TOKENS = 3


def _split_batch(image: torch.Tensor | None) -> list[torch.Tensor]:
  if image is None:
    return []
  return [image[i] for i in range(image.shape[0])]


def drop_generation_prompt(conditioning: list) -> list:
  """Turn a text-to-image encoding (CLIPTextEncode, ideogram4 template) into the edit encoding.

  The edit template is the text-to-image template without the trailing
  "<|im_start|>assistant\\n". Qwen3-VL is causal, so the hidden states of the earlier
  tokens do not depend on those 3 tokens: dropping their rows gives exactly the encoding
  of the edit template.
  """
  out = []
  for cond, extra in conditioning:
    length = cond.shape[1]
    if length <= GENERATION_PROMPT_TOKENS:
      raise ValueError("Ideogram 4.6 Conditioning: the connected conditioning is too short to be a prompt")
    extra = extra.copy()
    mask = extra.get("attention_mask")
    if mask is not None and mask.shape[-1] == length:
      extra["attention_mask"] = mask[..., : length - GENERATION_PROMPT_TOKENS]
    out.append([cond[:, : length - GENERATION_PROMPT_TOKENS], extra])
  return out


class Ideogram46Conditioning(io.ComfyNode):
  @classmethod
  def define_schema(cls) -> io.Schema:
    return io.Schema(
      node_id="Ideogram46Conditioning",
      display_name="Ideogram 4.6 Conditioning",
      category="Ideogram 4.6",
      description=(
        "Encodes the prompt (plain text or a JSON caption) and the optional reference images for "
        "Ideogram 4.6 dev, and makes the empty latent. With reference images this is an edit: the "
        "output takes the size of image_1 (snapped to 32 px), refer to the images by position in the prompt."
      ),
      inputs=[
        io.Clip.Input("clip", tooltip="Qwen3-VL-8B loaded with Load CLIP, type ideogram4."),
        io.String.Input("prompt", multiline=True, default=""),
        io.Int.Input("width", default=1024, min=256, max=8192, step=16,
                     tooltip="Output width for text-to-image (or with size_from = width/height)."),
        io.Int.Input("height", default=1024, min=256, max=8192, step=16,
                     tooltip="Output height for text-to-image (or with size_from = width/height)."),
        io.Combo.Input("size_from", options=["first reference", "width/height"], default="first reference",
                       tooltip="Output size of an edit. Text-to-image always uses width/height."),
        io.Int.Input("batch_size", default=1, min=1, max=64),
        io.Vae.Input("vae", optional=True, tooltip="The Ideogram 4.6 VAE. Needed for reference images."),
        *[io.Image.Input(f"image_{i}", optional=True,
                         tooltip="Reference image. A batch counts as one reference per image.")
          for i in range(1, MAX_REFERENCE_INPUTS + 1)],
        io.Conditioning.Input(
          "conditioning", optional=True,
          tooltip=("Optional: the prompt encoded by a standard CLIP Text Encode node (with this CLIP, type "
                   "ideogram4) instead of the prompt field here. For apps that fill CLIP Text Encode. "
                   "Its text must not carry its own <|im_start|> chat template.")),
        # Optional, so API-format workflows saved before these inputs existed still validate.
        io.Float.Input("prompt_strength", default=1.0, min=0.0, max=3.0, step=0.05, optional=True,
                       tooltip="Experimental. Scales the prompt's features inside the model; 1.0 = original. "
                               "Not a linear weight: lower values blur the prompt's specifics but keep its "
                               "kind of instruction. Helps large edits (3-4K) that overdo detail words such "
                               "as \"pores\" or \"crisp highlights\"; 0.1 worked for a 4K enhancement. "
                               "Low values can also loosen the edit itself (at 1K, 0.1 gave a new pose), "
                               "so compare with 1.0."),
        io.Float.Input("reference_strength", default=1.0, min=0.0, max=3.0, step=0.05, optional=True,
                       tooltip="Experimental. Scales the content of all reference images together inside "
                               "the model; 1.0 = original. 0 removes their content but keeps their places "
                               "in the sequence."),
      ],
      outputs=[
        io.Conditioning.Output(display_name="conditioning"),
        io.Latent.Output(display_name="latent"),
        io.Int.Output(display_name="width"),
        io.Int.Output(display_name="height"),
      ],
    )

  @classmethod
  def execute(cls, clip, prompt, width, height, size_from, batch_size, vae=None, conditioning=None,
              prompt_strength=1.0, reference_strength=1.0, **images) -> io.NodeOutput:
    references = []
    for i in range(1, MAX_REFERENCE_INPUTS + 1):
      references.extend(_split_batch(images.get(f"image_{i}")))
    edit = len(references) > 0
    if edit and vae is None:
      raise ValueError("Ideogram 4.6 Conditioning: connect the VAE to use reference images.")

    if conditioning is not None:
      # CLIP Text Encode applied the text-to-image template; edits need it without the
      # generation prompt.
      conditioning = drop_generation_prompt(conditioning) if edit else conditioning
    else:
      text = (EDIT_TEMPLATE if edit else T2I_TEMPLATE).format(prompt)
      conditioning = clip.encode_from_tokens_scheduled(clip.tokenize(text))

    strengths = {"ideogram46_prompt_strength": float(prompt_strength),
                 "ideogram46_reference_strength": float(reference_strength)}
    if any(v != 1.0 for v in strengths.values()):
      conditioning = node_helpers.conditioning_set_values(conditioning, strengths)

    if edit:
      latents, total_tokens, snapped = [], 0, []
      for i, image in enumerate(references):
        h, w = int(image.shape[0]), int(image.shape[1])
        sw, sh = sampling.snap_reference_size(w, h)
        sampling.check_image_size(f"reference image {i + 1} ({w}x{h} before resizing)", sw, sh)
        total_tokens += (sw // sampling.REFERENCE_MULTIPLE) * (sh // sampling.REFERENCE_MULTIPLE)
        snapped.append((sw, sh))
        pixels = image[..., :3]
        if (sw, sh) != (w, h):
          pixels = uint8_to_image(resize_uint8(image_to_uint8(pixels), sw, sh, "bicubic"))
        else:
          pixels = uint8_to_image(image_to_uint8(pixels))  # the reference encodes 8-bit pixels
        latents.append(vae.encode(pixels.unsqueeze(0)))
      if total_tokens > sampling.MAX_REFERENCE_TOKENS:
        raise ValueError(f"{len(references)} reference image(s) need {total_tokens} tokens, more than "
                         f"{sampling.MAX_REFERENCE_TOKENS}. Use fewer or smaller reference images.")
      conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": latents}, append=True)
      if size_from == "first reference":
        width, height = snapped[0]

    if width % sampling.OUTPUT_MULTIPLE or height % sampling.OUTPUT_MULTIPLE:
      raise ValueError(f"output size {width}x{height} must be a multiple of {sampling.OUTPUT_MULTIPLE}")
    fitted = sampling.fit_output_size(width, height)
    if fitted != (width, height):
      logging.info("Ideogram 4.6: output size %dx%d is over 4096x4096 px, using %dx%d", width, height, *fitted)
      width, height = fitted
    sampling.check_image_size("the output image", width, height)

    latent = torch.zeros([batch_size, 128, height // 16, width // 16],
                         device=comfy.model_management.intermediate_device())
    return io.NodeOutput(conditioning, {"samples": latent}, width, height)


class Ideogram46Scheduler(io.ComfyNode):
  @classmethod
  def define_schema(cls) -> io.Schema:
    return io.Schema(
      node_id="Ideogram46Scheduler",
      display_name="Ideogram 4.6 Scheduler",
      category="Ideogram 4.6",
      description="Resolution-aware logit-normal schedule. Defaults are the V4_6_TURBO_12 preset; use with "
                  "the euler sampler and no CFG (BasicGuider or cfg 1.0). width and height must be the size "
                  "of the image being generated: connect them to Ideogram 4.6 Conditioning's width/height.",
      inputs=[
        io.Int.Input("steps", default=sampling.DEFAULT_STEPS, min=1, max=200),
        io.Int.Input("width", default=1024, min=256, max=8192, step=16,
                     tooltip="The output size. Connect to Ideogram 4.6 Conditioning's width output. The schedule "
                             "shifts with resolution: a size smaller than the real output removes "
                             "noise too early and over-processes (burns) large images."),
        io.Int.Input("height", default=1024, min=256, max=8192, step=16,
                     tooltip="The output size. Connect to Ideogram 4.6 Conditioning's height output. The schedule "
                             "shifts with resolution: a size smaller than the real output removes "
                             "noise too early and over-processes (burns) large images."),
        io.Float.Input("mu", default=sampling.DEFAULT_MU, min=-10.0, max=10.0, step=0.05),
        io.Float.Input("std", default=sampling.DEFAULT_STD, min=0.1, max=5.0, step=0.05),
        io.Float.Input("alpha", default=sampling.DEFAULT_ALPHA, min=0.0, max=2.0, step=0.05,
                       tooltip="Resolution shift: mean = mu + alpha * log(pixels / 512^2)."),
        io.Boolean.Input("full_denoise_last_step", default=False,
                         tooltip="Off matches the reference sampler, which stops at sigma ~5e-4."),
        # Optional, so API-format workflows saved before this input existed still validate.
        io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01, optional=True,
                       tooltip="1.0 for text-to-image and edits. Lower for img2img or inpainting from a "
                               "VAE-encoded image: less of the image is redrawn. Works like the denoise "
                               "of ComfyUI's BasicScheduler."),
      ],
      outputs=[io.Sigmas.Output()],
    )

  @classmethod
  def execute(cls, steps, width, height, mu, std, alpha, full_denoise_last_step, denoise=1.0) -> io.NodeOutput:
    return io.NodeOutput(sampling.ideogram46_sigmas(steps, width, height, mu, std, alpha, full_denoise_last_step,
                                                    denoise))


class Ideogram46Snapback(io.ComfyNode):
  @classmethod
  def define_schema(cls) -> io.Schema:
    return io.Schema(
      node_id="Ideogram46Snapback",
      display_name="Ideogram 4.6 Snapback",
      category="Ideogram 4.6",
      description=(
        "Resizes an edit to the exact size of its reference and restores the pixels the edit did not "
        "change from the reference, so they don't drift over repeated edits."
      ),
      inputs=[
        io.Image.Input("image", tooltip="The decoded edit."),
        io.Image.Input("reference", tooltip="The image that was edited (image_1 of the conditioning)."),
        io.Boolean.Input("enabled", default=True, tooltip="Off: only resize to the reference size."),
        io.Float.Input("change_threshold", default=sampling.CHANGE_THRESHOLD, min=0.0, max=255.0, step=0.5),
        io.Float.Input("blur", default=sampling.BLUR, min=0.0, max=64.0, step=0.5),
        io.Float.Input("feather", default=sampling.FEATHER, min=0.0, max=512.0, step=1.0),
        io.Boolean.Input("shade_match", default=True),
        io.Mask.Input("mask", optional=True, tooltip="Optional: area that always counts as edited."),
      ],
      outputs=[io.Image.Output(display_name="image"), io.Mask.Output(display_name="edited_area")],
    )

  @classmethod
  def execute(cls, image, reference, enabled, change_threshold, blur, feather, shade_match, mask=None) -> io.NodeOutput:
    out_images, alphas = [], []
    for b in range(image.shape[0]):
      ref = reference[min(b, reference.shape[0] - 1)][..., :3]
      out = image[b][..., :3]
      rh, rw = int(ref.shape[0]), int(ref.shape[1])
      oh, ow = int(out.shape[0]), int(out.shape[1])
      out_u8 = image_to_uint8(out)
      if (ow, oh) != (rw, rh):
        if sampling.snap_reference_size(rw, rh) == (ow, oh):
          out_u8 = resize_uint8(out_u8, rw, rh, "bicubic")
        else:
          logging.warning("Ideogram 4.6 Snapback: output %dx%d is not the size of the reference %dx%d; "
                          "returned unchanged", ow, oh, rw, rh)
          out_images.append(out)
          alphas.append(torch.ones(oh, ow))
          continue
      if not enabled:
        out_images.append(uint8_to_image(out_u8))
        alphas.append(torch.ones(rh, rw))
        continue
      m = None
      if mask is not None:
        mk = mask[min(b, mask.shape[0] - 1)]
        if tuple(mk.shape) != (rh, rw):
          mk = torch.nn.functional.interpolate(mk[None, None].float(), size=(rh, rw), mode="nearest")[0, 0]
        m = (mk.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
      res, alpha = sampling.diff_snapback(out_u8, image_to_uint8(ref), change_thr=change_threshold, blur=blur,
                                          feather=feather, shade_match=shade_match, mask=m)
      out_images.append(uint8_to_image(res))
      alphas.append(torch.from_numpy(alpha))
    sizes = {tuple(t.shape[:2]) for t in out_images}
    if len(sizes) > 1:
      raise ValueError("Ideogram 4.6 Snapback: batch items came out at different sizes")
    return io.NodeOutput(torch.stack(out_images), torch.stack(alphas))


class Ideogram46Extension(ComfyExtension):
  @override
  async def get_node_list(self) -> list[type[io.ComfyNode]]:
    from .convert_node import Ideogram46ConvertWeights

    return [Ideogram46Conditioning, Ideogram46Scheduler, Ideogram46Snapback, Ideogram46ConvertWeights]
