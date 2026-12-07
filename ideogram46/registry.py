"""Register Ideogram 4.6 dev with ComfyUI's model detection.

A 4.6 checkpoint is detected by ComfyUI as ``image_model: ideogram4`` (it has the
``embed_image_indicator`` key). We put a more specific config, which also requires the
``ref_latent_proj`` weight, in front of the stock Ideogram 4 config, so the standard
"Load Diffusion Model" node builds the 4.6 model for 4.6 checkpoints and Ideogram 4
checkpoints load as before.
"""

from __future__ import annotations

import logging
import math

import comfy.conds
import comfy.model_base
import comfy.supported_models

from .model import Ideogram46Transformer2DModel


class Ideogram46Model(comfy.model_base.Ideogram4):
  def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLOW, device=None):
    comfy.model_base.BaseModel.__init__(self, model_config, model_type, device=device,
                                        unet_model=Ideogram46Transformer2DModel)
    self.memory_usage_factor_conds = ("ref_latents",)

  def extra_conds(self, **kwargs):
    out = super().extra_conds(**kwargs)
    for name in ("ideogram46_prompt_strength", "ideogram46_reference_strength"):
      # CONDConstant: conditionings with different strengths are not batched together.
      out[name] = comfy.conds.CONDConstant(float(kwargs.get(name, 1.0)))
    ref_latents = kwargs.get("reference_latents", None)
    if ref_latents is not None:
      out["ref_latents"] = comfy.conds.CONDList([self.process_latent_in(lat) for lat in ref_latents])
    return out

  def extra_conds_shapes(self, **kwargs):
    out = {}
    ref_latents = kwargs.get("reference_latents", None)
    if ref_latents is not None:
      # One token per 2x2 packed latent pixels; report it like Flux does, for memory estimates.
      out["ref_latents"] = list([1, 16, sum(math.prod(a.size()[2:]) for a in ref_latents) // 4])
    return out


class Ideogram46(comfy.supported_models.Ideogram4):
  required_keys = ["{}ref_latent_proj.weight"]
  unet_extra_config = {**comfy.supported_models.Ideogram4.unet_extra_config, "ref_in_channels": 512}

  def get_model(self, state_dict, prefix="", device=None):
    return Ideogram46Model(self, device=device)


def register() -> None:
  models = comfy.supported_models.models
  if any(m is Ideogram46 or getattr(m, "__name__", "") == "Ideogram46" for m in models):
    return
  try:
    index = models.index(comfy.supported_models.Ideogram4)
  except ValueError:
    index = 0
  models.insert(index, Ideogram46)
  logging.info("Ideogram 4.6: registered model config")
