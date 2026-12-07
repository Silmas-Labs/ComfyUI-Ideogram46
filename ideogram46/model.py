"""Ideogram 4.6 dev transformer for ComfyUI.

Ideogram 4.6 dev is the Ideogram 4 single-stream DiT (``comfy.ldm.ideogram4``) plus
reference-image conditioning:

* two extra weights: ``ref_latent_proj`` (512 -> emb_dim) and the
  ``reference_latent_indicator`` embedding;
* the packed sequence becomes ``[text][reference tokens][image tokens]``. A reference
  token is a 4x4 patch of the 32-channel VAE latent (32 * 16 = 512 features, one token
  per 32x32 image pixels). Reference positions continue right after the text positions
  in Qwen-VL MRoPE style, image positions keep their 65536 offset;
* sampling is CFG-free.

Everything else is inherited from ComfyUI's Ideogram 4 implementation. This mirrors
``Ideogram4_6Transformer`` and ``Ideogram4_6Pipeline._build_inputs`` from the
reference code (github.com/ideogram-ai, Apache-2.0).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from comfy.ldm.ideogram4.model import (
  LLM_TOKEN_INDICATOR,
  OUTPUT_IMAGE_INDICATOR,
  SEQUENCE_PADDING_INDICATOR,
  Ideogram4Transformer2DModel,
  _split_half_rope_matrix,
)
from comfy.text_encoders.llama import precompute_freqs_cis

INPUT_IMAGE_LATENT_INDICATOR = 5
REFERENCE_PATCH_SIZE = 4  # in 32-channel (8x downsampled) latent pixels
AE_CHANNELS = 32


def reference_latent_to_tokens(latent: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
  """ComfyUI Flux2-layout reference latent -> 4.6 reference tokens.

  ``latent`` is (B, 128, h, w): ComfyUI's Flux2 VAE packs each 2x2 block of the 32-channel
  latent into channel ``c * 4 + pi * 2 + pj``. Returns (B, gh * gw, 512) tokens whose
  features are ordered (patch row, patch col, channel), and the (gh, gw) token grid.
  """
  b, ch, h, w = latent.shape
  if ch != AE_CHANNELS * 4:
    raise ValueError(f"reference latent has {ch} channels, expected {AE_CHANNELS * 4} (Flux2 VAE)")
  if h % 2 or w % 2:
    # Each reference token covers 2x2 packed latent pixels (32x32 image pixels).
    h, w = h - h % 2, w - w % 2
    latent = latent[:, :, :h, :w]
  z = latent.reshape(b, AE_CHANNELS, 2, 2, h, w)  # (c, pi, pj, i, j)
  z = z.permute(0, 1, 4, 2, 5, 3).reshape(b, AE_CHANNELS, 2 * h, 2 * w)  # unpacked 32-ch latent
  gh, gw = (2 * h) // REFERENCE_PATCH_SIZE, (2 * w) // REFERENCE_PATCH_SIZE
  z = z.reshape(b, AE_CHANNELS, gh, REFERENCE_PATCH_SIZE, gw, REFERENCE_PATCH_SIZE)
  z = z.permute(0, 2, 4, 3, 5, 1).reshape(b, gh * gw, REFERENCE_PATCH_SIZE * REFERENCE_PATCH_SIZE * AE_CHANNELS)
  return z, (gh, gw)


def reference_position_ids(grids: list[tuple[int, int]], start_position: int, device=None) -> torch.Tensor:
  """(t, h, w) MRoPE positions for reference tokens, anchored just past the text tokens.

  Reproduces Qwen-VL mRoPE over a ``[vision_start, image tokens] * num_images`` sequence:
  each grid starts one position past the previous block, and the whole run is moved so
  the first reference lands on ``start_position``.
  """
  blocks = []
  next_start = 0
  for gh, gw in grids:
    offset = next_start + 1
    h_idx = torch.arange(gh, device=device).view(-1, 1).expand(gh, gw).reshape(-1)
    w_idx = torch.arange(gw, device=device).view(1, -1).expand(gh, gw).reshape(-1)
    t_idx = torch.zeros_like(h_idx)
    blocks.append(torch.stack([t_idx, h_idx, w_idx], dim=1) + offset)
    next_start = offset + max(gh, gw)
  pos = torch.cat(blocks, dim=0)
  return pos - int(pos.min()) + start_position


class Ideogram46Transformer2DModel(Ideogram4Transformer2DModel):
  def __init__(self, ref_in_channels=512, dtype=None, device=None, operations=None, **kwargs):
    super().__init__(dtype=dtype, device=device, operations=operations, **kwargs)
    emb_dim = self.input_proj.out_features
    self.ref_in_channels = ref_in_channels
    self.ref_latent_proj = operations.Linear(ref_in_channels, emb_dim, bias=True, dtype=dtype, device=device)
    self.reference_latent_indicator = operations.Embedding(2, emb_dim, dtype=dtype, device=device)

  def _backbone(self, llm_features, x, t, position_ids, attn_mask, indicator, ref_tokens=None, ref_slice=None,
                transformer_options={}):
    indicator = indicator.to(torch.long)
    output_image_mask = (indicator == OUTPUT_IMAGE_INDICATOR).to(x.dtype).unsqueeze(-1)

    x = x * output_image_mask
    h = self.input_proj(x) * output_image_mask

    # The reference casts t to the compute dtype before the sinusoidal embedding.
    t = t.to(x.dtype)
    t_cond = self.t_embedding(t, dtype=x.dtype)
    if t.dim() == 1:
      t_cond = t_cond.unsqueeze(1)
    adaln_input = F.silu(self.adaln_proj(t_cond))

    if llm_features is not None:
      L_text = llm_features.shape[1]
      text_mask = (indicator[:, :L_text] == LLM_TOKEN_INDICATOR).to(x.dtype).unsqueeze(-1)
      llm = self.llm_cond_norm(llm_features * text_mask)
      llm = self.llm_cond_proj(llm) * text_mask
      prompt_strength = transformer_options.get("ideogram46_prompt_strength", 1.0)
      if prompt_strength != 1.0:
        llm = llm * prompt_strength
      h[:, :L_text] = h[:, :L_text] + llm

    if ref_tokens is not None:
      start, end = ref_slice
      ref_features = self.ref_latent_proj(ref_tokens.to(h.dtype))
      reference_strength = transformer_options.get("ideogram46_reference_strength", 1.0)
      if reference_strength != 1.0:
        ref_features = ref_features * reference_strength
      h[:, start:end] = h[:, start:end] + ref_features

    h = h + self.embed_image_indicator((indicator == OUTPUT_IMAGE_INDICATOR).to(torch.long), out_dtype=h.dtype)
    # Added on every token (index 0 off the reference rows), as in the reference model.
    h = h + self.reference_latent_indicator((indicator == INPUT_IMAGE_LATENT_INDICATOR).to(torch.long), out_dtype=h.dtype)

    freqs_cis = precompute_freqs_cis(
      self.head_dim, position_ids[0].transpose(0, 1), self.rope_theta,
      rope_dims=self.mrope_section, interleaved_mrope=True, device=position_ids.device,
    )
    freqs_cis = _split_half_rope_matrix(freqs_cis)

    if attn_mask is not None and attn_mask.dtype == torch.bool:
      attn_mask = torch.zeros_like(attn_mask, dtype=h.dtype).masked_fill_(~attn_mask, -torch.finfo(h.dtype).max)

    for layer in self.layers:
      h = layer(h, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)

    return self.final_layer(h, adaln_input)

  def _run_with_references(self, x_chunk, context_chunk, attn_mask_chunk, t_chunk, ref_latents, gh, gw,
                           transformer_options):
    B = x_chunk.shape[0]
    device = x_chunk.device
    img_tokens = self._img_to_tokens(x_chunk)
    L_img = img_tokens.shape[1]
    L_text = context_chunk.shape[1]

    ref_parts, grids = [], []
    for lat in ref_latents:
      tokens, grid = reference_latent_to_tokens(lat.to(device))
      if tokens.shape[0] != B:
        tokens = tokens[:1].expand(B, -1, -1) if tokens.shape[0] == 1 else tokens[:B]
      ref_parts.append(tokens)
      grids.append(grid)
    ref_tokens = torch.cat(ref_parts, dim=1)
    L_ref = ref_tokens.shape[1]
    L = L_text + L_ref + L_img

    x_full = torch.zeros(B, L, img_tokens.shape[-1], dtype=img_tokens.dtype, device=device)
    x_full[:, L_text + L_ref:] = img_tokens

    text_pos = torch.arange(L_text, device=device).view(-1, 1).expand(L_text, 3)
    ref_pos = reference_position_ids(grids, start_position=L_text, device=device)
    img_pos = self._image_position_ids(gh, gw, device)
    position_ids = torch.cat([text_pos, ref_pos, img_pos], dim=0).unsqueeze(0).expand(B, L, 3)

    indicator = torch.empty(B, L, dtype=torch.long, device=device)
    indicator[:, :L_text] = LLM_TOKEN_INDICATOR
    indicator[:, L_text:L_text + L_ref] = INPUT_IMAGE_LATENT_INDICATOR
    indicator[:, L_text + L_ref:] = OUTPUT_IMAGE_INDICATOR

    attn_mask = None
    if attn_mask_chunk is not None:
      segment_ids = torch.ones(B, L, dtype=torch.long, device=device)
      pad = (attn_mask_chunk == 0)
      segment_ids[:, :L_text][pad] = SEQUENCE_PADDING_INDICATOR
      indicator[:, :L_text][pad] = 0
      attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)

    out = self._backbone(context_chunk, x_full, t_chunk, position_ids, attn_mask, indicator,
                         ref_tokens=ref_tokens, ref_slice=(L_text, L_text + L_ref),
                         transformer_options=transformer_options)
    return self._tokens_to_img(out[:, L_text + L_ref:], gh, gw)

  def _forward(self, x, timesteps, context=None, attention_mask=None, transformer_options={}, ref_latents=None,
               ideogram46_prompt_strength=1.0, ideogram46_reference_strength=1.0, **kwargs):
    # Strengths of the Conditioning node (prompt_strength / reference_strength), contributed by
    # Ltamann (https://github.com/Ltamann). They scale the projected text and reference features.
    transformer_options = {**transformer_options,
                           "ideogram46_prompt_strength": float(ideogram46_prompt_strength),
                           "ideogram46_reference_strength": float(ideogram46_reference_strength)}
    bs, c, gh, gw = x.shape
    timesteps = 1.0 - timesteps

    if context is None:
      return -self._run_image_only(x, timesteps, gh, gw, transformer_options)
    if ref_latents:
      return -self._run_with_references(x, context, attention_mask, timesteps, ref_latents, gh, gw,
                                        transformer_options)
    return -self._run_conditional(x, context, attention_mask, timesteps, gh, gw, transformer_options)
