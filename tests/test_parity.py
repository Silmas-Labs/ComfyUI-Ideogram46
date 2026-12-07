"""Numerical parity: ComfyUI Ideogram 4.6 model vs the reference Ideogram4_6Transformer.

Both get the same small random weights and the same packed inputs (text, references,
image tokens), built the way the reference pipeline builds them.
"""

import pytest
import torch
from einops import rearrange

import comfy.ops
from ideogram4.constants import (
  IMAGE_POSITION_OFFSET,
  INPUT_IMAGE_LATENT_INDICATOR,
  LLM_TOKEN_INDICATOR,
  OUTPUT_IMAGE_INDICATOR,
)
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

from ideogram46.model import Ideogram46Transformer2DModel, reference_latent_to_tokens

HEADS, HEAD_DIM, LLM_DIM = 2, 32, 48
MROPE = (8, 4, 4)


def _models(dtype):
  torch.manual_seed(0)
  cfg = Ideogram4_6Config(emb_dim=HEADS * HEAD_DIM, num_layers=2, num_heads=HEADS, intermediate_size=96,
                          adanln_dim=24, llm_features_dim=LLM_DIM, rope_theta=5_000_000, mrope_section=MROPE)
  ref = Ideogram4_6Transformer(cfg)
  with torch.no_grad():
    for p in ref.parameters():
      p.normal_(0, 0.2)
  inv_freq = ref.rotary_emb.inv_freq.clone()
  ref = ref.to(dtype)
  ref.rotary_emb.inv_freq = inv_freq  # the pipeline keeps the fp32 table
  ours = Ideogram46Transformer2DModel(
    in_channels=128, num_layers=2, num_attention_heads=HEADS, attention_head_dim=HEAD_DIM, intermediate_size=96,
    adaln_dim=24, llm_features_dim=LLM_DIM, rope_theta=5_000_000, mrope_section=MROPE, norm_eps=1e-5,
    ref_in_channels=512, dtype=dtype, device="cpu", operations=comfy.ops.disable_weight_init)
  missing, unexpected = ours.load_state_dict(ref.state_dict(), strict=False)
  assert not unexpected and not [m for m in missing if "inv_freq" not in m], (missing, unexpected)
  return ref.eval(), ours.eval()


def _flux2_pack(z):
  """Unpacked 32-ch latent (B, 32, H, W) -> ComfyUI Flux2 layout (B, 128, H/2, W/2)."""
  return rearrange(z, "b c (i pi) (j pj) -> b (c pi pj) i j", pi=2, pj=2)


def _reference_tokens(z):
  """Reference pipeline packing of one normalized latent (1, 32, H, W) -> (gh*gw, 512)."""
  _, c, h, w = z.shape
  gh, gw = h // 4, w // 4
  return z.view(1, c, gh, 4, gw, 4).permute(0, 2, 4, 3, 5, 1).reshape(gh * gw, 512), (gh, gw)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-4), (torch.bfloat16, 3e-2)])
@pytest.mark.parametrize("ref_sizes", [[], [(8, 12)], [(8, 12), (16, 8)]])
def test_forward_parity(dtype, tol, ref_sizes):
  ref, ours = _models(dtype)
  g = torch.Generator().manual_seed(1)
  L_text, gh, gw = 7, 4, 6  # output: 4x6 tokens = 64x96 px
  text = torch.randn(1, L_text, LLM_DIM, generator=g)
  ref_latents_unpacked = [torch.randn(1, 32, h, w, generator=g) for h, w in ref_sizes]  # 8x-downsampled latents
  noise_tokens = torch.randn(1, gh * gw, 128, generator=g)
  t_val = 0.37

  # ---- reference: build the packed sequence like Ideogram4_6Pipeline._build_inputs ----
  toks, grids = zip(*[_reference_tokens(z) for z in ref_latents_unpacked]) if ref_sizes else ((), ())
  L_ref = sum(t.shape[0] for t in toks)
  L = L_text + L_ref + gh * gw
  pos = torch.zeros(1, L, 3, dtype=torch.long)
  pos[0, :L_text] = torch.arange(L_text).view(-1, 1).expand(L_text, 3)
  if L_ref:
    pos[0, L_text:L_text + L_ref] = Ideogram4_6Pipeline._reference_position_ids(None, list(grids), L_text)
  h_idx = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
  w_idx = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
  pos[0, L_text + L_ref:] = torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], 1) + IMAGE_POSITION_OFFSET
  indicator = torch.full((1, L), OUTPUT_IMAGE_INDICATOR)
  indicator[0, :L_text] = LLM_TOKEN_INDICATOR
  indicator[0, L_text:L_text + L_ref] = INPUT_IMAGE_LATENT_INDICATOR
  llm = torch.zeros(1, L, LLM_DIM)
  llm[0, :L_text] = text[0]
  refl = torch.zeros(1, L, 512)
  if L_ref:
    refl[0, L_text:L_text + L_ref] = torch.cat(toks)
  x = torch.zeros(1, L, 128)
  x[0, L_text + L_ref:] = noise_tokens[0]
  with torch.no_grad():
    v_ref = ref(llm_features=llm, x=x, ref_latents=refl, t=torch.tensor([t_val]), position_ids=pos,
                segment_ids=torch.ones(1, L, dtype=torch.long), indicator=indicator)[:, L_text + L_ref:]

  # ---- ComfyUI: latents in Flux2 layout, sigma = 1 - t, output is -v ----
  x_img = ours._tokens_to_img(noise_tokens, gh, gw).to(dtype)
  comfy_refs = [_flux2_pack(z).to(dtype) for z in ref_latents_unpacked] or None
  with torch.no_grad():
    out = ours(x_img, torch.tensor([1.0 - t_val]), context=text.to(dtype), ref_latents=comfy_refs)
  v_ours = -ours._img_to_tokens(out.float())

  err = (v_ours - v_ref.float()).abs().max().item()
  scale = v_ref.float().abs().max().item()
  print(f"[parity] {dtype} refs={ref_sizes}: max err {err:.3g}, output scale {scale:.3g}")
  assert err <= tol * max(scale, 1.0), f"max err {err} (scale {scale})"


def test_reference_token_packing():
  z = torch.randn(1, 32, 8, 12)
  ours, grid = reference_latent_to_tokens(_flux2_pack(z))
  theirs, grid_ref = _reference_tokens(z)
  assert grid == grid_ref
  assert torch.equal(ours[0], theirs)


@pytest.mark.parametrize("strength", [0.0, 0.1, 2.0])
def test_strengths_scale_the_projected_features(strength):
  """prompt_strength / reference_strength (contributed by Ltamann) equal scaling the projection layers."""
  _, ours = _models(torch.float32)
  _, scaled = _models(torch.float32)
  with torch.no_grad():
    for layer in (scaled.llm_cond_proj, scaled.ref_latent_proj):
      layer.weight.mul_(strength)
      layer.bias.mul_(strength)
  g = torch.Generator().manual_seed(2)
  text = torch.randn(1, 7, LLM_DIM, generator=g)
  x_img = torch.randn(1, 128, 4, 6, generator=g)
  refs = [torch.randn(1, 128, 4, 6, generator=g)]
  t = torch.tensor([0.6])
  with torch.no_grad():
    out = ours(x_img, t, context=text, ref_latents=refs, ideogram46_prompt_strength=strength,
               ideogram46_reference_strength=strength)
    expected = scaled(x_img, t, context=text, ref_latents=refs)
    default = ours(x_img, t, context=text, ref_latents=refs)
    explicit_one = ours(x_img, t, context=text, ref_latents=refs, ideogram46_prompt_strength=1.0,
                        ideogram46_reference_strength=1.0)
  assert torch.allclose(out, expected, atol=1e-5)
  assert torch.equal(default, explicit_one)
  assert not torch.allclose(out, default, atol=1e-3)
