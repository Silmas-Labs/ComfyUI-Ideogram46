"""VAE parity: ComfyUI loading the converted ideogram46_vae vs the reference autoencoder
plus the reference latent normalization and token packing.

  IDEOGRAM46_WEIGHTS   the Ideogram 4.6 dev weights folder (for the original VAE)
  IDEOGRAM46_VAE       the converted ideogram46_vae.safetensors
"""

import os

import pytest
import torch
from safetensors.torch import load_file

WEIGHTS = os.environ.get("IDEOGRAM46_WEIGHTS")
CONVERTED = os.environ.get("IDEOGRAM46_VAE")
pytestmark = pytest.mark.skipif(not (WEIGHTS and CONVERTED), reason="set IDEOGRAM46_WEIGHTS and IDEOGRAM46_VAE")


@pytest.fixture(scope="module")
def vaes():
  import comfy.sd
  from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams, convert_diffusers_state_dict

  ref = AutoEncoder(AutoEncoderParams())
  ref.load_state_dict(convert_diffusers_state_dict(load_file(os.path.join(WEIGHTS, "vae",
                                                                          "diffusion_pytorch_model.safetensors"))))
  ref = ref.float().eval()
  comfy_vae = comfy.sd.VAE(sd=load_file(CONVERTED))
  return ref, comfy_vae


def _ref_norm():
  from ideogram4.latent_norm import get_latent_norm
  return get_latent_norm()


def test_encode_parity(vaes):
  from ideogram46.model import reference_latent_to_tokens

  ref, comfy_vae = vaes
  g = torch.Generator().manual_seed(0)
  img = torch.rand(1, 64, 96, 3, generator=g)  # ComfyUI IMAGE, 64x96 px
  img = (img * 255).round() / 255

  # reference: Ideogram4_6Pipeline._encode_reference_image
  x = img.permute(0, 3, 1, 2) * 2 - 1
  with torch.no_grad():
    z = ref.encoder(x)[:, :32].float()
  shift, scale = _ref_norm()
  s = shift.view(2, 2, 32).permute(2, 0, 1).repeat(1, z.shape[2] // 2, z.shape[3] // 2)
  c = scale.view(2, 2, 32).permute(2, 0, 1).repeat(1, z.shape[2] // 2, z.shape[3] // 2)
  z = (z - s) / c
  gh, gw = z.shape[2] // 4, z.shape[3] // 4
  ref_tokens = z.view(1, 32, gh, 4, gw, 4).permute(0, 2, 4, 3, 5, 1).reshape(gh * gw, 512)

  latent = comfy_vae.encode(img)
  ours, grid = reference_latent_to_tokens(latent.float())
  assert grid == (gh, gw)
  err = (ours[0] - ref_tokens).abs().max().item()
  print(f"[vae encode] max err {err:.3g}, scale {ref_tokens.abs().max().item():.3g}")
  assert err < 0.05


def test_decode_parity(vaes):
  from ideogram46.model import Ideogram46Transformer2DModel

  ref, comfy_vae = vaes
  g = torch.Generator().manual_seed(1)
  gh, gw = 4, 6
  tokens = torch.randn(1, gh * gw, 128, generator=g) * 0.5

  # reference: Ideogram4_6Pipeline._decode
  shift, scale = _ref_norm()
  z = tokens * scale + shift
  z = z.view(1, gh, gw, 2, 2, 32).permute(0, 5, 1, 3, 2, 4).reshape(1, 32, gh * 2, gw * 2)
  with torch.no_grad():
    ref_px = ((ref.decoder(z).float().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1)

  latent = Ideogram46Transformer2DModel._tokens_to_img(
    type("M", (), {"patch_size": 2, "ae_channels": 32})(), tokens, gh, gw)
  ours = comfy_vae.decode(latent).float().reshape(ref_px.shape)
  err = (ours - ref_px).abs().max().item()
  print(f"[vae decode] max err {err:.3g}")
  assert err < 0.03
