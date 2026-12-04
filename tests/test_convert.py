"""Converter: synthetic NF4 / split-qkv checkpoint -> streamed safetensors (bf16 and fp8)."""

import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ideogram46 import convert as conv

NF4_MAP = torch.tensor([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                        0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0])


def _fake_nf4(shape, blocksize=64, seed=0):
  g = torch.Generator().manual_seed(seed)
  n = shape[0] * shape[1]
  idx = torch.randint(0, 16, (n,), generator=g)
  absmax = torch.rand(n // blocksize, generator=g) + 0.5
  expected = (NF4_MAP[idx].view(-1, blocksize) * absmax.view(-1, 1)).view(shape)
  packed = ((idx[0::2] << 4) | idx[1::2]).to(torch.uint8).view(-1, 1)
  state = json.dumps({"quant_type": "nf4", "blocksize": blocksize, "dtype": "float32", "shape": list(shape)})
  return packed, absmax, torch.tensor(list(state.encode()), dtype=torch.uint8), expected


@pytest.fixture()
def fake_src(tmp_path):
  src = tmp_path / "Ideogram-4.6-dev-nf4"
  (src / "transformer").mkdir(parents=True)
  (src / "model_index.json").write_text("{}")
  g = torch.Generator().manual_seed(1)
  packed, absmax, state, expected = _fake_nf4((128, 64))
  sd = {
    "ref_latent_proj.weight": packed,
    "ref_latent_proj.weight.absmax": absmax,
    "ref_latent_proj.weight.quant_map": NF4_MAP.clone(),
    "ref_latent_proj.weight" + conv.NF4_SUFFIX: state,
    "ref_latent_proj.bias": torch.randn(128, generator=g).to(torch.bfloat16),
    "embed_image_indicator.weight": torch.randn(2, 64, generator=g).to(torch.bfloat16),
    "reference_latent_indicator.weight": torch.randn(2, 64, generator=g),
    "layers.0.attention.to_q.weight": torch.randn(64, 64, generator=g).to(torch.bfloat16),
    "layers.0.attention.to_k.weight": torch.randn(64, 64, generator=g).to(torch.bfloat16),
    "layers.0.attention.to_v.weight": torch.randn(64, 64, generator=g).to(torch.bfloat16),
    "layers.0.attention.to_out.0.weight": torch.randn(64, 64, generator=g).to(torch.bfloat16),
    "layers.0.feed_forward.w1.weight": torch.randn(96, 64, generator=g).to(torch.bfloat16),
    "counter": torch.tensor(7, dtype=torch.int64),
  }
  half = len(sd) // 2
  keys = sorted(sd)
  shards = {"a.safetensors": keys[:half], "b.safetensors": keys[half:]}
  for name, ks in shards.items():
    save_file({k: sd[k].contiguous() for k in ks}, str(src / "transformer" / name))
  (src / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
    json.dumps({"weight_map": {k: n for n, ks in shards.items() for k in ks}}))
  return src, sd, expected


def test_convert_bf16(fake_src, tmp_path):
  src, sd, expected = fake_src
  out = tmp_path / "out_bf16.safetensors"
  conv.convert_transformer(src, out, "bf16", "cpu")
  f = safe_open(str(out), "pt")
  assert f.metadata()["model_type"] == "ideogram46"
  assert torch.equal(f.get_tensor("ref_latent_proj.weight"), expected.to(torch.bfloat16))
  qkv = f.get_tensor("layers.0.attention.qkv.weight")
  assert torch.equal(qkv, torch.cat([sd[f"layers.0.attention.to_{p}.weight"] for p in "qkv"]))
  assert torch.equal(f.get_tensor("layers.0.attention.o.weight"), sd["layers.0.attention.to_out.0.weight"])
  assert f.get_tensor("reference_latent_indicator.weight").dtype == torch.bfloat16
  assert f.get_tensor("counter").item() == 7
  assert not any(k.endswith((".absmax", ".quant_map")) or "quant_state" in k or "to_q" in k for k in f.keys())


def test_convert_fp8_is_comfy_mixed_precision(fake_src, tmp_path):
  import comfy.utils

  src, sd, _ = fake_src
  out = tmp_path / "out_fp8.safetensors"
  conv.convert_transformer(src, out, "fp8", "cpu")
  f = safe_open(str(out), "pt")
  w = f.get_tensor("layers.0.attention.qkv.weight")
  assert w.dtype == torch.float8_e4m3fn
  scale = f.get_tensor("layers.0.attention.qkv.weight_scale")
  ref = torch.cat([sd[f"layers.0.attention.to_{p}.weight"] for p in "qkv"]).float()
  rel = ((w.float() * scale - ref).norm() / ref.norm()).item()
  assert rel < 0.05
  assert f.get_tensor("ref_latent_proj.weight").dtype == torch.bfloat16  # not in the fp8 set
  quant = comfy.utils.detect_layer_quantization({k: f.get_tensor(k) for k in f.keys()}, "")
  assert quant == {"mixed_ops": True}
  # same marker bytes as ComfyUI's own ideogram4_fp8_scaled.safetensors
  marker = bytes(f.get_tensor("layers.0.attention.qkv.comfy_quant").tolist())
  assert marker == b'{"format": "float8_e4m3fn"}'
  assert f.get_tensor("layers.0.attention.qkv.weight_scale").shape == ()


def _add_vae(src):
  (src / "vae").mkdir(exist_ok=True)
  save_file({"bn.running_mean": torch.arange(128.0), "bn.running_var": torch.ones(128),
             "decoder.conv_in.weight": torch.randn(4, 4)}, str(src / "vae" / "diffusion_pytorch_model.safetensors"))


def test_resolve_source_accepts_pasted_paths(fake_src):
  src, *_ = fake_src
  _add_vae(src)
  for text in (str(src), f'"{src}"', f"  {src / 'transformer'}  ", str(src / "vae" / "diffusion_pytorch_model.safetensors")):
    assert conv.resolve_source(text) == src
  with pytest.raises(ValueError, match="not found"):
    conv.resolve_source(str(src / "nope" / "deeper" / "x"))
  with pytest.raises(ValueError, match="transformer/ and vae/"):
    conv.resolve_source(str(src.parent))
  with pytest.raises(ValueError, match="Enter the folder"):
    conv.resolve_source('  ""  ')


def test_source_precision_and_names(fake_src):
  src, *_ = fake_src
  assert conv.source_precision(src) == "nf4"
  assert conv.transformer_file_name("nf4", "bf16") == "ideogram46_nf4_as_bf16.safetensors"
  assert conv.transformer_file_name("bf16", "fp8") == "ideogram46_fp8.safetensors"


def test_cancel_removes_partial_file(fake_src, tmp_path):
  src, *_ = fake_src
  out = tmp_path / "cancelled.safetensors"

  def cancel(done, total):
    raise KeyboardInterrupt

  with pytest.raises(KeyboardInterrupt):
    conv.convert_transformer(src, out, "bf16", "cpu", cancel)
  assert not out.exists() and not out.with_suffix(".safetensors.partial").exists()


def test_convert_node(fake_src, tmp_path, monkeypatch):
  import folder_paths

  from ideogram46.convert_node import Ideogram46ConvertWeights

  src, _, expected = fake_src
  _add_vae(src)
  models = tmp_path / "models"
  monkeypatch.setattr(folder_paths, "models_dir", str(models))
  # like ComfyUI: diffusion_models lists the legacy unet folder first
  monkeypatch.setattr(folder_paths, "get_folder_paths",
                      lambda kind: [str(models / "unet"), str(models / kind)] if kind == "diffusion_models"
                      else [str(models / kind)])
  monkeypatch.setattr(folder_paths, "get_filename_list", lambda kind: ["qwen3vl_8b_fp8_scaled.safetensors"])

  report = Ideogram46ConvertWeights.execute(f'"{src}"', "bf16", True, False).result[0]
  model = models / "diffusion_models" / "ideogram46_nf4_as_bf16.safetensors"
  vae = models / "vae" / "ideogram46_vae.safetensors"
  assert model.exists() and vae.exists()
  assert "written" in report and "qwen3vl_8b_fp8_scaled.safetensors found" in report
  with safe_open(str(model), "pt") as f:
    assert torch.equal(f.get_tensor("ref_latent_proj.weight"), expected.to(torch.bfloat16))
  with safe_open(str(vae), "pt") as f:
    assert f.get_tensor("bn.running_mean")[:4].tolist() == [0.0, 32.0, 64.0, 96.0]  # (pi,pj,c) -> (c,pi,pj)

  again = Ideogram46ConvertWeights.execute(str(src), "bf16", True, False).result[0]
  assert again.count("already exists") == 2
