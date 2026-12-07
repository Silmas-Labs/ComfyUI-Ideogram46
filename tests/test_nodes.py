"""Scheduler parity, model registration, and node behaviour with stub CLIP/VAE objects."""

import numpy as np
import pytest
import torch

from ideogram46 import sampling


@pytest.mark.parametrize("size", [(1024, 1024), (1536, 1024), (640, 1920)])
def test_sigmas_match_reference_sampler(size):
  from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals

  w, h = size
  steps = 12
  sched = get_schedule_for_resolution((h, w), known_mean=1.25, std=2.25, alpha=0.25)
  grid = make_step_intervals(steps)
  # reference loop: for i = N-1 .. 0: t = sched(grid[i+1]) -> s = sched(grid[i])
  ts = [float(sched(grid[i + 1].unsqueeze(0))) for i in range(steps - 1, -1, -1)] + [float(sched(grid[:1]))]
  ref_sigmas = torch.tensor([1.0 - t for t in ts])
  ours = sampling.ideogram46_sigmas(steps, w, h)
  assert ours.shape == (steps + 1,)
  assert torch.allclose(ours, ref_sigmas, atol=1e-6), (ours, ref_sigmas)
  assert ours[-1] > 0
  assert sampling.ideogram46_sigmas(steps, w, h, full_denoise_last_step=True)[-1] == 0


def test_denoise_takes_the_tail_of_a_longer_schedule():
  w, h, steps = 1536, 1024, 12
  full = sampling.ideogram46_sigmas(steps, w, h)
  assert torch.equal(sampling.ideogram46_sigmas(steps, w, h, denoise=1.0), full)
  for denoise in (0.75, 0.5, 0.3):
    ours = sampling.ideogram46_sigmas(steps, w, h, denoise=denoise)
    longer = sampling.ideogram46_sigmas(int(steps / denoise), w, h)
    assert ours.shape == (steps + 1,)
    assert torch.equal(ours, longer[-(steps + 1):])
    assert ours[0] < full[0] and ours[-1] == full[-1]
  assert sampling.ideogram46_sigmas(steps, w, h, denoise=0.5, full_denoise_last_step=True)[-1] == 0
  assert sampling.ideogram46_sigmas(steps, w, h, denoise=0.0).numel() == 0


def test_denoise_is_optional_so_older_api_workflows_validate():
  from ideogram46.nodes import Ideogram46Scheduler

  denoise = next(i for i in Ideogram46Scheduler.define_schema().inputs if i.id == "denoise")
  assert denoise.optional
  assert torch.equal(Ideogram46Scheduler.execute(12, 1024, 1024, 1.25, 2.25, 0.25, False).result[0],
                     sampling.ideogram46_sigmas(12, 1024, 1024))


def test_api_workflows_set_every_required_input():
  import json
  from pathlib import Path

  from ideogram46 import nodes

  ours = {c.define_schema().node_id: c for c in (nodes.Ideogram46Conditioning, nodes.Ideogram46Scheduler,
                                                  nodes.Ideogram46Snapback)}
  files = sorted((Path(__file__).resolve().parents[1] / "api_workflows").rglob("*.json"))
  assert files
  for path in files:
    for node_id, node in json.loads(path.read_text(encoding="utf-8")).items():
      cls = ours.get(node["class_type"])
      if cls is None:
        continue
      required = {i.id for i in cls.define_schema().inputs if not i.optional}
      missing = required - set(node["inputs"])
      assert not missing, f"{path.name} node {node_id} ({node['class_type']}) lacks {sorted(missing)}"


def test_snap_reference_size_matches_reference():
  from ideogram4.pipeline_ideogram4_6 import Ideogram4_6PipelineConfig, _snap_reference_size

  cfg = Ideogram4_6PipelineConfig()
  for size in [(1000, 750), (4096, 4096), (5000, 3000), (8192, 1400), (300, 257), (1024, 1024)]:
    assert sampling.snap_reference_size(*size) == _snap_reference_size(cfg, size)


def test_snapback_matches_reference():
  from PIL import Image
  from ideogram4.snapback import diff_snapback

  rng = np.random.default_rng(0)
  ref = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
  out = ref.copy()
  out[20:60, 30:90] = rng.integers(0, 255, (40, 60, 3), dtype=np.uint8)  # the "edit"
  out = np.clip(out.astype(int) + rng.integers(-3, 4, out.shape), 0, 255).astype(np.uint8)  # drift
  theirs = np.asarray(diff_snapback(Image.fromarray(out), Image.fromarray(ref)))
  ours, alpha = sampling.diff_snapback(out, ref)
  assert np.abs(ours.astype(int) - theirs.astype(int)).max() <= 1
  assert alpha.shape == (96, 128)


@pytest.mark.parametrize("shade_match", [True, False])
def test_snapback_without_opencv_matches_reference(shade_match):
  from PIL import Image
  from ideogram4.snapback import diff_snapback

  rng = np.random.default_rng(1)
  yy, xx = np.mgrid[0:160, 0:200]
  ref = np.stack([xx, yy, (xx + yy) // 2], -1).astype(np.uint8)  # smooth image, like a photo
  out = ref.copy()
  out[40:110, 50:150] = rng.integers(0, 255, (70, 100, 3), dtype=np.uint8)  # the "edit"
  out = np.clip(out.astype(int) + 6 + rng.integers(-2, 3, out.shape), 0, 255).astype(np.uint8)  # drift + shade
  theirs = np.asarray(diff_snapback(Image.fromarray(out), Image.fromarray(ref), shade_match=shade_match)).astype(int)
  ours, _ = sampling.diff_snapback(out, ref, shade_match=shade_match, ops=sampling.snapback_ops(prefer_cv2=False))
  diff = np.abs(ours.astype(int) - theirs)
  assert diff.max() <= 1 and diff.mean() < 0.25, (diff.mean(), diff.max())  # rounding only


def test_registry_picks_46_only_with_reference_weights():
  import comfy.model_detection
  import comfy.supported_models
  from ideogram46.registry import Ideogram46, register

  register()
  register()  # idempotent
  assert sum(m is Ideogram46 for m in comfy.supported_models.models) == 1
  unet_config = {"image_model": "ideogram4", "in_channels": 128, "num_layers": 34}
  cfg46 = comfy.model_detection.model_config_from_unet_config(unet_config, {"ref_latent_proj.weight": None})
  cfg4 = comfy.model_detection.model_config_from_unet_config(unet_config, {"embed_image_indicator.weight": None})
  assert type(cfg46) is Ideogram46
  assert type(cfg4) is comfy.supported_models.Ideogram4
  assert cfg46.unet_config["ref_in_channels"] == 512


class StubClip:
  def __init__(self):
    self.texts = []

  def tokenize(self, text):
    self.texts.append(text)
    return {"text": text}

  def encode_from_tokens_scheduled(self, tokens):
    return [[torch.zeros(1, 5, 8), {"pooled_output": None}]]


class StubVae:
  def __init__(self):
    self.inputs = []

  def encode(self, pixels):
    self.inputs.append(pixels)
    _, h, w, _ = pixels.shape
    return torch.zeros(1, 128, h // 16, w // 16)


def test_conditioning_node_text_to_image():
  from ideogram46.nodes import Ideogram46Conditioning

  clip = StubClip()
  out = Ideogram46Conditioning.execute(clip, "a cat", 1536, 1024, "first reference", 2)
  cond, latent, w, h = out.result
  assert clip.texts == ["<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n"]
  assert "reference_latents" not in cond[0][1]
  assert latent["samples"].shape == (2, 128, 64, 96)
  assert (w, h) == (1536, 1024)


def test_conditioning_node_edit():
  from ideogram46.nodes import Ideogram46Conditioning

  clip, vae = StubClip(), StubVae()
  img1 = torch.rand(1, 750, 1000, 3)
  img2 = torch.rand(2, 512, 512, 3)  # a batch: two references
  out = Ideogram46Conditioning.execute(clip, "make it green", 1024, 1024, "first reference", 1, vae=vae,
                                       image_1=img1, image_2=img2)
  cond, latent, w, h = out.result
  assert clip.texts == ["<|im_start|>user\nmake it green<|im_end|>\n"]
  assert len(cond[0][1]["reference_latents"]) == 3
  assert [tuple(p.shape[1:3]) for p in vae.inputs] == [(736, 992), (512, 512), (512, 512)]
  assert (w, h) == (992, 736)
  assert latent["samples"].shape == (1, 128, 46, 62)

  with pytest.raises(ValueError, match="VAE"):
    Ideogram46Conditioning.execute(clip, "x", 1024, 1024, "first reference", 1, image_1=img1)


def test_conditioning_input_text_to_image_is_passed_through():
  from ideogram46.nodes import Ideogram46Conditioning

  clip = StubClip()
  external = [[torch.randn(1, 12, 8), {"pooled_output": None, "attention_mask": torch.ones(1, 12)}]]
  cond, latent, w, h = Ideogram46Conditioning.execute(clip, "ignored", 1024, 768, "first reference", 1,
                                                      conditioning=external).result
  assert clip.texts == []  # the prompt widget is not encoded
  assert torch.equal(cond[0][0], external[0][0])
  assert (w, h) == (1024, 768)


def test_conditioning_input_edit_drops_generation_prompt():
  from ideogram46.nodes import Ideogram46Conditioning

  clip, vae = StubClip(), StubVae()
  emb = torch.randn(1, 12, 8)
  external = [[emb, {"pooled_output": None, "attention_mask": torch.ones(1, 12)}]]
  cond, *_ = Ideogram46Conditioning.execute(clip, "ignored", 1024, 1024, "first reference", 1, vae=vae,
                                            conditioning=external, image_1=torch.rand(1, 512, 512, 3)).result
  assert clip.texts == []
  assert torch.equal(cond[0][0], emb[:, :9])
  assert cond[0][1]["attention_mask"].shape == (1, 9)
  assert len(cond[0][1]["reference_latents"]) == 1
  assert external[0][0].shape[1] == 12 and "reference_latents" not in external[0][1]  # input untouched


def test_snapback_node_resizes_to_reference():
  from ideogram46.nodes import Ideogram46Snapback

  ref = torch.rand(1, 750, 1000, 3)
  gen = torch.rand(1, 736, 992, 3)
  image, edited = Ideogram46Snapback.execute(gen, ref, True, 15.0, 8.0, 60.0, True).result
  assert image.shape == (1, 750, 1000, 3)
  assert edited.shape == (1, 750, 1000)


def test_fit_output_size_shrinks_resolution_selector_16mp_sizes():
  import math
  ratios = [(1, 1), (2, 3), (3, 2), (3, 4), (4, 3), (9, 16), (16, 9), (21, 9)]
  for a, b in ratios:  # Resolution Selector's formula at 16 MP, multiple 16
    scale = math.sqrt(16 * 1024 * 1024 / (a * b))
    w, h = round(a * scale / 16) * 16, round(b * scale / 16) * 16
    fw, fh = sampling.fit_output_size(w, h)
    assert fw * fh <= sampling.MAX_PIXELS and fw % 16 == 0 and fh % 16 == 0
    assert abs((fw / fh) / (w / h) - 1) < 0.005  # within 0.5 % of the requested aspect
    sampling.check_image_size("fitted", fw, fh)
    if w * h <= sampling.MAX_PIXELS:
      assert (fw, fh) == (w, h)
  assert sampling.fit_output_size(3344, 5024) == (3328, 5008)
  assert sampling.fit_output_size(1024, 1024) == (1024, 1024)


def test_conditioning_strengths():
  from ideogram46.nodes import Ideogram46Conditioning

  clip = StubClip()
  cond, *_ = Ideogram46Conditioning.execute(clip, "a cat", 1024, 1024, "first reference", 1).result
  assert "ideogram46_prompt_strength" not in cond[0][1]  # defaults leave the conditioning unchanged

  external = [[torch.randn(1, 12, 8), {"pooled_output": None}]]
  cond, *_ = Ideogram46Conditioning.execute(clip, "x", 1024, 1024, "first reference", 1, conditioning=external,
                                            prompt_strength=0.1, reference_strength=0.5).result
  assert cond[0][1]["ideogram46_prompt_strength"] == 0.1
  assert cond[0][1]["ideogram46_reference_strength"] == 0.5
  assert torch.equal(cond[0][0], external[0][0])
  assert "ideogram46_prompt_strength" not in external[0][1]  # input untouched
