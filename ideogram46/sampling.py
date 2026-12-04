"""Schedule, size rules and snapback for Ideogram 4.6 dev (ports of the reference code)."""

from __future__ import annotations

import math

import numpy as np
import torch

# Preset V4_6_TURBO_12, the only sampler preset of Ideogram 4.6 dev.
DEFAULT_STEPS = 12
DEFAULT_MU = 1.25
DEFAULT_STD = 2.25
DEFAULT_ALPHA = 0.25

_LOGSNR_MIN = -15.0
_LOGSNR_MAX = 18.0

# Size rules of the reference pipeline.
MIN_SIDE = 256
MAX_SIDE = 8192
MAX_PIXELS = 4096 * 4096
MAX_ASPECT = 6.0
OUTPUT_MULTIPLE = 16  # patch_size * ae_scale_factor
REFERENCE_MULTIPLE = 32  # reference_patch_size * ae_scale_factor
MAX_REFERENCE_PIXELS = 4096 * 4096
MAX_REFERENCE_TOKENS = 20480


def _schedule(u: torch.Tensor, mean: float, std: float) -> torch.Tensor:
  """Reference LogitNormalSchedule: grid point u in [0, 1] -> flow time t (0 = noise, 1 = image)."""
  u = u.to(torch.float64)
  t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
  t_min = 1.0 / (1.0 + math.exp(0.5 * _LOGSNR_MAX))
  t_max = 1.0 / (1.0 + math.exp(0.5 * _LOGSNR_MIN))
  return t.clamp(t_min, t_max).to(torch.float32)


def ideogram46_sigmas(steps: int, width: int, height: int, mu: float = DEFAULT_MU, std: float = DEFAULT_STD,
                      alpha: float = DEFAULT_ALPHA, full_denoise_last_step: bool = False) -> torch.Tensor:
  """Descending ComfyUI sigmas (sigma = 1 - t) for the reference sampler.

  The mean is shifted by ``alpha * log(pixels / 512^2)``. The reference sampler stops at
  t_max (sigma ~5.5e-4); ``full_denoise_last_step`` sets the last sigma to exactly 0 instead.
  """
  mean = mu + alpha * math.log((width * height) / (512 * 512))
  u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32)
  sigmas = (1.0 - _schedule(u, mean, std)).flip(0)
  if full_denoise_last_step:
    sigmas[-1] = 0.0
  return sigmas


def check_image_size(name: str, width: int, height: int) -> None:
  if (min(width, height) < MIN_SIDE or max(width, height) > MAX_SIDE or width * height > MAX_PIXELS
      or max(width, height) > MAX_ASPECT * min(width, height)):
    raise ValueError(
      f"{name} is {width}x{height}, outside the sizes Ideogram 4.6 supports: each side "
      f"{MIN_SIDE}-{MAX_SIDE} px, at most 4096x4096 px in total, aspect ratio at most 6:1")


def snap_reference_size(width: int, height: int) -> tuple[int, int]:
  """Reference pipeline: scale down to <= 4096^2 px, floor each side to a multiple of 32."""
  scale = min(1.0, (MAX_REFERENCE_PIXELS / float(width * height)) ** 0.5)
  new_w = max(REFERENCE_MULTIPLE, int(width * scale) // REFERENCE_MULTIPLE * REFERENCE_MULTIPLE)
  new_h = max(REFERENCE_MULTIPLE, int(height * scale) // REFERENCE_MULTIPLE * REFERENCE_MULTIPLE)
  return new_w, new_h


def image_to_uint8(image: torch.Tensor) -> np.ndarray:
  """ComfyUI IMAGE (H, W, 3) float in [0, 1] -> uint8 array."""
  return (image.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()


def uint8_to_image(arr: np.ndarray) -> torch.Tensor:
  return torch.from_numpy(arr.astype(np.float32) / 255.0)


def resize_uint8(arr: np.ndarray, width: int, height: int, method: str = "bicubic") -> np.ndarray:
  from PIL import Image
  resample = {"bicubic": Image.Resampling.BICUBIC, "lanczos": Image.Resampling.LANCZOS}[method]
  return np.asarray(Image.fromarray(arr).resize((width, height), resample))


# ---- snapback (port of ideogram4.snapback.diff_snapback) ----

CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0


def diff_snapback(out_u8: np.ndarray, ref_u8: np.ndarray, *, change_thr: float = CHANGE_THRESHOLD,
                  blur: float = BLUR, feather: float = FEATHER, shade_match: bool = True,
                  mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
  """Restore the pixels of ``out`` that the edit did not change from ``ref``.

  Both are (H, W, 3) uint8 of the same size. Returns the result and the blend alpha
  (1 = edited pixel taken from the model output).
  """
  import cv2

  out = out_u8.astype(np.float32)
  ref = ref_u8.astype(np.float32)

  d = np.abs(out - ref).mean(-1)
  if blur > 0:
    d = cv2.GaussianBlur(d, (0, 0), blur)
  core = d >= change_thr
  if mask is not None:
    core = core | (mask > 127)
  core = core.astype(np.uint8)

  if feather > 0:
    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    a = np.clip(1.0 - dist / feather, 0.0, 1.0)
    a = a * a * (3 - 2 * a)
  else:
    a = core.astype(np.float32)

  if shade_match and core.any():
    ksz = 2 * max(int(round(feather)), 1) + 1
    ring = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))).astype(bool) & ~core.astype(bool)
    if ring.sum() > 50:
      lo_lab = np.asarray(cv2.cvtColor(out.astype(np.uint8).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB))
      lr_lab = np.asarray(cv2.cvtColor(ref.astype(np.uint8).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB))
      for c in range(3):
        lo_lab[..., c] += float(lr_lab[..., c][ring].mean() - lo_lab[..., c][ring].mean())
      rgb = cv2.cvtColor(lo_lab, cv2.COLOR_LAB2RGB)
      out = (rgb.clip(0, 1) * 255).round().astype(np.uint8).astype(np.float32)

  a = a[..., None]
  res = ref * (1 - a) + out * a
  return res.clip(0, 255).astype(np.uint8), a[..., 0].astype(np.float32)
