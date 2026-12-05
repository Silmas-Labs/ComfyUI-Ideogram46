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
                      alpha: float = DEFAULT_ALPHA, full_denoise_last_step: bool = False,
                      denoise: float = 1.0) -> torch.Tensor:
  """Descending ComfyUI sigmas (sigma = 1 - t) for the reference sampler.

  The mean is shifted by ``alpha * log(pixels / 512^2)``. The reference sampler stops at
  t_max (sigma ~5.5e-4); ``full_denoise_last_step`` sets the last sigma to exactly 0 instead.

  ``denoise`` < 1 (img2img, inpainting) works like ComfyUI's BasicScheduler: the schedule is
  built for ``int(steps / denoise)`` steps and its last ``steps`` steps are returned.
  ``denoise`` <= 0 returns no sigmas (the sampler then leaves the latent unchanged).
  """
  if denoise <= 0.0:
    return torch.FloatTensor([])
  total_steps = steps if denoise >= 1.0 else int(steps / denoise)
  mean = mu + alpha * math.log((width * height) / (512 * 512))
  u = torch.linspace(0.0, 1.0, total_steps + 1, dtype=torch.float32)
  sigmas = (1.0 - _schedule(u, mean, std)).flip(0)[-(steps + 1):].clone()
  if full_denoise_last_step:
    sigmas[-1] = 0.0
  return sigmas


def fit_output_size(width: int, height: int) -> tuple[int, int]:
  """Shrink a size that is over MAX_PIXELS to the closest fitting multiple-of-16 size.

  Resolution Selector rounds each side to the nearest multiple of 16, so "16 MP" can come
  out slightly above 4096x4096 (2:3 gives 3344x5024). Sizes within the limit are returned
  unchanged.
  """
  if width * height <= MAX_PIXELS:
    return width, height
  scale = math.sqrt(MAX_PIXELS / float(width * height))
  m = OUTPUT_MULTIPLE
  sides_w = {math.floor(width * scale / m) * m, math.ceil(width * scale / m) * m}
  sides_h = {math.floor(height * scale / m) * m, math.ceil(height * scale / m) * m}
  candidates = [(w, h) for w in sides_w for h in sides_h if w * h <= MAX_PIXELS]
  aspect = width / height
  return min(candidates, key=lambda c: (abs(c[0] / c[1] - aspect), -c[0] * c[1]))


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


def _ellipse_kernel(size: int) -> np.ndarray:
  """cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))."""
  r = c = size // 2
  k = np.zeros((size, size), dtype=bool)
  for i in range(size):
    dy = i - r
    if abs(dy) <= r:
      dx = int(round(c * np.sqrt((r * r - dy * dy) / (r * r)))) if r else 0
      k[i, max(c - dx, 0):min(c + dx + 1, size)] = True
  return k


# sRGB <-> CIE Lab (D65) with OpenCV's constants, for float RGB in [0, 1].
_RGB2XYZ = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169],
                     [0.019334, 0.119193, 0.950227]], dtype=np.float64)
_XYZ2RGB = np.array([[3.240479, -1.53715, -0.498535], [-0.969256, 1.875991, 0.041556],
                     [0.055648, -0.204043, 1.057311]], dtype=np.float64)
_WHITE = np.array([0.950456, 1.0, 1.088754])


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
  lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
  xyz = lin @ _RGB2XYZ.T / _WHITE
  f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
  y = xyz[..., 1]
  lightness = np.where(y > 0.008856, 116 * np.cbrt(y) - 16, 903.3 * y)
  return np.stack([lightness, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
  lightness, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
  y = np.where(lightness <= 903.3 * 0.008856, lightness / 903.3, ((lightness + 16) / 116) ** 3)
  fy = np.where(y <= 0.008856, 7.787 * y + 16 / 116, np.cbrt(y))
  fx, fz = a / 500 + fy, fy - b / 200
  inv = lambda t: np.where(t > 0.206893, t ** 3, (t - 16 / 116) / 7.787)  # noqa: E731
  xyz = np.stack([inv(fx), y, inv(fz)], -1) * _WHITE
  lin = xyz @ _XYZ2RGB.T
  return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.clip(lin, 0, None) ** (1 / 2.4) - 0.055)


class _ScipyOps:
  """The four OpenCV operations snapback uses, from scipy/numpy (both ship with ComfyUI)."""

  @staticmethod
  def blur(d, sigma):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(d, sigma, mode="mirror", truncate=4.0)  # cv2: 65 px kernel, BORDER_REFLECT_101

  @staticmethod
  def distance(outside):
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(outside).astype(np.float32)

  @staticmethod
  def dilate(core, size):
    from scipy.ndimage import binary_dilation
    return binary_dilation(core.astype(bool), structure=_ellipse_kernel(size))

  rgb_to_lab = staticmethod(_rgb_to_lab)
  lab_to_rgb = staticmethod(_lab_to_rgb)


class _Cv2Ops:
  """The reference implementation's OpenCV calls."""

  def __init__(self, cv2):
    self.cv2 = cv2

  def blur(self, d, sigma):
    return self.cv2.GaussianBlur(d, (0, 0), sigma)

  def distance(self, outside):
    return self.cv2.distanceTransform(outside.astype(np.uint8), self.cv2.DIST_L2, 5)

  def dilate(self, core, size):
    kernel = self.cv2.getStructuringElement(self.cv2.MORPH_ELLIPSE, (size, size))
    return self.cv2.dilate(core.astype(np.uint8), kernel).astype(bool)

  def rgb_to_lab(self, rgb):
    return np.asarray(self.cv2.cvtColor(rgb.astype(np.float32), self.cv2.COLOR_RGB2LAB))

  def lab_to_rgb(self, lab):
    return self.cv2.cvtColor(lab.astype(np.float32), self.cv2.COLOR_LAB2RGB)


def snapback_ops(prefer_cv2: bool = True):
  """OpenCV when installed (exactly the reference), else the scipy fallback."""
  if prefer_cv2:
    try:
      import cv2
      return _Cv2Ops(cv2)
    except ImportError:
      pass
  return _ScipyOps()


def diff_snapback(out_u8: np.ndarray, ref_u8: np.ndarray, *, change_thr: float = CHANGE_THRESHOLD,
                  blur: float = BLUR, feather: float = FEATHER, shade_match: bool = True,
                  mask: np.ndarray | None = None, ops=None) -> tuple[np.ndarray, np.ndarray]:
  """Restore the pixels of ``out`` that the edit did not change from ``ref``.

  Both are (H, W, 3) uint8 of the same size. Returns the result and the blend alpha
  (1 = edited pixel taken from the model output).
  """
  ops = ops or snapback_ops()
  out = out_u8.astype(np.float32)
  ref = ref_u8.astype(np.float32)

  d = np.abs(out - ref).mean(-1)
  if blur > 0:
    d = ops.blur(d, blur)
  core = d >= change_thr
  if mask is not None:
    core = core | (mask > 127)

  if feather > 0:
    dist = ops.distance(~core)
    a = np.clip(1.0 - dist / feather, 0.0, 1.0)
    a = a * a * (3 - 2 * a)
  else:
    a = core.astype(np.float32)

  if shade_match and core.any():
    ksz = 2 * max(int(round(feather)), 1) + 1
    ring = ops.dilate(core, ksz) & ~core
    if ring.sum() > 50:
      lo_lab = ops.rgb_to_lab(out.astype(np.uint8).astype(np.float32) / 255.0)
      lr_lab = ops.rgb_to_lab(ref.astype(np.uint8).astype(np.float32) / 255.0)
      for c in range(3):
        lo_lab[..., c] += float(lr_lab[..., c][ring].mean() - lo_lab[..., c][ring].mean())
      rgb = ops.lab_to_rgb(lo_lab)
      out = (rgb.clip(0, 1) * 255).round().astype(np.uint8).astype(np.float32)

  a = a[..., None]
  res = ref * (1 - a) + out * a
  return res.clip(0, 255).astype(np.uint8), a[..., 0].astype(np.float32)
