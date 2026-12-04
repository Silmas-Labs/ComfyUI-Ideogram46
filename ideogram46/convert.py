"""Ideogram 4.6 dev weights (diffusers layout) -> ComfyUI model files.

Shared by tools/convert_ideogram46.py (command line) and the Ideogram 4.6 Convert Weights
node. No ComfyUI imports: only torch and safetensors.

Transformer keys are kept (ComfyUI's Ideogram 4 module names match); diffusers split
q/k/v projections are fused. NF4 (bitsandbytes) and the reference weight-only FP8
format are dequantized with plain torch, no bitsandbytes needed. The output is
written one tensor at a time, so the conversion needs little RAM.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import time
from pathlib import Path
from typing import Callable

import torch
from safetensors import safe_open

NF4_SUFFIX = ".quant_state.bitsandbytes__nf4"
BNB_SIBLINGS = (".absmax", ".quant_map", ".nested_absmax", ".nested_quant_map")
FP8_SCALE_SUFFIX = ".weight_scale"
# Layers --format fp8 quantizes: the bulk of the parameters (attention and MLP of every
# block). Everything else (embeddings, adaLN, projections, norms) stays bf16.
FP8_LAYER_RE = re.compile(r"^layers\.\d+\.(attention\.(qkv|o)|feed_forward\.w[123])\.weight$")
FP8_MAX = 448.0

ST_DTYPES = {
  torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.float8_e4m3fn: "F8_E4M3",
  torch.uint8: "U8", torch.int64: "I64", torch.int32: "I32", torch.bool: "BOOL",
}
ST_DTYPE_BY_NAME = {v: k for k, v in ST_DTYPES.items()}


# ---------------------------------------------------------------- reading

def open_checkpoint(folder: Path) -> dict[str, object]:
  """Map every tensor name of a (sharded) safetensors folder to an open safe_open handle."""
  index = folder / "diffusion_pytorch_model.safetensors.index.json"
  if not index.exists():
    index = next(iter(folder.glob("*.safetensors.index.json")), None)
  if index is not None:
    files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
  else:
    files = [p.name for p in sorted(folder.glob("*.safetensors"))]
  handles = {}
  for fname in files:
    f = safe_open(str(folder / fname), "pt")
    for key in f.keys():
      handles[key] = f
  return handles


def dequantize_nf4(packed: torch.Tensor, absmax: torch.Tensor, quant_map: torch.Tensor, state: dict,
                   device: str) -> torch.Tensor:
  """bitsandbytes NF4 (no double quantization) -> float32. High nibble first."""
  if "nested_absmax" in state or state.get("quant_type") != "nf4":
    raise ValueError(f"unsupported bnb 4-bit state: {state}")
  shape = state["shape"]
  n = math.prod(shape)
  blocksize = int(state["blocksize"])
  p = packed.to(device).view(-1)
  idx = torch.stack([(p >> 4) & 0xF, p & 0xF], dim=-1).view(-1)[:n].long()
  values = quant_map.to(device, torch.float32)[idx]
  nblocks = absmax.numel()
  pad = nblocks * blocksize - n
  if pad:
    values = torch.nn.functional.pad(values, (0, pad))
  values = (values.view(nblocks, blocksize) * absmax.to(device, torch.float32).view(-1, 1)).view(-1)[:n]
  return values.view(shape)


Entry = tuple[str, torch.dtype, list[int], Callable[[], torch.Tensor]]


def source_entries(folder: Path, device: str) -> dict[str, Entry]:
  """Lazily dequantized tensors of a checkpoint folder: name -> (name, dtype, shape, loader)."""
  raw = open_checkpoint(folder)
  entries: dict[str, Entry] = {}
  for key, handle in raw.items():
    if key.endswith(NF4_SUFFIX) or key.endswith(BNB_SIBLINGS) or key.endswith(FP8_SCALE_SUFFIX):
      continue
    qs_key = key + NF4_SUFFIX
    if qs_key in raw:
      state = json.loads(bytes(raw[qs_key].get_tensor(qs_key).tolist()).decode())

      def load(key=key, handle=handle, state=state):
        return dequantize_nf4(handle.get_tensor(key), raw[key + ".absmax"].get_tensor(key + ".absmax"),
                              raw[key + ".quant_map"].get_tensor(key + ".quant_map"), state,
                              device).to(torch.bfloat16).cpu()
      entries[key] = (key, torch.bfloat16, list(state["shape"]), load)
      continue

    sl = handle.get_slice(key)
    shape, st_dtype = list(sl.get_shape()), sl.get_dtype()
    if st_dtype in ("F8_E4M3", "F8_E5M2"):
      def load(key=key, handle=handle):
        w = handle.get_tensor(key).to(device, torch.float32)
        scale_key = key + "_scale"
        if scale_key in raw:
          s = raw[scale_key].get_tensor(scale_key).to(device, torch.float32)
          w = w * (s.view(-1, *([1] * (w.dim() - 1))) if s.numel() > 1 else s)
        return w.to(torch.bfloat16).cpu()
      entries[key] = (key, torch.bfloat16, shape, load)
    elif st_dtype in ("BF16", "F16", "F32", "F64"):
      entries[key] = (key, torch.bfloat16, shape, lambda key=key, handle=handle: handle.get_tensor(key).to(torch.bfloat16))
    else:
      entries[key] = (key, ST_DTYPE_BY_NAME[st_dtype], shape, lambda key=key, handle=handle: handle.get_tensor(key))
  return entries


def fuse_diffusers_attention(entries: dict[str, Entry]) -> dict[str, Entry]:
  """diffusers to_q/to_k/to_v + to_out.0 -> fused attention.qkv + attention.o."""
  if not any(k.endswith(".attention.to_q.weight") for k in entries):
    return entries
  out, split = {}, {}
  for key, entry in entries.items():
    m = re.match(r"^(.*)\.attention\.(to_q|to_k|to_v)\.weight$", key)
    if m:
      split.setdefault(m.group(1), {})[m.group(2)] = entry
    elif key.endswith(".attention.to_out.0.weight"):
      name = key[: -len(".to_out.0.weight")] + ".o.weight"
      out[name] = (name, entry[1], entry[2], entry[3])
    else:
      out[key] = entry
  for base, parts in split.items():
    q, k, v = parts["to_q"], parts["to_k"], parts["to_v"]
    name = base + ".attention.qkv.weight"
    shape = [q[2][0] + k[2][0] + v[2][0], *q[2][1:]]
    out[name] = (name, q[1], shape, lambda q=q, k=k, v=v: torch.cat([q[3](), k[3](), v[3]()], dim=0))
  return out


def to_fp8_entries(entries: dict[str, Entry]) -> list[Entry]:
  """ComfyUI mixed-precision fp8: per-tensor scaled float8_e4m3fn + comfy_quant marker."""
  marker = torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8)
  out: list[Entry] = []
  for name in sorted(entries):
    _, dtype, shape, load = entries[name]
    if not FP8_LAYER_RE.match(name):
      out.append(entries[name])
      continue
    cache: dict[str, torch.Tensor] = {}

    def weight(load=load, cache=cache):
      w = load().float()
      scale = (w.abs().max() / FP8_MAX).clamp(min=1e-12)
      cache["scale"] = scale.reshape(())
      return (w / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)

    out.append((name, torch.float8_e4m3fn, shape, weight))
    out.append((name + "_scale", torch.float32, [], lambda cache=cache: cache.pop("scale")))
    base = name[: -len(".weight")]
    out.append((base + ".comfy_quant", torch.uint8, [marker.numel()], lambda: marker.clone()))
  return out


# ---------------------------------------------------------------- writing

# progress(bytes_written, total_bytes); may raise to cancel (the partial file is removed).
Progress = Callable[[int, int], None]


def entry_nbytes(entry: Entry) -> int:
  return math.prod(entry[2]) * torch.empty((), dtype=entry[1]).element_size()


def print_progress(every: int = 2**30) -> Progress:
  state = {"next": 0, "t0": time.time()}

  def report(done: int, total: int) -> None:
    if done >= state["next"] or done == total:
      state["next"] = done + every
      print(f"  {done / 2**30:.1f}/{total / 2**30:.1f} GiB, {time.time() - state['t0']:.0f}s", flush=True)
  return report


def save_streaming(path: Path, entries: list[Entry], metadata: dict[str, str],
                   progress: Progress | None = None) -> None:
  """Write a safetensors file tensor by tensor (entries are produced in order).

  The data goes to <path>.partial, renamed to <path> only when complete.
  """
  progress = progress or print_progress()
  header, offset = {}, 0
  for entry in entries:
    name, dtype, shape, _ = entry
    nbytes = entry_nbytes(entry)
    header[name] = {"dtype": ST_DTYPES[dtype], "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
    offset += nbytes
  header["__metadata__"] = metadata
  hb = json.dumps(header, separators=(",", ":")).encode()
  hb += b" " * (-len(hb) % 8)
  tmp = path.with_suffix(path.suffix + ".partial")
  path.parent.mkdir(parents=True, exist_ok=True)
  done = 0
  try:
    with open(tmp, "wb") as f:
      f.write(struct.pack("<Q", len(hb)))
      f.write(hb)
      for name, dtype, shape, load in entries:
        t = load()
        if t.dtype != dtype or list(t.shape) != list(shape):
          raise RuntimeError(f"{name}: produced {t.dtype} {list(t.shape)}, planned {dtype} {shape}")
        f.write(t.contiguous().view(-1).view(torch.uint8).numpy().tobytes())
        done += t.numel() * t.element_size()
        progress(done, offset)
    os.replace(tmp, path)
  except BaseException:
    tmp.unlink(missing_ok=True)
    raise


def plan_transformer(src: Path, fmt: str, device: str = "cpu") -> list[Entry]:
  """The tensors of the ComfyUI transformer file, in write order (nothing is loaded yet)."""
  entries = fuse_diffusers_attention(source_entries(src / "transformer", device))
  for required in ("embed_image_indicator.weight", "ref_latent_proj.weight", "reference_latent_indicator.weight"):
    if required not in entries:
      raise KeyError(f"{required} missing: not an Ideogram 4.6 transformer?")
  return to_fp8_entries(entries) if fmt == "fp8" else [entries[k] for k in sorted(entries)]


def convert_transformer(src: Path, dst: Path, fmt: str, device: str, progress: Progress | None = None,
                        plan: list[Entry] | None = None) -> None:
  print(f"transformer: reading {src / 'transformer'}")
  plan = plan if plan is not None else plan_transformer(src, fmt, device)
  print(f"transformer: -> {dst} ({fmt}, {sum(map(entry_nbytes, plan)) / 2**30:.1f} GiB)")
  save_streaming(dst, plan, {"model_type": "ideogram46", "source": src.name, "format": fmt}, progress)
  print(f"transformer: done, {dst.stat().st_size / 2**30:.1f} GiB")


def convert_vae(src: Path, dst: Path, progress: Progress | None = None) -> None:
  """Copy the 4.6 VAE, reordering its batch-norm latent statistics for ComfyUI.

  The reference pipeline applies the 128 statistics in (patch row, patch col, channel)
  order; ComfyUI's Flux2 VAE indexes the same buffer as (channel, patch row, patch col).
  """
  path = src / "vae" / "diffusion_pytorch_model.safetensors"
  f = safe_open(str(path), "pt")
  entries: list[Entry] = []
  for key in sorted(f.keys()):
    t = f.get_tensor(key)
    if key in ("bn.running_mean", "bn.running_var"):
      t = t.view(2, 2, 32).permute(2, 0, 1).reshape(-1).contiguous()
    entries.append((key, t.dtype, list(t.shape), lambda t=t: t))
  save_streaming(dst, entries, {"model_type": "ideogram46_vae", "source": src.name,
                                "note": "bn stats reordered (pi,pj,c) -> (c,pi,pj) for ComfyUI"}, progress)
  print(f"vae: -> {dst}")


# ---------------------------------------------------------------- source folder

def resolve_source(text: str) -> Path:
  """The weights folder from what a user typed or pasted.

  Accepts surrounding quotes (Windows "Copy as path") and a path to the folder's
  transformer/ or vae/ subfolder or to a file inside it.
  """
  cleaned = text.strip().strip('"').strip("'").strip()
  if not cleaned:
    raise ValueError("Enter the folder you downloaded Ideogram 4.6 dev into (it contains transformer/ and vae/).")
  path = Path(cleaned).expanduser()
  for candidate in (path, *path.parents[:2]):
    if (candidate / "transformer").is_dir() and (candidate / "vae").is_dir():
      return candidate
  if not path.exists():
    raise ValueError(f"Folder not found: {path}")
  raise ValueError(f"{path} is not an Ideogram 4.6 dev download: expected a folder with transformer/ and vae/ "
                   "subfolders (Ideogram-4.6-dev, -fp8 or -nf4 from Hugging Face).")


def source_precision(src: Path) -> str:
  """'nf4', 'fp8' or 'bf16': how the transformer of a weights folder is stored."""
  handles = open_checkpoint(src / "transformer")
  if any(k.endswith(NF4_SUFFIX) for k in handles):
    return "nf4"
  for key, handle in handles.items():
    if key.endswith(".weight") and handle.get_slice(key).get_dtype() in ("F8_E4M3", "F8_E5M2"):
      return "fp8"
  return "bf16"


def transformer_file_name(source: str, fmt: str) -> str:
  """ideogram46_<fmt>.safetensors, or ideogram46_<source>_as_<fmt> for quantized downloads."""
  return f"ideogram46_{fmt}.safetensors" if source == "bf16" else f"ideogram46_{source}_as_{fmt}.safetensors"
