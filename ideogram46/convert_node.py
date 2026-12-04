"""Ideogram 4.6 Convert Weights: the weight conversion as a ComfyUI node (no command line)."""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import io, ui

from . import convert

VAE_FILE = "ideogram46_vae.safetensors"
FREE_SPACE_MARGIN = 2**30


def _models_dir(kind: str) -> Path:
  """models/<kind> of this ComfyUI if registered, else the first folder ComfyUI lists for it.

  (diffusion_models lists the legacy models/unet first.)
  """
  paths = [Path(p) for p in folder_paths.get_folder_paths(kind)]
  preferred = Path(folder_paths.models_dir) / kind
  return next((p for p in paths if p == preferred), paths[0])


def _gib(n: int) -> str:
  return f"{n / 2**30:.1f} GiB"


class Ideogram46ConvertWeights(io.ComfyNode):
  @classmethod
  def define_schema(cls) -> io.Schema:
    return io.Schema(
      node_id="Ideogram46ConvertWeights",
      display_name="Ideogram 4.6 Convert Weights",
      category="Ideogram 4.6",
      description=(
        "One-time setup: converts the Ideogram 4.6 dev download (Hugging Face, diffusers folder with "
        "transformer/ and vae/) into ComfyUI files in models/diffusion_models and models/vae. "
        "Takes a few minutes and blocks the queue meanwhile."
      ),
      inputs=[
        io.String.Input("weights_folder", default="",
                        tooltip=("The downloaded Ideogram-4.6-dev folder (or -fp8 / -nf4), the one that contains "
                                 "transformer/ and vae/. A pasted path with quotes works too.")),
        io.Combo.Input("format", options=["bf16", "fp8"], default="bf16",
                       tooltip="bf16: full quality, ~18.6 GB. fp8: ~10 GB, ~25% faster, nearly identical images."),
        io.Boolean.Input("convert_vae", default=True, tooltip="Also write the ComfyUI VAE (small, needed once)."),
        io.Boolean.Input("overwrite", default=False, tooltip="Convert again even if the output files exist."),
      ],
      outputs=[io.String.Output(display_name="report")],
      is_output_node=True,
    )

  @classmethod
  def fingerprint_inputs(cls, **kwargs):
    return time.time()  # always run: the result depends on files, not on the inputs alone

  @classmethod
  def execute(cls, weights_folder, format, convert_vae, overwrite) -> io.NodeOutput:
    report = cls.convert(weights_folder, format, convert_vae, overwrite)
    logging.info("Ideogram 4.6 Convert Weights:\n%s", report)
    return io.NodeOutput(report, ui=ui.PreviewText(report))

  @staticmethod
  def convert(weights_folder: str, fmt: str, convert_vae: bool, overwrite: bool) -> str:
    src = convert.resolve_source(weights_folder)
    source = convert.source_precision(src)
    dst = _models_dir("diffusion_models") / convert.transformer_file_name(source, fmt)
    vae_dst = _models_dir("vae") / VAE_FILE
    lines = [f"Source: {src} ({source} weights)"]

    todo_transformer = overwrite or not dst.exists()
    todo_vae = convert_vae and (overwrite or not vae_dst.exists())
    plan = convert.plan_transformer(src, fmt) if todo_transformer else []
    total = sum(map(convert.entry_nbytes, plan))
    if todo_vae:
      total += (src / "vae" / "diffusion_pytorch_model.safetensors").stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dst.parent).free
    if total + FREE_SPACE_MARGIN > free:
      raise RuntimeError(f"Not enough disk space in {dst.parent}: need {_gib(total)}, {_gib(free)} free.")

    bar = comfy.utils.ProgressBar(max(total, 1))
    offset = 0

    def progress(done: int, _: int) -> None:
      comfy.model_management.throw_exception_if_processing_interrupted()
      bar.update_absolute(offset + done, max(total, 1))

    t0 = time.time()
    if todo_transformer:
      convert.convert_transformer(src, dst, fmt, "cpu", progress, plan=plan)
      offset += sum(map(convert.entry_nbytes, plan))
      lines.append(f"Model: {dst.name} ({_gib(dst.stat().st_size)}) written to {dst.parent}")
    else:
      lines.append(f"Model: {dst.name} already exists, skipped (turn on overwrite to redo it)")
    if todo_vae:
      convert.convert_vae(src, vae_dst, progress)
      lines.append(f"VAE: {VAE_FILE} written to {vae_dst.parent}")
    elif convert_vae:
      lines.append(f"VAE: {VAE_FILE} already exists, skipped")
    bar.update_absolute(max(total, 1), max(total, 1))
    if todo_transformer or todo_vae:
      lines.append(f"Done in {time.time() - t0:.0f} s.")

    encoders = [n for n in folder_paths.get_filename_list("text_encoders")
                if all(part in n.lower() for part in ("qwen3", "vl", "8b"))]
    if encoders:
      lines.append(f"Text encoder: {encoders[0]} found.")
    else:
      lines.append("Text encoder: none found. Put the Qwen3-VL 8B text encoder that ComfyUI uses for "
                   "Ideogram 4 (qwen3vl_8b_fp8_scaled.safetensors) in models/text_encoders.")
    lines.append("Next: press R in the workflow (or reload the page) so the loaders list the new files, then "
                 "open Templates -> ComfyUI-Ideogram46 -> Ideogram 4.6 - Text to Image.")
    return "\n".join(lines)
