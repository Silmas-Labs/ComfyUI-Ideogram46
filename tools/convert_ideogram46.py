"""Convert Ideogram 4.6 dev weights (diffusers layout) into ComfyUI model files.

Input: a local copy of ideogram-ai/Ideogram-4.6-dev (bf16), -fp8 or -nf4.
Output:
  diffusion_models/ideogram46_<format>.safetensors   the transformer
  vae/ideogram46_vae.safetensors                    the VAE, with ComfyUI-ordered latent stats

    python tools/convert_ideogram46.py --src C:/GitHub/Ideogram-4.6-dev-nf4 \
        --comfy-models C:/GitHub/ComfyUI/models --format bf16

The text encoder is stock Qwen3-VL-8B: use ComfyUI's qwen3vl_8b (e.g.
qwen3vl_8b_fp8_scaled.safetensors) with Load CLIP, type ideogram4.

The same conversion runs inside ComfyUI with the Ideogram 4.6 Convert Weights node.
The code lives in ideogram46/convert.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ideogram46.convert import convert_transformer, convert_vae


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--src", required=True, type=Path, help="Ideogram 4.6 dev weights folder (diffusers layout).")
  ap.add_argument("--comfy-models", type=Path, help="ComfyUI models folder; files go to diffusion_models/ and vae/.")
  ap.add_argument("--transformer-out", type=Path, help="Explicit output path for the transformer.")
  ap.add_argument("--vae-out", type=Path, help="Explicit output path for the VAE.")
  ap.add_argument("--format", choices=["bf16", "fp8"], default="bf16",
                  help="bf16 (~18.6 GB) or ComfyUI scaled fp8 (~10 GB).")
  ap.add_argument("--skip-transformer", action="store_true")
  ap.add_argument("--skip-vae", action="store_true")
  ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                  help="Device used for dequantization.")
  args = ap.parse_args()

  if not (args.src / "model_index.json").exists():
    sys.exit(f"{args.src} has no model_index.json; pass the Ideogram 4.6 dev weights folder")
  if not args.skip_transformer:
    dst = args.transformer_out or (args.comfy_models / "diffusion_models" / f"ideogram46_{args.format}.safetensors"
                                   if args.comfy_models else None)
    if dst is None:
      sys.exit("pass --comfy-models or --transformer-out")
    convert_transformer(args.src, dst, args.format, args.device)
  if not args.skip_vae:
    dst = args.vae_out or (args.comfy_models / "vae" / "ideogram46_vae.safetensors" if args.comfy_models else None)
    if dst is None:
      sys.exit("pass --comfy-models or --vae-out")
    convert_vae(args.src, dst)


if __name__ == "__main__":
  main()
