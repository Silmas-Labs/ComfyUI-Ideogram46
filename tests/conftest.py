"""Test setup: needs a ComfyUI checkout and the reference Ideogram 4.6 code.

  COMFYUI_PATH        path to a ComfyUI checkout (e.g. v0.47.0)
  IDEOGRAM46_REF_SRC  path to Ideogram-4.6-dev-code/src
"""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMFYUI_PATH = os.environ.get("COMFYUI_PATH")
REF_SRC = os.environ.get("IDEOGRAM46_REF_SRC")

if not COMFYUI_PATH or not REF_SRC:
  pytest.exit("set COMFYUI_PATH and IDEOGRAM46_REF_SRC", returncode=2)

sys.argv = sys.argv[:1] + ["--cpu"]  # comfy parses CLI args on import
sys.path.insert(0, COMFYUI_PATH)
sys.path.insert(0, REF_SRC)
sys.path.insert(0, str(ROOT))

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
