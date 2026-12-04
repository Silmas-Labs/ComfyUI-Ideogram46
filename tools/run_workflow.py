"""Run an API-format workflow on a ComfyUI server and download the images it saves.

    python tools/run_workflow.py api_workflows/ideogram46_edit_api.json --server http://127.0.0.1:8188 \
        --image 4=photo.png --set 5.prompt="make the coat green" --set 7.noise_seed=3 --out results/
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

import requests


def upload_image(server: str, path: Path) -> str:
  with open(path, "rb") as f:
    r = requests.post(f"{server}/upload/image", files={"image": (path.name, f, "image/png")},
                      data={"overwrite": "true"}, timeout=120)
  r.raise_for_status()
  info = r.json()
  return f"{info['subfolder']}/{info['name']}" if info.get("subfolder") else info["name"]


def parse_value(text: str):
  try:
    return json.loads(text)
  except json.JSONDecodeError:
    return text


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("workflow", type=Path)
  ap.add_argument("--server", default="http://127.0.0.1:8188")
  ap.add_argument("--image", action="append", default=[], metavar="NODE=PATH",
                  help="Upload PATH and set it as the image of LoadImage node NODE.")
  ap.add_argument("--set", action="append", default=[], metavar="NODE.INPUT=VALUE",
                  help="Override a node input (VALUE parsed as JSON when possible).")
  ap.add_argument("--out", type=Path, default=Path("results"))
  ap.add_argument("--timeout", type=float, default=1800)
  args = ap.parse_args()

  wf = json.loads(args.workflow.read_text())
  for spec in args.image:
    node, path = spec.split("=", 1)
    wf[node]["inputs"]["image"] = upload_image(args.server, Path(path))
  for spec in args.set:
    target, value = spec.split("=", 1)
    node, name = target.split(".", 1)
    wf[node]["inputs"][name] = parse_value(value)

  r = requests.post(f"{args.server}/prompt", json={"prompt": wf, "client_id": str(uuid.uuid4())}, timeout=60)
  if r.status_code != 200:
    raise SystemExit(f"rejected ({r.status_code}): {r.text}")
  prompt_id = r.json()["prompt_id"]
  print(f"queued {prompt_id}")

  t0 = time.time()
  while True:
    h = requests.get(f"{args.server}/history/{prompt_id}", timeout=30).json()
    if prompt_id in h:
      entry = h[prompt_id]
      status = entry.get("status", {})
      if status.get("status_str") == "error":
        msgs = [m for m in status.get("messages", []) if m[0] == "execution_error"]
        raise SystemExit(f"execution error: {json.dumps(msgs, indent=1)[:4000]}")
      if status.get("completed"):
        break
    if time.time() - t0 > args.timeout:
      raise SystemExit("timed out")
    time.sleep(2)
  print(f"done in {time.time() - t0:.1f}s")

  args.out.mkdir(parents=True, exist_ok=True)
  for node_id, output in entry["outputs"].items():
    for img in output.get("images", []):
      params = {"filename": img["filename"], "subfolder": img["subfolder"], "type": img["type"]}
      data = requests.get(f"{args.server}/view", params=params, timeout=120).content
      dst = args.out / img["filename"]
      dst.write_bytes(data)
      print(f"saved {dst}")


if __name__ == "__main__":
  main()
