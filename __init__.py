"""ComfyUI nodes for Ideogram 4.6 dev (open weights)."""

# Frontend extension: keeps JSON captions intact in dynamic-prompt fields (web/json_captions.js).
WEB_DIRECTORY = "./web"

if __package__:  # skipped when pytest imports this file outside ComfyUI
  from .ideogram46.registry import register

  register()

  async def comfy_entrypoint():
    from .ideogram46.nodes import Ideogram46Extension
    return Ideogram46Extension()
