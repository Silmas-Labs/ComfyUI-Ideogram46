// Keeps JSON captions intact in text fields that have dynamic prompts (e.g. CLIP Text Encode).
//
// ComfyUI's frontend runs dynamic prompts on such fields when a workflow is queued or exported:
// every {...} becomes a random choice from its |-separated options, and /* */ and // comments
// are removed. A JSON caption such as {"high_level_description": ...} therefore reaches the model
// without its braces, and a "//" would cut off the rest of the line.
//
// This extension leaves a field's text exactly as written when the whole text is a JSON object.
// Every other text, including real dynamic prompts like "a {red|blue} car" (which is never valid
// JSON), still goes through dynamic prompts unchanged.

import { app } from "../../scripts/app.js";

export function isJsonObject(text) {
  if (typeof text !== "string") return false;
  const trimmed = text.trim();
  if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) return false;
  try {
    const value = JSON.parse(trimmed);
    return value !== null && typeof value === "object" && !Array.isArray(value);
  } catch {
    return false;
  }
}

// The core Comfy.DynamicPrompts extension assigns widget.serializeValue in its own nodeCreated,
// before or after ours. A property setter stores whatever it assigns, and the getter always
// returns the wrapper, so the order of the two extensions doesn't matter.
export function keepJsonCaptions(widget) {
  if (widget.__ideogram46JsonCaptions) return;
  let inner = widget.serializeValue;
  const wrapper = function (...args) {
    if (isJsonObject(widget.value)) return widget.value;
    return typeof inner === "function" ? inner.apply(this ?? widget, args) : widget.value;
  };
  Object.defineProperty(widget, "serializeValue", {
    configurable: true,
    enumerable: true,
    get: () => wrapper,
    set: (fn) => {
      inner = fn;
    },
  });
  Object.defineProperty(widget, "__ideogram46JsonCaptions", { value: true });
}

if (app?.registerExtension) {
  app.registerExtension({
    name: "Ideogram46.JsonCaptions",
    nodeCreated(node) {
      for (const widget of node.widgets ?? []) {
        if (widget.dynamicPrompts) keepJsonCaptions(widget);
      }
    },
  });
}
