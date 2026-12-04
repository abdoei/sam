import assert from "node:assert/strict";
import test from "node:test";

import { visibleLayers } from "../src/canvasLayers.mts";

test("prompting mode shows prompts and masks, not the manual outline", () => {
  const layers = visibleLayers("image", "sam2");

  assert.equal(layers.prompts, true);
  assert.equal(layers.draftBox, true);
  assert.equal(layers.masks, true);
  assert.equal(layers.promptChips, true);
  assert.equal(layers.rings, false);
  assert.equal(layers.outline, false);
});

test("outline mode hides the model's prompts and mask so the trace is not guided by them", () => {
  const layers = visibleLayers("image", "outline");

  assert.equal(layers.prompts, false);
  assert.equal(layers.draftBox, false);
  assert.equal(layers.masks, false);
  assert.equal(layers.promptChips, false);
  assert.equal(layers.rings, true);
  assert.equal(layers.outline, true);
});

test("video mode always shows prompts, even if the outline approach is still selected", () => {
  const layers = visibleLayers("video", "outline");

  assert.equal(layers.prompts, true);
  assert.equal(layers.masks, true);
  assert.equal(layers.rings, false);
  assert.equal(layers.outline, false);
});

test("the two conditions never draw at the same time", () => {
  for (const mode of ["image", "video"]) {
    for (const approach of ["sam2", "outline"]) {
      const layers = visibleLayers(mode, approach);
      assert.ok(
        !(layers.rings && layers.prompts),
        `${mode}/${approach} drew both conditions at once`,
      );
    }
  }
});
