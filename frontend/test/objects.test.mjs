import assert from "node:assert/strict";
import test from "node:test";

import { createEmptyPrompt, nextTrackedObject, objectsFromAnnotations } from "../src/utils/objects.ts";

test("creates empty prompt shape", () => {
  assert.deepEqual(createEmptyPrompt(), { points: [], box: null });
});

test("maps COCO annotations to tracked objects with stable names/colors", () => {
  const objects = objectsFromAnnotations([
    { id: 10, category_id: 1, category_name: "person", area: 1, label: "person #1" },
    { id: 11, category_id: 2, category_name: "car", area: 1 },
  ]);

  assert.equal(objects[0].name, "person #1");
  assert.equal(objects[0].annId, 10);
  assert.equal(objects[1].name, "car #2");
  assert.match(objects[0].color, /^#/);
});

test("nextTrackedObject uses next numeric id and cycles colors", () => {
  const next = nextTrackedObject([{ id: 1, name: "Object 1", color: "#22c55e" }]);
  assert.equal(next.id, 2);
  assert.equal(next.name, "Object 2");
  assert.match(next.color, /^#/);
});
