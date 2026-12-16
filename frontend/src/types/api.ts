import type { BoxPrompt, PointPrompt } from "./annotation";

export type SegmentPromptPayload = {
  points: PointPrompt[];
  box: [number, number, number, number] | null;
};

export type SaveAnnotationPayload = {
  image_id: number;
  annotation_id: number;
  elapsed_seconds: number;
  inference_seconds?: number;
  inference_runs?: number;
  mask_png_base64?: string;
  prompt?: SegmentPromptPayload;
};

export type SavePolygonPayload = {
  image_id: number;
  annotation_id: number;
  elapsed_seconds: number;
  parts: [number, number][][];
  mode: "polygon" | "freehand";
};

export function boxToPayload(box: BoxPrompt | null): [number, number, number, number] | null {
  return box ? [box.x0, box.y0, box.x1, box.y1] : null;
}
