import type { AnnotationApproach, Tool, TrackedObject } from "../types/annotation";

export const TRACK_OBJECT_COLORS = [
  "#22c55e",
  "#38bdf8",
  "#f59e0b",
  "#e879f9",
  "#fb7185",
  "#a3e635",
  "#818cf8",
  "#2dd4bf",
] as const;

export const INITIAL_TRACKED_OBJECT: TrackedObject = {
  id: 1,
  name: "Object 1",
  color: TRACK_OBJECT_COLORS[0],
};

export const VIDEO_FRAME_INTERVAL_SECONDS = 0.5;
export const MAX_VIDEO_DURATION_SECONDS = 15;
export const MAX_VIDEO_FILE_BYTES = 100 * 1024 * 1024;
export const MAX_VIDEO_FRAME_DIMENSION = 1280;

/** Prompt markers keep these sizes in on-screen pixels, at any zoom level. */
export const POINT_SCREEN_RADIUS = 4;
export const POINT_OUTLINE_SCREEN_WIDTH = 1;
export const BOX_SCREEN_WIDTH = 2;

/** Reference ground-truth mask, drawn differently from SAM2's own masks. */
export const REFERENCE_MASK_COLOR = "#22d3ee";

/** How long the reference mask stays visible after its row is selected. */
export const REFERENCE_MASK_FLASH_MS = 2000;

/** Click within this many image pixels of the first vertex to close a polygon. */
export const POLYGON_CLOSE_DISTANCE = 12;
/** Minimum pointer travel, in image pixels, between freehand samples. */
export const FREEHAND_SAMPLE_DISTANCE = 2;
/** Outline stroke keeps this width in on-screen pixels, like the prompt chrome. */
export const OUTLINE_SCREEN_WIDTH = 2;

export const TOOL_LABELS: Record<Tool, string> = {
  positive: "Add object point",
  negative: "Add background point",
  box: "Draw a box",
  polygon: "Click vertices",
  freehand: "Trace outline",
};

export const TOOL_ICONS: Record<Tool, string> = {
  positive: "+",
  negative: "−",
  box: "□",
  polygon: "⬡",
  freehand: "✎",
};

export const OUTLINE_TOOLS = new Set<Tool>(["polygon", "freehand"]);

export const TOOLS_BY_APPROACH: Record<AnnotationApproach, Tool[]> = {
  sam2: ["positive", "negative", "box"],
  outline: ["polygon", "freehand"],
};
