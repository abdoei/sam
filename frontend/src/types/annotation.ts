export type Tool = "positive" | "negative" | "box" | "polygon" | "freehand";

export type PointPrompt = {
  x: number;
  y: number;
  label: 0 | 1;
};

export type BoxPrompt = {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
};

export type ImageSize = {
  width: number;
  height: number;
};

export type Viewport = ImageSize & { x: number; y: number };

export type HealthResponse = {
  status: string;
  model: {
    ready: boolean;
    installed: boolean;
    checkpoint_configured: boolean;
    config: string;
    device: string;
  };
};

export type SegmentResponse = {
  width: number;
  height: number;
  score: number;
  mask_png_base64: string;
};

export type CocoAnnotation = {
  id: number;
  category_id: number;
  category_name: string;
  area: number;
  label?: string;
  centroid?: { x: number; y: number } | null;
  bbox?: [number, number, number, number] | null;
};

export type CocoImage = {
  id: number;
  file_name: string;
  width: number;
  height: number;
  annotations: CocoAnnotation[];
};

export type SavedAnnotation = {
  saved: boolean;
  iou: number;
  dice: number;
  elapsed_seconds: number;
  manifest_path: string;
};

export type VideoFramePrompts = {
  points: PointPrompt[];
  box: BoxPrompt | null;
};

export type TrackedObject = {
  id: number;
  name: string;
  color: string;
  /** COCO annotation this object is scored against, when seeded from ground truth. */
  annId?: number;
  /** IoU from the accepted SAM2 annotation for this object. */
  samIou?: number;
  /** IoU from the scored manual outline annotation for this object. */
  outlineIou?: number;
  /** Whether this object has an accepted SAM2 annotation. */
  samDone?: boolean;
  /** Whether this object has a scored manual outline annotation. */
  outlineDone?: boolean;
};

export type VideoTrackResponse = {
  width: number;
  height: number;
  frame_count: number;
  mask_png_base64: Record<string, Array<string | null>>;
};

export type AnnotationApproach = "sam2" | "outline";
export type MediaMode = "image" | "video";
export type AppPage = "annotate" | "results" | "about";

export type OutlinePoint = { x: number; y: number };
export type OutlineRing = OutlinePoint[];
