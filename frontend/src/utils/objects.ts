import { TRACK_OBJECT_COLORS } from "../constants/annotation.ts";
import type { CocoAnnotation, TrackedObject, VideoFramePrompts } from "../types/annotation.ts";

export function createEmptyPrompt(): VideoFramePrompts {
  return { points: [], box: null };
}

export function objectsFromAnnotations(annotations: CocoAnnotation[]): TrackedObject[] {
  return annotations.map((annotation, index) => ({
    id: index + 1,
    name: annotation.label ?? `${annotation.category_name} #${index + 1}`,
    color: TRACK_OBJECT_COLORS[index % TRACK_OBJECT_COLORS.length],
    annId: annotation.id,
  }));
}

export function nextTrackedObject(objects: TrackedObject[]): TrackedObject {
  const id = Math.max(0, ...objects.map((object) => object.id)) + 1;
  return {
    id,
    name: `Object ${id}`,
    color: TRACK_OBJECT_COLORS[(id - 1) % TRACK_OBJECT_COLORS.length],
  };
}
