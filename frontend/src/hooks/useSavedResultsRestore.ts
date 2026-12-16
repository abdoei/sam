import { useEffect } from "react";
import type { ResultsResponse } from "../ResultsPage";
import type { MediaMode, TrackedObject } from "../types/annotation";

type Params = {
  mediaMode: MediaMode;
  results: ResultsResponse | null;
  selectedCocoImageId: number | null;
  setTrackedObjects: (update: (current: TrackedObject[]) => TrackedObject[]) => void;
};

/**
 * Marks previously annotated objects as done when an image is opened, so
 * completed work is not repeated.
 */
export function useSavedResultsRestore({
  mediaMode,
  results,
  selectedCocoImageId,
  setTrackedObjects,
}: Params) {
  useEffect(() => {
    if (mediaMode !== "image" || selectedCocoImageId === null) return;
    const samDone = new Set<number>();
    const outlineDone = new Set<number>();
    const samIou = new Map<number, number>();
    const outlineIou = new Map<number, number>();
    for (const entry of results?.methods ?? []) {
      for (const row of entry.results) {
        if (row.image_id !== selectedCocoImageId) continue;
        if (entry.method === "sam2") {
          samDone.add(row.ann_id);
          samIou.set(row.ann_id, row.iou);
        }
        if (entry.method === "polygon") {
          outlineDone.add(row.ann_id);
          outlineIou.set(row.ann_id, row.iou);
        }
      }
    }
    setTrackedObjects((current) =>
      current.map((object) => {
        if (object.annId === undefined) return object;
        const nextSamDone = samDone.has(object.annId);
        const nextOutlineDone = outlineDone.has(object.annId);
        const nextSamIou = samIou.get(object.annId);
        const nextOutlineIou = outlineIou.get(object.annId);
        if (
          object.samDone === nextSamDone &&
          object.outlineDone === nextOutlineDone &&
          object.samIou === nextSamIou &&
          object.outlineIou === nextOutlineIou
        ) {
          return object;
        }
        return {
          ...object,
          samDone: nextSamDone,
          outlineDone: nextOutlineDone,
          samIou: nextSamIou,
          outlineIou: nextOutlineIou,
        };
      }),
    );
  }, [mediaMode, results, selectedCocoImageId]);
}
