import { useState } from "react";
import { annotationApi } from "../services/annotationApi";
import { boxToPayload } from "../types/api";
import type { SavedAnnotation, SegmentResponse, TrackedObject, VideoFramePrompts } from "../types/annotation";
import { monotonicNow } from "../utils/time";

type Params = {
  file: File | null;
  imagePrompts: Record<number, VideoFramePrompts>;
  activeTrackedObjectId: number;
  activeTarget?: TrackedObject;
  selectedCocoImageId: number | null;
  annotationId: string;
  mask: SegmentResponse | null;
  totalInferenceMs: number;
  inferenceRuns: number;
  annotationStart: { current: number | null };
  onError: (message: string | null) => void;
  onSetImageMasks: (masks: Record<number, SegmentResponse>) => void;
  onSetMask: (mask: SegmentResponse | null) => void;
  onSetInferenceMs: (ms: number | null) => void;
  onAddInferenceRun: (ms: number) => void;
  onSetAnnotationSeconds: (seconds: number | null) => void;
  onSetSavedAnnotation: (value: SavedAnnotation | null) => void;
  onMarkSamDone: (objectId: number, iou: number) => void;
  onRefreshResults: () => void;
  isRunning: boolean;
  onSetIsRunning: (value: boolean) => void;
};

export function useImageSegmentation({
  file,
  imagePrompts,
  activeTrackedObjectId,
  activeTarget,
  selectedCocoImageId,
  annotationId,
  mask,
  totalInferenceMs,
  inferenceRuns,
  annotationStart,
  onError,
  onSetImageMasks,
  onSetMask,
  onSetInferenceMs,
  onAddInferenceRun,
  onSetAnnotationSeconds,
  onSetSavedAnnotation,
  onMarkSamDone,
  onRefreshResults,
  isRunning,
  onSetIsRunning,
}: Params) {
  const [isSavingAnnotation, setIsSavingAnnotation] = useState(false);

  async function runSegmentation() {
    if (!file) return;
    const promptedObjects = Object.entries(imagePrompts).filter(
      ([, prompt]) => prompt.points.length > 0 || prompt.box !== null,
    );
    if (!promptedObjects.length) return;
    onSetIsRunning(true);
    onError(null);
    onSetImageMasks({});
    onSetMask(null);
    const started = monotonicNow();
    try {
      const results = await Promise.all(
        promptedObjects.map(async ([objectId, prompt]) => {
          const form = new FormData();
          form.append("image", file);
          form.append(
            "prompt",
            JSON.stringify({
              points: prompt.points,
              box: boxToPayload(prompt.box),
            }),
          );
          const body = await annotationApi.segment(form);
          return [Number(objectId), body] as const;
        }),
      );
      const masksByObject = Object.fromEntries(results) as Record<number, SegmentResponse>;
      onSetImageMasks(masksByObject);
      onSetMask(masksByObject[activeTrackedObjectId] ?? null);
      const elapsed = monotonicNow() - started;
      onSetInferenceMs(elapsed);
      // Accumulate: finding a good mask takes several trials, and the reported cost
      // must be the total model time spent, not just the last run.
      onAddInferenceRun(elapsed);
    } catch (reason: unknown) {
      onError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      onSetIsRunning(false);
    }
  }

  async function acceptAnnotation() {
    if (annotationStart.current === null) return;
    const elapsedSeconds = (monotonicNow() - annotationStart.current) / 1000;
    const targetAnnotationId = activeTarget?.annId ?? Number(annotationId);
    if (selectedCocoImageId !== null && targetAnnotationId) {
      const prompts = imagePrompts[activeTrackedObjectId] ?? { points: [], box: null };
      setIsSavingAnnotation(true);
      onError(null);
      try {
        const body = await annotationApi.saveAnnotation({
          image_id: selectedCocoImageId,
          annotation_id: targetAnnotationId,
          elapsed_seconds: elapsedSeconds,
          // Total model time across every generation trial for this object, so the
          // stored cost reflects the trials needed to reach an acceptable mask.
          inference_seconds: totalInferenceMs / 1000,
          inference_runs: inferenceRuns,
          mask_png_base64: mask?.mask_png_base64,
          prompt: {
            points: prompts.points,
            box: boxToPayload(prompts.box),
          },
        });
        onSetSavedAnnotation(body);
        onRefreshResults();
        onSetAnnotationSeconds(elapsedSeconds);
        onMarkSamDone(activeTrackedObjectId, body.iou);
        annotationStart.current = null;
      } catch (reason: unknown) {
        onError(reason instanceof Error ? reason.message : String(reason));
      } finally {
        setIsSavingAnnotation(false);
      }
    } else {
      onSetAnnotationSeconds(elapsedSeconds);
      annotationStart.current = null;
    }
  }

  const canRun = Boolean(
    file && Object.values(imagePrompts).some((prompt) => prompt.points.length || prompt.box) && !isRunning,
  );

  return { isSavingAnnotation, runSegmentation, acceptAnnotation, canRun };
}
