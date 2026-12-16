import { nextTrackedObject } from "../utils/objects";
import type { Dispatch, SetStateAction } from "react";
import type {
  AnnotationApproach,
  MediaMode,
  SavedAnnotation,
  SegmentResponse,
  TrackedObject,
  VideoFramePrompts,
} from "../types/annotation";

type Params = {
  trackedObjects: TrackedObject[];
  activeTrackedObjectId: number;
  mediaMode: MediaMode;
  annotationApproach: AnnotationApproach;
  currentVideoFrame: number;
  annotationStart: { current: number | null };
  setTrackedObjects: Dispatch<SetStateAction<TrackedObject[]>>;
  setActiveTrackedObjectId: Dispatch<SetStateAction<number>>;
  setVideoPrompts: Dispatch<SetStateAction<Record<number, Record<number, VideoFramePrompts>>>>;
  setVideoMasks: Dispatch<SetStateAction<Record<string, Array<string | null>>>>;
  setImagePrompts: Dispatch<SetStateAction<Record<number, VideoFramePrompts>>>;
  setImageMasks: Dispatch<SetStateAction<Record<number, SegmentResponse>>>;
  imageMasks: Record<number, SegmentResponse>;
  setMask: Dispatch<SetStateAction<SegmentResponse | null>>;
  setError: Dispatch<SetStateAction<string | null>>;
  setInferenceMs: Dispatch<SetStateAction<number | null>>;
  setTotalInferenceMs: Dispatch<SetStateAction<number>>;
  setInferenceRuns: Dispatch<SetStateAction<number>>;
  setAnnotationSeconds: Dispatch<SetStateAction<number | null>>;
  setSavedAnnotation: Dispatch<SetStateAction<SavedAnnotation | null>>;
  resetBox: () => void;
  clearOutline: () => void;
};

export function useObjectLifecycle({
  trackedObjects,
  activeTrackedObjectId,
  mediaMode,
  annotationApproach,
  currentVideoFrame,
  annotationStart,
  setTrackedObjects,
  setActiveTrackedObjectId,
  setVideoPrompts,
  setVideoMasks,
  setImagePrompts,
  setImageMasks,
  imageMasks,
  setMask,
  setError,
  setInferenceMs,
  setTotalInferenceMs,
  setInferenceRuns,
  setAnnotationSeconds,
  setSavedAnnotation,
  resetBox,
  clearOutline,
}: Params) {
  function addTrackedObject() {
    if (trackedObjects.length >= 20) {
      setError("Video tracking supports at most 20 objects.");
      return;
    }
    const object = nextTrackedObject(trackedObjects);
    setTrackedObjects((current) => [...current, object]);
    setActiveTrackedObjectId(object.id);
    setMask(null);
    setError(null);
  }

  function removeTrackedObject(objectId: number) {
    if (trackedObjects.length <= 1) {
      setError("At least one tracked object is required.");
      return;
    }
    const remaining = trackedObjects.filter((object) => object.id !== objectId);
    setTrackedObjects(remaining);
    if (activeTrackedObjectId === objectId) {
      setActiveTrackedObjectId(remaining[0].id);
    }
    setVideoPrompts((current) => {
      const next = { ...current };
      delete next[objectId];
      return next;
    });
    setVideoMasks((current) => {
      const next = { ...current };
      delete next[objectId];
      return next;
    });
    setImagePrompts((current) => {
      const next = { ...current };
      delete next[objectId];
      return next;
    });
    setImageMasks((current) => {
      const next = { ...current };
      delete next[objectId];
      return next;
    });
    if (activeTrackedObjectId === objectId) {
      setMask(imageMasks[remaining[0].id] ?? null);
    }
    setError(null);
  }

  function clearPrompts() {
    resetBox();
    if (mediaMode === "video") {
      setVideoPrompts((current) => {
        const next = { ...current };
        const objectPrompts = { ...next[activeTrackedObjectId] };
        delete objectPrompts[currentVideoFrame];
        next[activeTrackedObjectId] = objectPrompts;
        return next;
      });
      setVideoMasks({});
      setError(null);
      setInferenceMs(null);
      setTotalInferenceMs(0);
      setInferenceRuns(0);
      setAnnotationSeconds(null);
      annotationStart.current = null;
      return;
    }
    setImagePrompts((current) => {
      const next = { ...current };
      delete next[activeTrackedObjectId];
      return next;
    });
    setImageMasks((current) => {
      const next = { ...current };
      delete next[activeTrackedObjectId];
      return next;
    });
    setMask(null);
    setError(null);
    setInferenceMs(null);
    setTotalInferenceMs(0);
    setInferenceRuns(0);
    setAnnotationSeconds(null);
    setSavedAnnotation(null);
    annotationStart.current = null;
    // The row shows the score the cleared mask earned; leaving it there claims a
    // result that no longer exists.
    setTrackedObjects((current) =>
      current.map((object) =>
        object.id === activeTrackedObjectId ? { ...object, samIou: undefined, samDone: false } : object,
      ),
    );
  }

  function clearObjectWork(objectId: number) {
    setImagePrompts((current) => {
      const next = { ...current };
      delete next[objectId];
      return next;
    });
    setImageMasks((current) => {
      const next = { ...current };
      delete next[objectId];
      return next;
    });
    setTrackedObjects((current) =>
      current.map((object) => {
        if (object.id !== objectId) return object;
        // Clear only the active condition's completion marker.
        if (annotationApproach === "outline") {
          return { ...object, outlineIou: undefined, outlineDone: false };
        }
        return { ...object, samIou: undefined, samDone: false };
      }),
    );
    if (objectId !== activeTrackedObjectId) return;
    setMask(null);
    setError(null);
    setInferenceMs(null);
    setTotalInferenceMs(0);
    setInferenceRuns(0);
    setAnnotationSeconds(null);
    setSavedAnnotation(null);
    annotationStart.current = null;
    if (annotationApproach === "outline") clearOutline();
  }

  return { addTrackedObject, removeTrackedObject, clearPrompts, clearObjectWork };
}
