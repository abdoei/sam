import type { ChangeEvent, FormEvent } from "react";
import { INITIAL_TRACKED_OBJECT } from "../constants/annotation";
import { annotationApi } from "../services/annotationApi";
import type {
  CocoImage,
  ImageSize,
  SavedAnnotation,
  SegmentResponse,
  TrackedObject,
  VideoFramePrompts,
  Viewport,
} from "../types/annotation";
import { objectsFromAnnotations } from "../utils/objects";
import type { AnnotationTimer } from "./useAnnotationTimer";

type Params = {
  cocoImages: CocoImage[];
  isLoadingCocoImage: boolean;
  jumpImageId: string;
  selectedCocoImageIndex: number;
  timer: AnnotationTimer;
  resetBox: () => void;
  setActiveTrackedObjectId: (id: number) => void;
  setAnnotationId: (value: string) => void;
  setAnnotationSeconds: (seconds: number | null) => void;
  setDatasetError: (message: string | null) => void;
  setError: (message: string | null) => void;
  setFile: (file: File | null) => void;
  setImageMasks: (masks: Record<number, SegmentResponse>) => void;
  setImagePrompts: (prompts: Record<number, VideoFramePrompts>) => void;
  setImageSize: (size: ImageSize | null) => void;
  setImageUrl: (url: string | null) => void;
  setInferenceMs: (ms: number | null) => void;
  setInferenceRuns: (runs: number) => void;
  setIsLoadingCocoImage: (loading: boolean) => void;
  setJumpImageId: (value: string) => void;
  setMask: (mask: SegmentResponse | null) => void;
  setSavedAnnotation: (annotation: SavedAnnotation | null) => void;
  setSelectedCocoImageId: (id: number | null) => void;
  setTotalInferenceMs: (ms: number) => void;
  setTrackedObjects: (objects: TrackedObject[]) => void;
  setVideoMasks: (masks: Record<string, Array<string | null>>) => void;
  setVideoPrompts: (prompts: Record<number, Record<number, VideoFramePrompts>>) => void;
  setViewport: (viewport: Viewport | null) => void;
};

/**
 * Owns switching the active image, whether from a local file, a COCO record,
 * or one of the jump/navigate controls. All of those paths reset the same
 * per-image annotation state, so they live together.
 */
export function useMediaSelection({
  cocoImages,
  isLoadingCocoImage,
  jumpImageId,
  selectedCocoImageIndex,
  timer,
  resetBox,
  setActiveTrackedObjectId,
  setAnnotationId,
  setAnnotationSeconds,
  setDatasetError,
  setError,
  setFile,
  setImageMasks,
  setImagePrompts,
  setImageSize,
  setImageUrl,
  setInferenceMs,
  setInferenceRuns,
  setIsLoadingCocoImage,
  setJumpImageId,
  setMask,
  setSavedAnnotation,
  setSelectedCocoImageId,
  setTotalInferenceMs,
  setTrackedObjects,
  setVideoMasks,
  setVideoPrompts,
  setViewport,
}: Params) {
  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const nextFile = event.currentTarget.files?.[0] ?? null;
    setFile(nextFile);
    setSelectedCocoImageId(null);
    setAnnotationId("");
    setViewport(null);
    setImageUrl(nextFile ? URL.createObjectURL(nextFile) : null);
    setImageSize(null);
    setMask(null);
    setImagePrompts({});
    setImageMasks({});
    setVideoPrompts({});
    setVideoMasks({});
    setTrackedObjects([INITIAL_TRACKED_OBJECT]);
    setActiveTrackedObjectId(INITIAL_TRACKED_OBJECT.id);
    resetBox();
    setError(null);
    setInferenceMs(null);
    setTotalInferenceMs(0);
    setInferenceRuns(0);
    setAnnotationSeconds(null);
    setSavedAnnotation(null);
    timer.reset();
  }

  async function loadCocoImage(imageId: number) {
    const record = cocoImages.find((image) => image.id === imageId);
    if (!record) return;
    setIsLoadingCocoImage(true);
    setDatasetError(null);
    setViewport(null);
    try {
      const nextFile = await annotationApi.getCocoImageFile(imageId, record.file_name);
      setFile(nextFile);
      setSelectedCocoImageId(imageId);
      const seededObjects = objectsFromAnnotations(record.annotations);
      setTrackedObjects(
        seededObjects.length ? seededObjects : [INITIAL_TRACKED_OBJECT],
      );
      setActiveTrackedObjectId(seededObjects[0]?.id ?? INITIAL_TRACKED_OBJECT.id);
      setAnnotationId(record.annotations[0]?.id.toString() ?? "");
      setImageUrl(URL.createObjectURL(nextFile));
      setImageSize(null);
      setImagePrompts({});
      setImageMasks({});
      setVideoPrompts({});
      setVideoMasks({});
      resetBox();
      setMask(null);
      setError(null);
      setInferenceMs(null);
      setTotalInferenceMs(0);
      setInferenceRuns(0);
      setAnnotationSeconds(null);
      setSavedAnnotation(null);
      timer.reset();
    } catch (reason: unknown) {
      setDatasetError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setIsLoadingCocoImage(false);
    }
  }

  function navigateCocoSample(offset: -1 | 1) {
    if (isLoadingCocoImage) return;
    const image = cocoImages[selectedCocoImageIndex + offset];
    if (image) void loadCocoImage(image.id);
  }

  function jumpToImageId(event: FormEvent) {
    event.preventDefault();
    const typed = jumpImageId.trim();
    if (!typed) return;
    const imageId = Number(typed);
    if (!Number.isInteger(imageId) || imageId <= 0) {
      setError(`“${typed}” is not an image id. Enter a number, for example 33114.`);
      return;
    }
    if (!cocoImages.some((image) => image.id === imageId)) {
      setError(`Image ${imageId} is not in the COCO subset.`);
      return;
    }
    setJumpImageId("");
    void loadCocoImage(imageId);
  }

  return { handleFileChange, loadCocoImage, navigateCocoSample, jumpToImageId };
}
