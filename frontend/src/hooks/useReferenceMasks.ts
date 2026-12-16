import { useEffect, useMemo, useRef, useState } from "react";
import { REFERENCE_MASK_FLASH_MS } from "../constants/annotation";
import { annotationApi } from "../services/annotationApi";
import type { CocoImage, MediaMode, TrackedObject } from "../types/annotation";

type Params = {
  mediaMode: MediaMode;
  selectedCocoImageId: number | null;
  activeTargetAnnId?: number;
  cocoImages: CocoImage[];
};

export function useReferenceMasks({
  mediaMode,
  selectedCocoImageId,
  activeTargetAnnId,
  cocoImages,
}: Params) {
  const [showReferenceMask, setShowReferenceMask] = useState(false);
  const [referenceMasks, setReferenceMasks] = useState<Record<number, Record<number, string>>>({});
  const referenceFlashTimeout = useRef<number | null>(null);

  function clearReferenceFlash() {
    if (referenceFlashTimeout.current !== null) {
      window.clearTimeout(referenceFlashTimeout.current);
      referenceFlashTimeout.current = null;
    }
  }

  function flashReferenceMask(object: TrackedObject | undefined) {
    clearReferenceFlash();
    if (mediaMode !== "image" || object?.annId === undefined) return;

    setShowReferenceMask(true);
    referenceFlashTimeout.current = window.setTimeout(() => {
      setShowReferenceMask(false);
      referenceFlashTimeout.current = null;
    }, REFERENCE_MASK_FLASH_MS);
  }

  function toggleReferenceMask() {
    clearReferenceFlash();
    setShowReferenceMask((current) => !current);
  }

  useEffect(() => {
    return () => {
      clearReferenceFlash();
    };
  }, []);

  useEffect(() => {
    // Hide stale reference when switching away or to a different image.
    setShowReferenceMask(false);
  }, [selectedCocoImageId, mediaMode]);

  useEffect(() => {
    if (mediaMode !== "image" || selectedCocoImageId === null) return;
    const image = cocoImages.find((item) => item.id === selectedCocoImageId);
    if (!image) return;
    const missing = image.annotations.filter(
      (annotation) => !referenceMasks[selectedCocoImageId]?.[annotation.id],
    );
    if (!missing.length) return;

    let active = true;
    void Promise.all(
      missing.map(async (annotation) => {
        const encoded = await annotationApi
          .getCocoMaskBase64(selectedCocoImageId, annotation.id)
          .catch(() => null);
        return encoded ? ([annotation.id, encoded] as const) : null;
      }),
    ).then((loaded) => {
      if (!active) return;
      const usable = loaded.filter((entry): entry is readonly [number, string] => entry !== null);
      if (!usable.length) return;
      setReferenceMasks((current) => ({
        ...current,
        [selectedCocoImageId]: {
          ...current[selectedCocoImageId],
          ...Object.fromEntries(usable),
        },
      }));
    });
    return () => {
      active = false;
    };
  }, [cocoImages, mediaMode, referenceMasks, selectedCocoImageId]);

  const referenceMaskBase64 = useMemo(() => {
    if (!showReferenceMask || mediaMode !== "image" || selectedCocoImageId === null || activeTargetAnnId === undefined) {
      return null;
    }
    return referenceMasks[selectedCocoImageId]?.[activeTargetAnnId] ?? null;
  }, [activeTargetAnnId, mediaMode, referenceMasks, selectedCocoImageId, showReferenceMask]);

  return {
    showReferenceMask,
    setShowReferenceMask,
    referenceMaskBase64,
    flashReferenceMask,
    toggleReferenceMask,
  };
}
