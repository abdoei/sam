import { useEffect, useState } from "react";
import { annotationApi } from "../services/annotationApi";
import type { CocoImage } from "../types/annotation";

export function useCocoDataset() {
  const [cocoImages, setCocoImages] = useState<CocoImage[]>([]);
  const [datasetError, setDatasetError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    annotationApi
      .getCocoImages()
      .then((result) => {
        if (!active) return;
        setCocoImages(result.images);
        setDatasetError(null);
      })
      .catch((reason: unknown) => {
        if (!active) return;
        setCocoImages([]);
        setDatasetError(reason instanceof Error ? reason.message : String(reason));
      });
    return () => {
      active = false;
    };
  }, []);

  return { cocoImages, datasetError, setDatasetError };
}
