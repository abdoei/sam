import { useMemo, useRef } from "react";
import { monotonicNow } from "../utils/time";

export type AnnotationTimer = {
  start: () => void;
  reset: () => void;
  elapsedSeconds: () => number | null;
};

export function useAnnotationTimer(): AnnotationTimer {
  const startedAt = useRef<number | null>(null);

  return useMemo(
    () => ({
      start() {
        if (startedAt.current === null) startedAt.current = monotonicNow();
      },
      reset() {
        startedAt.current = null;
      },
      elapsedSeconds() {
        if (startedAt.current === null) return null;
        return (monotonicNow() - startedAt.current) / 1000;
      },
    }),
    [],
  );
}
