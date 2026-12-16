import { useEffect, useState } from "react";
import { annotationApi } from "../services/annotationApi";
import type { HealthResponse } from "../types/annotation";

export function useHealthStatus() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    annotationApi
      .getHealth()
      .then((result) => {
        if (!active) return;
        setHealth(result);
        setHealthError(null);
      })
      .catch((reason: unknown) => {
        if (!active) return;
        setHealth(null);
        setHealthError(reason instanceof Error ? reason.message : String(reason));
      });
    return () => {
      active = false;
    };
  }, []);

  return { health, healthError };
}
