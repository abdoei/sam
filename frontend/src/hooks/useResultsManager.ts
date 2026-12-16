import { useCallback, useEffect, useState } from "react";
import type { ResultRow, ResultsResponse } from "../ResultsPage";
import { annotationApi } from "../services/annotationApi";
import { downloadBlob, filenameFromContentDisposition } from "../utils/download";

export function useResultsManager() {
  const [results, setResults] = useState<ResultsResponse | null>(null);
  const [isResultsLoading, setIsResultsLoading] = useState(true);
  const [resultsVersion, setResultsVersion] = useState(0);
  const [isExporting, setIsExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const [previewResult, setPreviewResult] = useState<ResultRow | null>(null);

  const refreshResults = useCallback(() => {
    setResultsVersion((current) => current + 1);
  }, []);

  useEffect(() => {
    let active = true;
    annotationApi
      .getResults()
      .then((body) => {
        if (active) setResults(body);
      })
      .catch(() => {
        if (active) setResults(null);
      })
      .finally(() => {
        if (active) setIsResultsLoading(false);
      });
    return () => {
      active = false;
    };
  }, [resultsVersion]);

  const downloadResults = useCallback(async () => {
    setIsExporting(true);
    setExportError(null);
    try {
      const { blob, response } = await annotationApi.exportResults();
      downloadBlob(
        blob,
        filenameFromContentDisposition(response.headers.get("content-disposition"), "annotations.zip"),
      );
    } catch (reason: unknown) {
      setExportError(reason instanceof Error ? `Export failed: ${reason.message}` : "Export failed.");
      refreshResults();
    } finally {
      setIsExporting(false);
    }
  }, [refreshResults]);

  return {
    results,
    isResultsLoading,
    isExporting,
    exportError,
    previewResult,
    setPreviewResult,
    refreshResults,
    downloadResults,
  };
}
