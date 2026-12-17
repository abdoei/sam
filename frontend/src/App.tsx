import "./App.css";
import { AboutPage } from "./components/AboutPage";
import { AnnotateView } from "./components/AnnotateView";
import { TopBar } from "./components/TopBar";
import { useAnnotateWorkspace } from "./hooks/useAnnotateWorkspace";
import { ResultsPage } from "./ResultsPage";
import { SavedMaskPreview } from "./SavedMaskPreview";

function App() {
  const { activePage, onNavigate, health, healthError, results, view } =
    useAnnotateWorkspace();
  const {
    results: resultRows,
    isResultsLoading,
    isExporting,
    exportError,
    previewResult,
    setPreviewResult,
    downloadResults,
  } = results;

  return (
    <main className="app-shell">
      <TopBar
        activePage={activePage}
        health={health}
        healthError={healthError}
        onNavigate={onNavigate}
      />

      {activePage === "about" && <AboutPage />}

      {activePage === "results" && (
        <>
          <ResultsPage
            cocoImages={view.state.cocoImages}
            exportError={exportError}
            isExporting={isExporting}
            loading={isResultsLoading}
            onExport={() => void downloadResults()}
            onPreview={setPreviewResult}
            results={resultRows}
          />
          {previewResult && (
            <SavedMaskPreview
              onClose={() => setPreviewResult(null)}
              row={previewResult}
            />
          )}
        </>
      )}

      <AnnotateView
        hidden={view.hidden}
        device={view.device}
        config={view.config}
        state={view.state}
        actions={view.actions}
      />
    </main>
  );
}

export default App;
