import type { AppPage, HealthResponse } from "../types/annotation";

type Props = {
  activePage: AppPage;
  health: HealthResponse | null;
  healthError: string | null;
  onNavigate: (page: AppPage) => void;
};

export function TopBar({ activePage, health, healthError, onNavigate }: Props) {
  const modelStatus = healthError
    ? "API unavailable"
    : health?.model.ready
      ? "Model ready"
      : health
        ? "Checkpoint needed"
        : "Checking API";

  return (
    <header className="topbar">
      <a className="brand" href="#" aria-label="SAM2 Annotator home">
        <span className="brand-mark">S</span>
        <span>
          SAM2 <strong>Annotator</strong>
        </span>
      </a>
      <nav className="topbar-nav" aria-label="Main navigation">
        {(["annotate", "results", "about"] as const).map((page) => (
          <button
            aria-current={activePage === page ? "page" : undefined}
            className={`nav-button ${activePage === page ? "selected" : ""}`}
            key={page}
            onClick={() => onNavigate(page)}
            type="button"
          >
            {page === "annotate" ? "Annotate" : page === "results" ? "Results" : "About"}
          </button>
        ))}
      </nav>
      <div className={`service-status ${health?.model.ready ? "is-ready" : ""}`}>
        <span className="status-dot" />
        {modelStatus}
      </div>
    </header>
  );
}
