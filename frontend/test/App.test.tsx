import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../src/App";
import type { AppPage } from "../src/types/annotation";
import { useAnnotateWorkspace } from "../src/hooks/useAnnotateWorkspace";
import { makeAnnotateActions, makeAnnotateState } from "./helpers/annotateFixtures";

vi.mock("../src/hooks/useAnnotateWorkspace", () => ({
  useAnnotateWorkspace: vi.fn(),
}));

const mockWorkspace = vi.mocked(useAnnotateWorkspace);

function workspaceWith(activePage: AppPage) {
  return {
    activePage,
    onNavigate: vi.fn(),
    health: null,
    healthError: null,
    results: {
      results: null,
      isResultsLoading: false,
      isExporting: false,
      exportError: null,
      previewResult: null,
      setPreviewResult: vi.fn(),
      refreshResults: vi.fn(),
      downloadResults: vi.fn(),
    },
    view: {
      hidden: activePage !== "annotate",
      device: undefined,
      config: undefined,
      state: makeAnnotateState(),
      actions: makeAnnotateActions(),
    },
  } as ReturnType<typeof useAnnotateWorkspace>;
}

describe("App shell", () => {
  beforeEach(() => {
    mockWorkspace.mockReset();
  });

  it("shows the annotate view by default without other pages", () => {
    const workspace = workspaceWith("annotate");
    mockWorkspace.mockReturnValue(workspace);
    const { container } = render(<App />);

    expect((container.querySelector(".annotator-view") as HTMLElement).hidden).toBe(false);
    expect(screen.queryByText("Interactive segmentation, made local.")).toBeNull();
    expect(screen.queryByText("What the annotation run produced")).toBeNull();
  });

  it("delegates navigation to the workspace controller", () => {
    const workspace = workspaceWith("annotate");
    mockWorkspace.mockReturnValue(workspace);
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: "Results" }));
    expect(workspace.onNavigate).toHaveBeenCalledWith("results");
  });

  it("swaps the visible page while keeping the annotate view mounted", () => {
    mockWorkspace.mockReturnValue(workspaceWith("results"));
    const { container, rerender } = render(<App />);

    expect(screen.getByText("What the annotation run produced")).toBeInTheDocument();
    expect((container.querySelector(".annotator-view") as HTMLElement).hidden).toBe(true);

    mockWorkspace.mockReturnValue(workspaceWith("about"));
    rerender(<App />);

    expect(screen.getByText("Interactive segmentation, made local.")).toBeInTheDocument();
    expect(screen.queryByText("What the annotation run produced")).toBeNull();
    expect((container.querySelector(".annotator-view") as HTMLElement).hidden).toBe(true);
  });
});
