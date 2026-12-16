import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { TopBar } from "../src/components/TopBar";

describe("TopBar", () => {
  it("shows model status and navigates between pages", () => {
    const onNavigate = vi.fn();
    render(
      <TopBar
        activePage="annotate"
        health={{ model: { ready: true, config: "hiera", device: "cpu", weights: "w.pt" } } as never}
        healthError={null}
        onNavigate={onNavigate}
      />,
    );

    expect(screen.getByText("Model ready")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Results" }));
    fireEvent.click(screen.getByRole("button", { name: "About" }));

    expect(onNavigate).toHaveBeenNthCalledWith(1, "results");
    expect(onNavigate).toHaveBeenNthCalledWith(2, "about");
    expect(screen.getByRole("button", { name: "Annotate" })).toHaveAttribute("aria-current", "page");
  });

  it("shows unavailable status on error", () => {
    render(<TopBar activePage="about" health={null} healthError="boom" onNavigate={() => {}} />);
    expect(screen.getByText("API unavailable")).toBeInTheDocument();
  });
});
