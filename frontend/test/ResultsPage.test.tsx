import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ResultsPage } from "../src/ResultsPage";

const results = {
  image_id: null,
  methods: [
    {
      method: "sam2",
      all_count: 2,
      results: [
        { ann_id: 1, image_id: 10, category_name: "person", iou: 0.9, dice: 0.94, elapsed_seconds: 3 },
        { ann_id: 2, image_id: 20, category_name: "car", iou: 0.5, dice: 0.6, elapsed_seconds: 1 },
      ],
    },
  ],
  totals: {
    scope: { count: 2, mean_iou: 0.7, mean_dice: 0.77, mean_seconds: 2, timed_count: 2 },
    all: { count: 2, mean_iou: 0.7, mean_dice: 0.77, mean_seconds: 2, timed_count: 2 },
  },
  errors: [],
};

describe("ResultsPage", () => {
  it("renders summary and exports", () => {
    const onExport = vi.fn();
    render(
      <ResultsPage
        results={results as never}
        loading={false}
        isExporting={false}
        exportError={null}
        cocoImages={[{ id: 10, annotations: [{ id: 1 }] }, { id: 20, annotations: [{ id: 2 }] }] as never}
        onExport={onExport}
        onPreview={() => {}}
      />,
    );

    expect(screen.getByText("What the annotation run produced")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Export (.zip)" }));
    expect(onExport).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/2 of 2 shown/)).toBeInTheDocument();
  });

  it("filters by image id and previews a row", () => {
    const onPreview = vi.fn();
    render(
      <ResultsPage
        results={results as never}
        loading={false}
        isExporting={false}
        exportError={null}
        cocoImages={[]}
        onExport={() => {}}
        onPreview={onPreview}
      />,
    );

    fireEvent.change(screen.getByLabelText("Image ID"), { target: { value: "20" } });
    expect(screen.queryByText("Image 10")).not.toBeInTheDocument();
    expect(screen.getByText("Image 20")).toBeInTheDocument();

    fireEvent.click(screen.getByText("#2").closest("tr") as Element);
    expect(onPreview).toHaveBeenCalledWith(expect.objectContaining({ ann_id: 2, image_id: 20, method: "sam2" }));
  });

  it("shows empty state when nothing is saved", () => {
    render(
      <ResultsPage
        results={{ image_id: null, methods: [], totals: { scope: { count: 0 }, all: { count: 0 } }, errors: [] } as never}
        loading={false}
        isExporting={false}
        exportError={null}
        cocoImages={[]}
        onExport={() => {}}
        onPreview={() => {}}
      />,
    );

    expect(screen.getByText(/Nothing to export yet/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Export (.zip)" })).toBeDisabled();
  });
});
