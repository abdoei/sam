import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AnnotateView } from "../src/components/AnnotateView";
import { makeAnnotateActions, makeAnnotateState } from "./helpers/annotateFixtures";

describe("AnnotateView", () => {
  it("renders annotate layout and footer metadata", () => {
    render(
      <AnnotateView
        hidden={false}
        device="mps"
        config="sam2.1_hiera_t"
        state={makeAnnotateState()}
        actions={makeAnnotateActions()}
      />,
    );

    expect(screen.getByLabelText("Image annotation canvas")).toBeInTheDocument();
    expect(screen.getByText(/Backend: mps/)).toBeInTheDocument();
    expect(screen.getByText(/Guide the mask/)).toBeInTheDocument();
  });

  it("can be hidden while kept mounted", () => {
    const { container } = render(
      <AnnotateView
        hidden={true}
        device={undefined}
        config={undefined}
        state={makeAnnotateState()}
        actions={makeAnnotateActions()}
      />,
    );

    const root = container.querySelector(".annotator-view") as HTMLElement;
    expect(root).not.toBeNull();
    expect(root.hidden).toBe(true);
  });
});
