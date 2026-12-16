import type { ComponentProps } from "react";
import type { AnnotateActions, AnnotateState } from "../context/AnnotateContext";
import { AnnotateProvider } from "../context/AnnotateContext";
import { AnnotateIntro } from "./AnnotateIntro";
import { AnnotationStage } from "./AnnotationStage";
import { CanvasToolbar } from "./CanvasToolbar";
import { PromptSidebar } from "./PromptSidebar";

type Props = {
  hidden?: boolean;
  device?: string;
  config?: string;
  state: AnnotateState;
  actions: AnnotateActions;
  stage: ComponentProps<typeof AnnotationStage>;
  sidebar: ComponentProps<typeof PromptSidebar>;
};

export function AnnotateView({
  hidden,
  device,
  config,
  state,
  actions,
  stage,
  sidebar,
}: Props) {
  return (
    <AnnotateProvider value={{ state, actions }}>
      <div className="annotator-view" hidden={hidden}>
        <AnnotateIntro />
        <div className="workspace">
          <section className="canvas-panel" aria-label="Image annotation canvas">
            <CanvasToolbar />
            <AnnotationStage {...stage} />
          </section>
          <PromptSidebar {...sidebar} />
        </div>
        <footer className="page-footer">
          <span>Local inference · Images are processed on this machine</span>
          <span>
            Backend: {device ?? "—"} · {config ?? "SAM2.1 Hiera-T"}
          </span>
        </footer>
      </div>
    </AnnotateProvider>
  );
}
