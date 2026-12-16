import type { ComponentProps } from "react";
import { AnnotateIntro } from "./AnnotateIntro";
import { AnnotationStage } from "./AnnotationStage";
import { CanvasToolbar } from "./CanvasToolbar";
import { PromptSidebar } from "./PromptSidebar";

type Props = {
  hidden?: boolean;
  toolbar: ComponentProps<typeof CanvasToolbar>;
  stage: ComponentProps<typeof AnnotationStage>;
  sidebar: ComponentProps<typeof PromptSidebar>;
  device?: string;
  config?: string;
};

export function AnnotateView({ hidden, toolbar, stage, sidebar, device, config }: Props) {
  return (
    <div className="annotator-view" hidden={hidden}>
      <AnnotateIntro />
      <div className="workspace">
        <section className="canvas-panel" aria-label="Image annotation canvas">
          <CanvasToolbar {...toolbar} />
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
  );
}
