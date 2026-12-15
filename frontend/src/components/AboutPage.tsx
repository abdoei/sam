export function AboutPage() {
  return (
    <section className="about-page">
      <div className="about-heading">
        <p className="eyebrow">ABOUT THIS PROJECT</p>
        <h1>Interactive segmentation, made local.</h1>
        <p className="subtitle">
          A two-person Digital Image Processing project exploring
          prompt-guided object annotation with SAM 2.1.
        </p>
      </div>

      <section className="card about-project">
        <p className="eyebrow">THE PROJECT</p>
        <h2>SAM2 Annotator</h2>
        <p>
          This application lets an annotator add multiple objects to a COCO
          image or video, give each object its own positive or negative
          points and rectangles, and inspect separate color-coded masks.
          Video mode propagates each prompted object through the sampled
          clip. A COCO reference mask stays hidden during prompting and is
          used only to calculate IoU and Dice after image annotation
          acceptance.
        </p>
        <div className="about-facts">
          <span><strong>Model</strong>SAM 2.1 Hiera-Tiny</span>
          <span><strong>Dataset</strong>COCO 2017 val2017 subset</span>
          <span><strong>Stack</strong>FastAPI · React · TypeScript</span>
        </div>
      </section>

      <section className="about-team" aria-labelledby="team-heading">
        <p className="eyebrow">THE TEAM</p>
        <h2 id="team-heading">Project contributors</h2>
        <div className="student-grid">
          <article className="card student-card">
            <span className="student-badge">A</span>
            <p className="eyebrow">STUDENT A · 2301498</p>
            <h3>Abdelhafeez Aref Abdelhafeez Almaz</h3>
            <p>COCO data preparation and manual-baseline work.</p>
          </article>
          <article className="card student-card">
            <span className="student-badge">B</span>
            <p className="eyebrow">STUDENT B · 2501925</p>
            <h3>Abdelrahman Eid Ashour Mohamed</h3>
            <p>SAM 2 integration, annotation tool, and evaluation workflow.</p>
          </article>
        </div>
      </section>
    </section>
  );
}
