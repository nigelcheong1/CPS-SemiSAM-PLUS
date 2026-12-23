export function initAnatomy(): void {
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  for (const figure of document.querySelectorAll<HTMLElement>("[data-anatomy]")) {
    const video = figure.querySelector<HTMLVideoElement>("[data-rotation-src]")!;
    const button = figure.querySelector<HTMLButtonElement>("[data-rotation-button]")!;
    const viewport = figure.querySelector<HTMLElement>(".anatomy-viewport")!;
    const name = figure.dataset.anatomy === "brain" ? "brain" : "cardiac";
    let visible = false;
    let intent: "auto" | "play" | "pause" = "auto";

    function describePlayback() {
      const action = video.paused ? "Play" : "Pause";
      button.textContent = action + " rotation";
      button.setAttribute("aria-label", action + " " + name + " rotation");
    }

    function syncPlayback() {
      if (video.error) return;
      const wantsRotation = intent === "play" || (intent === "auto" && !motion.matches);
      if (!visible || document.hidden || !wantsRotation) {
        video.pause();
      } else {
        if (!video.hasAttribute("src")) video.src = video.dataset.rotationSrc!;
        void video.play().catch(describePlayback);
      }
      describePlayback();
    }

    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting && entry.intersectionRatio >= .15;
      syncPlayback();
    }, { threshold: .15 }).observe(viewport);
    motion.addEventListener("change", () => {
      if (motion.matches && intent === "play") intent = "auto";
      syncPlayback();
    });
    document.addEventListener("visibilitychange", syncPlayback);
    video.addEventListener("playing", () => {
      viewport.setAttribute("data-rotating", "");
      describePlayback();
    });
    video.addEventListener("pause", describePlayback);
    video.addEventListener("error", () => {
      viewport.removeAttribute("data-rotating");
      button.hidden = true;
    });
    button.addEventListener("click", () => {
      intent = video.paused ? "play" : "pause";
      syncPlayback();
    });
    describePlayback();
    button.hidden = false;
  }
}
