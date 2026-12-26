import { readCatalogue, readExample } from "./cases";

export function initHeartFeature() {
  const figure = document.querySelector<HTMLElement>("[data-heart-feature]");
  if (!figure) return;
  const viewport = figure.querySelector<HTMLElement>("[data-heart-stage]")!;
  const button = figure.querySelector<HTMLButtonElement>("[data-heart-motion]")!;
  const caption = figure.querySelector<HTMLElement>("[data-heart-caption]")!;
  const preference = matchMedia("(prefers-reduced-motion: reduce)");
  const lifetime = new AbortController();
  const { signal } = lifetime;
  let visible = false;
  let started = false;
  let rotate = !preference.matches;
  let setRotation: ((active: boolean) => void) | undefined;

  function syncRotation() {
    setRotation?.(rotate && visible && !document.hidden);
    button.textContent = rotate ? "Pause rotation" : "Play rotation";
  }

  function showFallback() {
    lifetime.abort();
    figure!.removeAttribute("data-heart-ready");
    caption.hidden = true;
    button.hidden = true;
  }

  async function openHeart() {
    started = true;
    try {
      const caseEntry = (await readCatalogue()).find(example => example.id === figure!.dataset.heartFeature);
      if (!caseEntry) throw new Error("Featured example unavailable");
      const manifest = await readExample(caseEntry, signal);
      const prediction = manifest.surfaces?.cps;
      if (!prediction || !("url" in prediction)) throw new Error("Featured prediction unavailable");
      const { mountFeatureHeart } = await import("./live-3d");
      setRotation = await mountFeatureHeart(figure!, prediction.url, signal, showFallback);
      if (signal.aborted) return;
      figure!.setAttribute("data-heart-ready", "");
      caption.hidden = true;
      button.hidden = false;
      syncRotation();
    } catch {
      if (!signal.aborted) showFallback();
    }
  }

  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting && entry.intersectionRatio >= .15;
    if (visible && !started) void openHeart();
    syncRotation();
  }, { threshold: .15 });
  observer.observe(viewport);
  signal.addEventListener("abort", () => observer.disconnect(), { once: true });
  preference.addEventListener("change", () => {
    rotate = !preference.matches;
    syncRotation();
  }, { signal });
  document.addEventListener("visibilitychange", syncRotation, { signal });
  button.addEventListener("click", () => {
    rotate = !rotate;
    syncRotation();
  }, { signal });
  window.addEventListener("pagehide", event => {
    if (!event.persisted) lifetime.abort();
  }, { signal });
}
