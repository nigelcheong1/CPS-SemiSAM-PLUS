import { mountSliceComparison } from "./slice-comparison";

export type Task = "brain" | "atrium";
type PanelKind = "input" | "baseline" | "cps" | "reference";
export type SurfaceKind = Exclude<PanelKind, "input"> | "brain";
export type Surface = { url: string; simplified: boolean } | { empty: true };

export interface Checkpoint {
  model: string;
  family: "baseline" | "cps";
  labelled: number;
  dice: number;
  url: string;
  surface: Surface;
}

interface Panel {
  kind: PanelKind;
  url: string;
  dice?: number;
  model?: string;
  label?: string;
}

export interface Manifest {
  key: Task;
  title: string;
  dataset: string;
  modality: string;
  shape: [number, number, number];
  axis: number;
  count: number;
  width: number;
  height: number;
  columns: number;
  focus: number;
  panels: Panel[];
  seconds?: number;
  inferenceSeconds?: number;
  inputFormat?: "h5" | "nifti" | "nrrd";
  caseId?: string;
  cohort?: { cases: number; baseline: number; cps: number; budget: string };
  surfaces?: Partial<Record<SurfaceKind, Surface>> | null;
  predictions?: Checkpoint[];
}

const panelNames: Record<PanelKind, string> = {
  input: "Input MRI",
  baseline: "SemiSAM+ baseline",
  cps: "CPS-SemiSAM+",
  reference: "Dataset reference",
};
const atlasOrder: PanelKind[] = ["input", "reference", "baseline", "cps"];
const percentage = new Intl.NumberFormat("en", {
  style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 2,
});
const live3DControllers = new WeakMap<HTMLElement, AbortController>();

export function closeLive3D(target: HTMLElement): void {
  live3DControllers.get(target)?.abort();
  live3DControllers.delete(target);
}

function bindLive3D(
  target: HTMLElement, section: HTMLElement, manifest: Manifest, slice: HTMLInputElement, scan: HTMLImageElement,
): void {
  if (manifest.surfaces === undefined) {
    section.remove();
    return;
  }
  const button = section.querySelector<HTMLButtonElement>("[data-open-3d]")!;
  const content = section.querySelector<HTMLElement>("[data-3d-content]")!;
  const workspace = section.querySelector<HTMLElement>("[data-3d-workspace]")!;
  const status = section.querySelector<HTMLElement>("[data-3d-status]")!;
  section.hidden = false;
  if (!manifest.surfaces) {
    button.hidden = true;
    content.hidden = false;
    status.textContent = "3D surfaces are unavailable for this case. See the linked slices below.";
    return;
  }
  button.addEventListener("click", async () => {
    if (live3DControllers.has(target)) {
      closeLive3D(target);
      return;
    }
    const controller = new AbortController();
    const { signal } = controller;
    live3DControllers.set(target, controller);
    content.hidden = false;
    button.textContent = "Close 3D view";
    button.setAttribute("aria-expanded", "true");
    status.classList.remove("visually-hidden");
    status.textContent = "Opening 3D view…";
    signal.addEventListener("abort", () => {
      content.hidden = workspace.hidden = true;
      button.textContent = "Open 3D view";
      button.setAttribute("aria-expanded", "false");
    }, { once: true });
    try {
      const { mountLive3D } = await import("./live-3d");
      if (!signal.aborted) await mountLive3D(workspace, status, manifest, slice, scan, signal);
    } catch {
      if (signal.aborted) return;
      closeLive3D(target);
      content.hidden = false;
      status.classList.remove("visually-hidden");
      status.textContent = "This browser could not open the 3D view. The linked 2D slices are available below.";
    }
  });
}

function readImage(url: string): Promise<HTMLImageElement> {
  const image = new Image();
  image.src = url;
  return image.decode().then(() => image);
}

export async function renderViewer(
  target: HTMLElement,
  manifest: Manifest,
  source: string,
  isCurrent = () => true,
  position?: { slice?: number; opacity?: number; differences?: boolean; divider?: number; dividerOpen?: boolean },
): Promise<void> {
  const images = await Promise.all(manifest.panels.map(panel => readImage(panel.url)));
  if (!isCurrent()) return;
  const sourceIndex = manifest.panels.findIndex(panel => panel.kind === "input");
  if (sourceIndex < 0) throw new Error("The linked viewer could not find the input MRI.");
  const scan = images[sourceIndex];
  const template = document.querySelector<HTMLTemplateElement>("#viewer-template")!;
  const root = template.content.cloneNode(true) as DocumentFragment;
  const get = <T extends HTMLElement = HTMLElement>(selector: string) => root.querySelector<T>(selector)!;
  const grid = get("[data-panel-grid]");
  const slice = get<HTMLInputElement>("[data-slice]");
  const opacity = get<HTMLInputElement>("[data-opacity]");
  const readout = get("[data-slice-readout]");
  const opacityReadout = get("[data-opacity-readout]");
  const { width, height, columns, count } = manifest;
  bindLive3D(target, get("[data-result-3d]"), manifest, slice, scan);

  get("[data-view-title]").textContent = manifest.title;
  get("[data-view-meta]").textContent = [manifest.dataset, manifest.modality, source].filter(Boolean).join(" · ");
  get("[data-view-geometry]").textContent = manifest.shape.join(" × ") + " voxels";
  slice.max = String(count - 1);
  slice.value = String(Math.min(count - 1, Math.max(0, position?.slice ?? manifest.focus)));
  if (position?.opacity !== undefined) opacity.valueAsNumber = position.opacity;

  const hasReference = manifest.panels.some(panel => panel.kind === "reference");
  const volumeFormat = { nifti: "NIfTI", nrrd: "NRRD", h5: undefined }[manifest.inputFormat ?? "h5"];
  const uploadedReference = hasReference && Boolean(volumeFormat);
  const archived = !!manifest.cohort;
  const selectable = manifest.panels.some(panel => panel.label);
  const panelName = (panel: Panel) => panel.label ?? (
    panel.kind === "reference" && (selectable || archived || uploadedReference)
      ? "Expert label" : panelNames[panel.kind]
  );
  const notes = hasReference
    ? "Case Dice is computed across the full volume. All panels use the same prepared voxel grid."
    : volumeFormat
      ? `The ${volumeFormat} was preprocessed onto the model grid. Add the matching expert label to see the reference and Dice.`
      : "This case has no expert reference. Predictions are displayed on the prepared MRI grid.";
  const elapsed = manifest.inferenceSeconds === undefined ? "" : " GPU inference took " + manifest.inferenceSeconds.toFixed(1) + " s.";
  get("[data-view-note]").textContent = notes + elapsed;
  if (manifest.cohort) {
    const { cases, baseline, cps, budget } = manifest.cohort;
    const [labelled, unlabelled] = budget.split("/");
    get("[data-cohort]").hidden = false;
    get("[data-cohort-context]").textContent =
      manifest.dataset + " · " + cases + " cases · " + labelled + " labelled / " + unlabelled + " unlabelled";
    get("[data-cohort-baseline]").textContent = percentage.format(baseline);
    get("[data-cohort-cps]").textContent = percentage.format(cps);
  }

  const ordered = manifest.panels.map((panel, index) => ({ panel, overlay: images[index] }));
  if (archived) ordered.sort((a, b) => atlasOrder.indexOf(a.panel.kind) - atlasOrder.indexOf(b.panel.kind));
  const canvases = ordered.map(({ panel, overlay }) => {
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    const title = document.createElement("span");
    title.textContent = panelName(panel);
    if (panel.kind !== "input") {
      const dot = document.createElement("i");
      dot.setAttribute("aria-hidden", "true");
      title.prepend(dot);
      title.classList.add("legend", panel.kind);
    }
    const detail = document.createElement("span");
    const score = panel.dice === undefined ? "" : percentage.format(panel.dice) + " Dice";
    detail.textContent = [panel.model, score].filter(Boolean).join(" · ");
    if (panel.kind === "input") detail.textContent = manifest.modality;
    if (panel.kind === "reference") detail.textContent = uploadedReference ? "Uploaded mask" : "Dataset label";
    caption.append(title, detail);

    const frame = document.createElement("div");
    frame.className = "scan-view";
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.dataset.panel = panel.kind;
    canvas.setAttribute("role", "img");
    frame.append(canvas);
    figure.append(caption, frame);
    grid.append(figure);
    return { canvas, context: canvas.getContext("2d"), panel, overlay };
  });

  const frames = new Map(canvases.map(frame => [frame.panel.kind, frame]));
  const baseline = frames.get("baseline");
  const cps = frames.get("cps");
  const labels = baseline?.panel.label && cps?.panel.label
    ? [baseline.panel.label, cps.panel.label] as const
    : undefined;
  const drawComparison = baseline && cps
    ? mountSliceComparison(root, grid, target.id, {
        input: frames.get("input")!, reference: frames.get("reference"), baseline, cps,
      }, count, labels, position)
    : undefined;

  const tintCanvas = document.createElement("canvas");
  tintCanvas.width = width;
  tintCanvas.height = height;
  const tint = selectable ? tintCanvas.getContext("2d") : null;

  function draw() {
    const index = Number(slice.value);
    const alpha = Number(opacity.value) / 100;
    const x = (index % columns) * width;
    const y = Math.floor(index / columns) * height;
    readout.textContent = (index + 1) + " / " + count;
    opacityReadout.textContent = opacity.value + "%";
    slice.setAttribute("aria-valuetext", "Slice " + (index + 1) + " of " + count);
    opacity.setAttribute("aria-valuetext", opacity.value + " percent");
    for (const { canvas, context, panel, overlay } of canvases) {
      if (!context) continue;
      context.globalAlpha = 1;
      context.drawImage(scan, x, y, width, height, 0, 0, width, height);
      if (panel.kind !== "input") {
        context.globalAlpha = alpha;
        if (tint && panel.label) {
          tint.globalCompositeOperation = "source-over";
          tint.clearRect(0, 0, width, height);
          tint.drawImage(overlay, x, y, width, height, 0, 0, width, height);
          tint.globalCompositeOperation = "source-in";
          tint.fillStyle = panel.kind === "baseline" ? "#70b7f7" : "#73eac1";
          tint.fillRect(0, 0, width, height);
          context.drawImage(tintCanvas, 0, 0);
        } else {
          context.drawImage(overlay, x, y, width, height, 0, 0, width, height);
        }
      }
      canvas.setAttribute("aria-label", panelName(panel) + ", slice " + (index + 1) + " of " + count);
    }
    drawComparison?.(index, x, y);
  }
  slice.addEventListener("input", draw);
  opacity.addEventListener("input", draw);
  draw();
  closeLive3D(target);
  target.replaceChildren(root);
}

