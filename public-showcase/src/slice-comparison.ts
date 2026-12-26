interface PanelFrame {
  canvas: HTMLCanvasElement;
  overlay: HTMLImageElement;
}

export function mountSliceComparison(
  root: DocumentFragment, grid: HTMLElement, viewerId: string,
  { input, reference, baseline, cps }: {
    input: PanelFrame; reference?: PanelFrame; baseline: PanelFrame; cps: PanelFrame;
  },
  count: number,
  labels?: readonly [string, string],
  position?: { differences?: boolean; divider?: number; dividerOpen?: boolean },
): (index: number, x: number, y: number) => void {
  const template = document.querySelector<HTMLTemplateElement>("#comparison-template")!;
  const content = template.content.cloneNode(true) as DocumentFragment;
  const get = <T extends HTMLElement>(selector: string) => content.querySelector<T>(selector)!;
  const figure = get<HTMLElement>("[data-difference-panel]");
  const toggle = get<HTMLInputElement>("[data-show-differences]");
  const legend = get<HTMLElement>("[data-difference-legend]");
  const cpsOnly = get<HTMLElement>("[data-cps-only]");
  const baselineOnly = get<HTMLElement>("[data-baseline-only]");
  const details = get<HTMLDetailsElement>("details");
  const split = get<HTMLElement>("[data-split-view]");
  const divider = get<HTMLInputElement>("[data-comparison-divider]");
  const dividerLabel = get<HTMLLabelElement>("[data-comparison-label]");
  figure.id = viewerId + "-differences";
  toggle.setAttribute("aria-controls", figure.id);
  divider.id = viewerId + "-comparison-divider";
  dividerLabel.htmlFor = divider.id;

  const [firstLabel, secondLabel] = labels ?? ["SemiSAM+ baseline", "CPS-SemiSAM+"];
  const baselineColor = reference && !labels ? [247, 158, 171, 255] : [130, 191, 255, 255];
  const cpsDescription = reference ? "voxels correct only in CPS" : "voxels segmented only by CPS-SemiSAM+";
  const baselineDescription = reference
    ? "voxels correct only in baseline" : "voxels segmented only by SemiSAM+ baseline";
  if (labels) {
    get("[data-divider-baseline]").textContent = firstLabel;
    get("[data-divider-cps]").textContent = secondLabel;
    figure.querySelector("figcaption span")!.textContent = "Where the models differ";
  }
  get("[data-baseline-legend]").classList.add(reference && !labels ? "difference-regressed" : "baseline");
  get("[data-reference-legend]").hidden = !reference;
  if (!reference) {
    const [title, detail] = figure.querySelectorAll("figcaption span");
    title.textContent = "Model disagreement";
    detail.textContent = "Between predictions";
  }
  const difference = figure.querySelector("canvas")!;
  const comparison = split.querySelector("canvas")!;
  const { width, height } = input.canvas;
  const scratch = document.createElement("canvas");
  for (const canvas of [difference, comparison, scratch]) {
    canvas.width = width;
    canvas.height = height;
  }
  const mask = scratch.getContext("2d", { willReadFrequently: true });
  const diff = difference.getContext("2d");
  const wipe = comparison.getContext("2d");
  if (!mask || !diff || !wipe) return () => {};
  const changes = new ImageData(width, height);
  split.style.aspectRatio = width + " / " + height;
  split.parentElement!.style.setProperty("--slice-ratio", String(width / height));
  const controls = root.querySelector<HTMLElement>(".viewer-controls")!;
  controls.classList.add("viewer-controls-compare");
  controls.append(toggle.parentElement!);
  grid.classList.add("comparison-panel-grid");
  grid.append(figure);
  const columnsWithDifferences = grid.childElementCount;
  grid.after(legend, details);
  let currentSlice = 0;
  let sliceX = 0;
  let sliceY = 0;
  let cachedSlice = -1;
  let positioned = position?.divider !== undefined;
  if (position?.divider !== undefined) divider.valueAsNumber = position.divider;
  details.open = position?.dividerOpen ?? false;
  toggle.checked = position?.differences ?? true;
  updateDifferenceVisibility();

  function drawDifference() {
    if (!toggle.checked || cachedSlice === currentSlice) return;
    function maskPixels(atlas: HTMLImageElement) {
      mask!.clearRect(0, 0, width, height);
      mask!.drawImage(atlas, sliceX, sliceY, width, height, 0, 0, width, height);
      return mask!.getImageData(0, 0, width, height).data;
    }
    // Both atlas exporters encode background as zero alpha and contours as 255.
    const ref = reference ? maskPixels(reference.overlay) : undefined;
    const base = maskPixels(baseline.overlay);
    const proposed = maskPixels(cps.overlay);
    let cpsCount = 0;
    let baselineCount = 0;
    let foregroundCount = 0;
    let foregroundX = 0;
    changes.data.fill(0);
    for (let i = 0; i < changes.data.length; i += 4) {
      const baselineIncludes = base[i + 3] > 0;
      const cpsIncludes = proposed[i + 3] > 0;
      const referenceIncludes = ref ? ref[i + 3] > 0 : undefined;
      if (!positioned && (referenceIncludes ?? (baselineIncludes || cpsIncludes))) {
        foregroundCount++;
        foregroundX += (i / 4) % width;
      }
      if (baselineIncludes !== cpsIncludes) {
        // With a reference, credit the matching model. Otherwise show exclusive foreground.
        if (cpsIncludes === (referenceIncludes ?? true)) {
          cpsCount++;
          changes.data.set([115, 234, 193, 255], i);
        } else {
          baselineCount++;
          changes.data.set(baselineColor, i);
        }
      } else if (ref?.[i + 3] === 255) {
        changes.data.set([255, 202, 103, 180], i);
      }
    }
    mask!.putImageData(changes, 0, 0);
    diff!.drawImage(input.canvas, 0, 0);
    diff!.drawImage(scratch, 0, 0);
    const description = reference ? "voxels correct only in " : "voxels segmented only by ";
    cpsOnly.textContent = cpsCount + " " + (labels ? description + secondLabel : cpsDescription);
    baselineOnly.textContent = baselineCount + " " + (labels ? description + firstLabel : baselineDescription);
    difference.setAttribute("aria-label", `Slice ${currentSlice + 1} of ${count}, ${cpsOnly.textContent}, ${baselineOnly.textContent}`);
    if (!positioned && foregroundCount) {
      divider.value = String(Math.round(100 * (foregroundX / foregroundCount + .5) / width));
    }
    positioned = true;
    cachedSlice = currentSlice;
  }

  function drawDivider() {
    if (!details.open) return;
    const value = divider.valueAsNumber;
    split.style.setProperty("--split", value + "%");
    divider.setAttribute("aria-valuetext", `${value}% ${firstLabel}, ${100 - value}% ${secondLabel}`);
    const boundary = width * value / 100;
    wipe!.drawImage(cps.canvas, 0, 0);
    if (boundary) wipe!.drawImage(baseline.canvas, 0, 0, boundary, height, 0, 0, boundary, height);
    comparison.setAttribute("aria-label", firstLabel + " and " + secondLabel + " comparison, slice " + (currentSlice + 1) + " of " + count);
  }

  function updateDifferenceVisibility() {
    figure.hidden = legend.hidden = !toggle.checked;
    grid.style.setProperty("--comparison-columns", String(columnsWithDifferences - Number(!toggle.checked)));
  }
  toggle.addEventListener("change", () => {
    updateDifferenceVisibility();
    drawDifference();
    drawDivider();
  });
  divider.addEventListener("input", drawDivider);
  details.addEventListener("toggle", drawDivider);
  return (index, x, y) => {
    currentSlice = index;
    sliceX = x;
    sliceY = y;
    drawDifference();
    drawDivider();
  };
}
