import { compareModels, modelOptions, readCatalogue, readExample, type Example } from "./cases";
import { closeLive3D, renderViewer } from "./viewer";

export async function initExplore() {
  const get = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
  const form = get<HTMLFormElement>("example-form");
  const dataset = get<HTMLSelectElement>("example-dataset");
  const caseSelect = get<HTMLSelectElement>("example-case");
  const modelA = get<HTMLSelectElement>("example-model-a");
  const modelB = get<HTMLSelectElement>("example-model-b");
  const submit = get<HTMLButtonElement>("open-example");
  const progress = get("example-progress");
  const stage = get("example-stage");
  const resultsLink = get("example-results-link");
  const meter = get<HTMLProgressElement>("example-meter");
  const error = get("example-error");
  const viewer = get("example-viewer");
  const details = get("example-details");
  const credit = get<HTMLAnchorElement>("example-credit");
  const paper = get<HTMLAnchorElement>("example-paper");
  const summary = get("example-summary");
  let examples: Example[] = [];
  let active: AbortController | undefined;
  let selected: Example | undefined;
  let displayedCase: string | undefined;

  async function loadCatalogue() {
    error.hidden = true;
    submit.disabled = true;
    stage.textContent = "Loading example list…";
    progress.hidden = false;
    progress.setAttribute("data-waiting", "");
    meter.removeAttribute("value");
    let requested: Example | undefined;
    try {
      examples = await readCatalogue();
      dataset.replaceChildren(...[...new Set(examples.map(item => item.dataset))].map(name => new Option(name, name)));
      if (!dataset.options.length) throw new Error("Example list is empty");
      const requestedId = new URLSearchParams(window.location.search).get("case");
      requested = examples.find(example => example.id === requestedId);
      if (requested) dataset.value = requested.dataset;
      dataset.disabled = caseSelect.disabled = false;
      modelA.replaceChildren(...modelOptions());
      modelB.replaceChildren(...modelOptions());
      modelA.value = "baseline:2";
      modelB.value = "cps:2";
      modelA.disabled = modelB.disabled = false;
      syncModelOptions();
      pickDataset(requested?.id);
    } catch {
      error.textContent = "The example list could not load. Try again.";
      error.hidden = false;
      submit.textContent = "Retry";
    } finally {
      submit.disabled = false;
      progress.hidden = true;
    }
    if (requested) await openExample();
  }

  function pickCase() {
    selected = examples.find(item => item.id === caseSelect.value);
    if (!selected) return;
    summary.textContent = selected.origin + " · " + (selected.task === "brain" ? "Whole tumour" : "Left atrial cavity");
    credit.href = selected.citation;
    credit.textContent = selected.license ? "Dataset source · " + selected.license : "Dataset source";
    paper.hidden = !selected.paper;
    if (selected.paper) {
      paper.href = selected.paper.url;
      paper.textContent = selected.paper.label;
    } else {
      paper.removeAttribute("href");
    }
    details.hidden = false;
    if (displayedCase || active) {
      void openExample();
    } else {
      error.hidden = true;
      submit.textContent = "Open comparison";
    }
  }

  function pickDataset(caseId?: string) {
    caseSelect.replaceChildren(...examples.filter(item => item.dataset === dataset.value)
      .map(item => new Option(item.title, item.id)));
    if (caseId) caseSelect.value = caseId;
    pickCase();
  }

  function syncModelOptions() {
    for (const option of modelA.options) option.disabled = option.value === modelB.value;
    for (const option of modelB.options) option.disabled = option.value === modelA.value;
  }

  function changeModels() {
    syncModelOptions();
    if (displayedCase || active) void openExample();
  }

  async function openExample(moveToResults = false) {
    const example = selected;
    if (!example) return;
    const choices = [modelA.value, modelB.value] as const;
    const sameCase = displayedCase === example.id;
    const position = sameCase ? {
      slice: viewer.querySelector<HTMLInputElement>("[data-slice]")?.valueAsNumber,
      opacity: viewer.querySelector<HTMLInputElement>("[data-opacity]")?.valueAsNumber,
      differences: viewer.querySelector<HTMLInputElement>("[data-show-differences]")?.checked,
      divider: viewer.querySelector<HTMLInputElement>("[data-comparison-divider]")?.valueAsNumber,
      dividerOpen: viewer.querySelector<HTMLDetailsElement>(".slice-comparison")?.open,
    } : undefined;
    const reopen3D = sameCase && !!viewer.querySelector('[data-open-3d][aria-expanded="true"]');
    active?.abort();
    const request = new AbortController();
    active = request;
    if (!sameCase) closeLive3D(viewer);
    viewer.hidden = true;
    resultsLink.hidden = true;
    error.hidden = true;
    submit.textContent = "Loading example…";
    submit.disabled = true;
    viewer.setAttribute("aria-busy", "true");
    progress.hidden = false;
    progress.setAttribute("data-waiting", "");
    meter.removeAttribute("value");
    stage.textContent = "Loading MRI slices and segmentation overlays…";

    try {
      const manifest = await readExample(example, request.signal);
      if (request.signal.aborted) return;
      const comparison = compareModels(manifest, choices);
      await renderViewer(viewer, comparison, example.title, () => !request.signal.aborted, position);
      if (request.signal.aborted) return;
      viewer.hidden = false;
      displayedCase = example.id;
      if (reopen3D) viewer.querySelector<HTMLButtonElement>("[data-open-3d]")?.click();
      stage.textContent = "Example ready";
      progress.removeAttribute("data-waiting");
      meter.value = 1;
      resultsLink.hidden = false;
      if (moveToResults) {
        viewer.focus({ preventScroll: true });
        viewer.scrollIntoView({ block: "start" });
      }
    } catch {
      if (request.signal.aborted) return;
      error.textContent = "This comparison could not load. Retry or choose another case or model.";
      error.hidden = false;
      progress.hidden = true;
    } finally {
      if (!request.signal.aborted) {
        active = undefined;
        submit.textContent = error.hidden ? "Open comparison" : "Retry";
        submit.disabled = false;
        viewer.removeAttribute("aria-busy");
      }
    }
  }

  dataset.addEventListener("change", () => pickDataset());
  caseSelect.addEventListener("change", pickCase);
  modelA.addEventListener("change", changeModels);
  modelB.addEventListener("change", changeModels);
  form.addEventListener("submit", event => {
    event.preventDefault();
    if (examples.length) void openExample(true);
    else void loadCatalogue();
  });
  await loadCatalogue();
}
