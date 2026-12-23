import { closeLive3D, renderViewer, type Manifest } from "./viewer";

interface Job {
  state: "queued" | "running" | "ready" | "failed";
  stage: string;
  progress?: number | null;
  detail?: string;
  error?: string;
  result?: Manifest;
}

const referenceFormat = /\.(nii\.gz|nrrd)$/i;

function upload(data: FormData, onProgress: (value: number | null) => void): Promise<string> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/api/jobs");
    request.responseType = "json";
    request.timeout = 90_000;
    request.upload.onprogress = event => onProgress(event.lengthComputable ? event.loaded / event.total : null);
    request.upload.onload = () => onProgress(null);
    request.onload = () => {
      if (request.status >= 200 && request.status < 300 && request.response?.id) {
        resolve(request.response.id);
      } else {
        reject(new Error(apiMessage(request.response?.detail, "The inference service could not accept this volume.")));
      }
    };
    request.onerror = () => reject(new Error("The local inference service could not be reached."));
    request.ontimeout = () => reject(new Error("The upload timed out. Check the local service and try again."));
    request.send(data);
  });
}

function apiMessage(value: unknown, fallback: string): string {
  return typeof value === "string" && value ? value : fallback;
}

async function waitForResult(id: string, onProgress: (job: Job) => void): Promise<Manifest> {
  const deadline = performance.now() + 420_000;
  while (performance.now() < deadline) {
    const response = await fetch("/api/jobs/" + encodeURIComponent(id), {
      cache: "no-store",
      signal: AbortSignal.timeout(15_000),
    });
    if (!response.ok) throw new Error("The local service could not retrieve the run. Try again.");
    const job: Job = await response.json();
    if (job.state === "ready" && job.result) return job.result;
    if (job.state === "failed") throw new Error(apiMessage(job.error, "Segmentation failed. Check the MRI volume and try again."));
    onProgress(job);
    await new Promise(resolve => setTimeout(resolve, 340));
  }
  throw new Error("The run did not report a result in time. Check the local service before retrying.");
}

export function initLive() {
  const get = <T extends HTMLElement = HTMLElement>(id: string) => document.querySelector<T>("#" + id)!;
  const form = get<HTMLFormElement>("live-form");
  const volume = get<HTMLInputElement>("volume");
  const dropzone = get("dropzone");
  const referenceField = get("reference-field");
  const reference = get<HTMLInputElement>("reference");
  const removeReference = get<HTMLButtonElement>("clear-reference");
  const task = get<HTMLSelectElement>("task");
  const mode = get<HTMLSelectElement>("mode");
  const budget = get<HTMLSelectElement>("budget");
  const submit = get<HTMLButtonElement>("run-button");
  const error = get("run-error");
  const progress = get("run-progress");
  const stageLabel = get("run-stage");
  const measure = get("run-measure");
  const meter = get<HTMLProgressElement>("run-meter");
  const detail = get("run-detail");
  const fill = get("run-fill");
  const result = get("live-viewer");
  const resultLink = get("view-results");
  const runtime = get("runtime-status");
  let selectedFile: File | undefined;
  let busy = false;

  function showError(message = "", field?: HTMLInputElement) {
    error.textContent = message;
    error.hidden = !message;
    for (const [input, hints] of [[volume, "file-hint task-hint"], [reference, "reference-hint"]] as const) {
      if (input === field) input.setAttribute("aria-invalid", "true");
      else input.removeAttribute("aria-invalid");
      input.setAttribute("aria-describedby", hints + (input === field ? " run-error" : ""));
    }
  }

  function clearReference() {
    reference.value = "";
    removeReference.hidden = true;
  }

  function clearFile() {
    volume.value = "";
    selectedFile = undefined;
    clearReference();
    referenceField.hidden = reference.disabled = true;
    get("drop-title").textContent = "Drop an MRI volume";
    get("drop-copy").textContent = "or browse files";
  }

  function updateFile(file: File | undefined) {
    if (busy || !file) return;
    showError();
    const canPair = referenceFormat.test(file.name);
    if (!canPair && !/\.h5$/i.test(file.name)) {
      clearFile();
      showError("Choose an MRI volume in .h5, .nii.gz or .nrrd format.", volume);
      return;
    }
    selectedFile = file;
    clearReference();
    referenceField.hidden = reference.disabled = !canPair;
    get("drop-title").textContent = file.name;
    get("drop-copy").textContent = "Choose a different file";
  }

  function updateReference() {
    const file = reference.files?.[0];
    if (file && (!referenceFormat.test(file.name) || file.size === 0)) {
      clearReference();
      showError("Choose a nonempty expert label in .nii.gz or .nrrd format.", reference);
      return;
    }
    showError();
    removeReference.hidden = !file;
  }

  function showProgress(stage: string, value: number | null | undefined, information = "") {
    const fraction = typeof value === "number" && Number.isFinite(value)
      ? Math.max(0, Math.min(1, value))
      : undefined;
    progress.hidden = false;
    progress.toggleAttribute("data-waiting", fraction === undefined);
    resultLink.hidden = stage !== "Results ready";
    measure.hidden = !resultLink.hidden;
    if (stageLabel.textContent !== stage) stageLabel.textContent = stage;
    if (fraction === undefined) meter.removeAttribute("value");
    else meter.value = fraction;
    fill.style.transform = fraction === undefined ? "" : "scaleX(" + fraction + ")";
    measure.textContent = fraction === undefined ? "" : Math.round(fraction * 100) + "%";
    detail.textContent = information;
  }

  function toggleBusy(value: boolean) {
    busy = value;
    for (const element of [volume, task, mode, budget, submit, removeReference]) element.disabled = value;
    reference.disabled = value || referenceField.hasAttribute("hidden");
    submit.textContent = value ? "Segmentation running…" : "Run segmentation";
  }

  volume.addEventListener("change", () => updateFile(volume.files?.[0]));
  reference.addEventListener("change", updateReference);
  removeReference.addEventListener("click", () => {
    clearReference();
    showError();
    reference.focus();
  });

  function bindDrop(zone: HTMLElement, receive: (files: FileList) => void) {
    zone.addEventListener("dragover", event => {
      event.preventDefault();
      if (!busy) zone.setAttribute("data-dragging", "");
    });
    zone.addEventListener("dragleave", event => {
      if (!(event.relatedTarget instanceof Node) || !zone.contains(event.relatedTarget)) zone.removeAttribute("data-dragging");
    });
    zone.addEventListener("drop", event => {
      event.preventDefault();
      zone.removeAttribute("data-dragging");
      const files = event.dataTransfer?.files;
      if (!busy && files?.length) receive(files);
    });
  }

  bindDrop(dropzone, files => {
    if (files.length === 1) {
      volume.value = "";
      updateFile(files[0]);
    } else {
      clearFile();
      showError("Drop one MRI volume at a time.", volume);
    }
  });
  bindDrop(referenceField, files => {
    if (reference.disabled) return;
    if (files.length !== 1) {
      showError("Drop one expert label at a time.", reference);
      return;
    }
    reference.files = files;
    updateReference();
  });
  window.addEventListener("dragover", event => {
    if (event.dataTransfer?.types.includes("Files")) event.preventDefault();
  });
  window.addEventListener("drop", event => {
    if (event.dataTransfer?.types.includes("Files")) event.preventDefault();
  });
  task.addEventListener("change", () => {
    get("task-hint").textContent = task.value === "brain"
      ? "Use a prepared H5 or a skull-stripped BraTS 2019 FLAIR volume."
      : "Use a prepared H5 or an LA volume with a verified crop.";
  });

  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (busy) return;
    showError();
    if (!selectedFile) {
      showError("Choose an MRI volume to start segmentation.", volume);
      volume.focus();
      return;
    }
    const data = new FormData(form);
    data.set("file", selectedFile);
    const hasReference = !reference.disabled && !!reference.files?.length;
    if (!hasReference) data.delete("reference");
    const uploadStage = hasReference ? "Uploading MRI and expert label" : "Uploading MRI volume";
    const checkStage = hasReference ? "Checking MRI and expert label" : "Checking the MRI volume";
    const name = selectedFile.name;
    toggleBusy(true);
    closeLive3D(result);
    result.hidden = true;
    showProgress(uploadStage, 0, name);
    try {
      const id = await upload(data, value => {
        if (value === null) showProgress(checkStage, null, name);
        else showProgress(uploadStage, value, name);
      });
      const manifest = await waitForResult(id, job => {
        showProgress(job.stage || "Running segmentation", job.progress, job.detail || name);
      });
      showProgress("Opening linked slices", null, name);
      await renderViewer(result, manifest, name);
      result.hidden = false;
      showProgress("Results ready", 1, name);
    } catch (failure) {
      progress.hidden = true;
      const message = failure instanceof Error ? failure.message : "Segmentation could not be completed.";
      showError(message, message.startsWith("Expert label") ? reference : undefined);
    } finally {
      toggleBusy(false);
    }
  });

  fetch("/api/health", { cache: "no-store" })
    .then(response => response.ok ? response.json() : Promise.reject())
    .then(health => {
      runtime.toggleAttribute("data-offline", health.available === false);
      runtime.textContent = health.available === false ? health.error : "Local inference service";
      runtime.hidden = false;
    })
    .catch(() => {
      runtime.setAttribute("data-offline", "");
      runtime.textContent = "Local inference service unavailable";
      runtime.hidden = false;
    });
}
