import type { Checkpoint, Manifest, Task } from "./viewer";

export interface Example {
  id: string;
  dataset: string;
  title: string;
  task: Task;
  origin: string;
  citation: string;
  paper?: { label: string; url: string };
  license?: string;
  evidence?: boolean;
  manifest: string;
}

const base = new URL(import.meta.env.BASE_URL, document.baseURI);
const catalogueUrl = new URL("examples/catalogue.json", base);

async function readJson<T>(url: URL, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error("Example asset could not be loaded");
  return response.json() as Promise<T>;
}

let catalogue: Promise<Example[]> | undefined;

export function readCatalogue(): Promise<Example[]> {
  return catalogue ??= readJson<Example[]>(catalogueUrl).catch(error => {
    catalogue = undefined;
    throw error;
  });
}

const modelFamilies = { baseline: "SemiSAM+", cps: "CPS-SemiSAM+" } as const;
type Family = keyof typeof modelFamilies;

function selectionId(family: Family, budget: number) {
  return family + ":" + budget;
}

function modelLabel(family: Family, budget: number) {
  return modelFamilies[family] + " · " + budget + (budget === 1 ? " labelled case" : " labelled cases");
}

export function modelOptions() {
  return (Object.keys(modelFamilies) as Family[]).map(family => {
    const group = document.createElement("optgroup");
    group.label = modelFamilies[family];
    group.append(...[1, 2, 3, 5].map(budget => new Option(modelLabel(family, budget), selectionId(family, budget))));
    return group;
  });
}

export function compareModels(manifest: Manifest, choices: readonly [string, string]): Manifest {
  const selected = choices.map(choice => manifest.predictions?.find(model => selectionId(model.family, model.labelled) === choice));
  const [first, second] = selected;
  if (!first || !second || first.model === second.model) throw new Error("Two different checkpoints are required");

  function panel(checkpoint: Checkpoint, kind: "baseline" | "cps") {
    const { model, family, labelled, dice, url } = checkpoint;
    return { kind, model, label: modelLabel(family, labelled), dice, url };
  }

  const defaultPair = manifest.panels.find(item => item.kind === "baseline")?.model === first.model
    && manifest.panels.find(item => item.kind === "cps")?.model === second.model;
  return {
    ...manifest,
    panels: [...manifest.panels.filter(item => item.kind === "input" || item.kind === "reference"),
      panel(first, "baseline"), panel(second, "cps")],
    surfaces: { ...manifest.surfaces, baseline: first.surface, cps: second.surface },
    cohort: defaultPair ? manifest.cohort : undefined,
  };
}

export async function readExample(example: Example, signal?: AbortSignal): Promise<Manifest> {
  const url = new URL(example.manifest, catalogueUrl);
  const manifest = await readJson<Manifest>(url, signal);
  for (const panel of manifest.panels) panel.url = new URL(panel.url, url).href;
  for (const surface of Object.values(manifest.surfaces ?? {})) {
    if ("url" in surface) surface.url = new URL(surface.url, url).href;
  }
  for (const prediction of manifest.predictions ?? []) {
    prediction.url = new URL(prediction.url, url).href;
    if ("url" in prediction.surface) prediction.surface.url = new URL(prediction.surface.url, url).href;
  }
  return manifest;
}
