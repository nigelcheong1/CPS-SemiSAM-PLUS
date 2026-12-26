import "./style.css";
import { initAnatomy } from "./anatomy";
import { initBudgetEvidence } from "./budget-evidence";
import { readCatalogue, readExample } from "./cases";
import { initExplore } from "./explore";
import { initHeartFeature } from "./heart-feature";
import { initMethodFilm } from "./method-film";
import { renderViewer, type Task } from "./viewer";

const atlas = document.querySelector<HTMLElement>("#atlas-viewer")!;
const caseButtons = [...document.querySelectorAll<HTMLButtonElement>("[data-case]")];
let currentRequest: AbortController | undefined;

function setAtlasStatus(message: string) {
  const status = document.createElement("p");
  status.className = "subtle";
  status.setAttribute("role", "status");
  status.textContent = message;
  atlas.replaceChildren(status);
}

async function openCase(key: Task) {
  currentRequest?.abort();
  const request = new AbortController();
  currentRequest = request;
  for (const button of caseButtons) button.setAttribute("aria-pressed", String(button.dataset.case === key));
  setAtlasStatus("Opening archived comparison…");

  try {
    const examples = await readCatalogue();
    if (request.signal.aborted) return;
    const eligible = examples.filter(item => item.task === key);
    const example = eligible.find(item => item.evidence) ?? eligible[0];
    if (!example) throw new Error("Missing archived case");
    const manifest = await readExample(example, request.signal);
    // The Evidence Atlas has its own comparison layout. The explorer opens the same case in 3D.
    manifest.surfaces = undefined;
    await renderViewer(atlas, manifest, example.origin + " · " + example.title, () => !request.signal.aborted);
  } catch {
    if (!request.signal.aborted) setAtlasStatus("The comparison could not be opened. Select a case to retry.");
  }
}

for (const button of caseButtons) button.addEventListener("click", () => void openCase(button.dataset.case as Task));
for (const link of document.querySelectorAll<HTMLAnchorElement>("[data-open-case]")) {
  link.addEventListener("click", () => void openCase(link.dataset.openCase as Task));
}
void openCase("brain");
void initExplore();
void initBudgetEvidence();
initAnatomy();
initHeartFeature();
if (document.querySelector(".method-film-player")) initMethodFilm();
