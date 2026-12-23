import "./style.css";
import { initAnatomy } from "./anatomy";
import { initBudgetEvidence } from "./budget-evidence";
import { initLive } from "./live";
import { initMethodFilm } from "./method-film";
import { renderViewer, type Manifest, type Task } from "./viewer";

const atlas = document.querySelector<HTMLElement>("#atlas-viewer")!;
const caseButtons = [...document.querySelectorAll<HTMLButtonElement>("[data-case]")];
let currentRequest = 0;

function setAtlasStatus(message: string) {
  const status = document.createElement("p");
  status.className = "subtle";
  status.setAttribute("role", "status");
  status.textContent = message;
  atlas.replaceChildren(status);
}

const cases = fetch("/showcase/cases.json")
  .then(response => {
    if (!response.ok) throw new Error("Missing archived comparison");
    return response.json() as Promise<Manifest[]>;
  });

async function openCase(key: Task) {
  const token = ++currentRequest;
  for (const button of caseButtons) button.setAttribute("aria-pressed", String(button.dataset.case === key));
  setAtlasStatus("Opening archived comparison…");
  try {
    const manifest = (await cases).find(item => item.key === key);
    if (!manifest) throw new Error("Missing archived case");
    await renderViewer(atlas, manifest, "Archived predictions", () => token === currentRequest);
  } catch {
    if (token === currentRequest) setAtlasStatus("The archived comparison could not be opened. Reopen the demo to retry.");
  }
}

for (const button of caseButtons) button.addEventListener("click", () => openCase(button.dataset.case as Task));
for (const link of document.querySelectorAll<HTMLAnchorElement>("[data-open-case]")) {
  link.addEventListener("click", () => openCase(link.dataset.openCase as Task));
}
openCase("brain");
initLive();
void initBudgetEvidence();

initAnatomy();
initMethodFilm();
