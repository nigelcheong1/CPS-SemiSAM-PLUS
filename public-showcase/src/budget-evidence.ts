interface Budget {
  labelled: number;
  baseline: number;
  cps: number;
  pairs: [baseline: number, cps: number][];
}

interface Cohort {
  dataset: string;
  cases: number;
  budgets: Budget[];
}

const percent = new Intl.NumberFormat("en", {
  style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2,
});
const signedPoints = new Intl.NumberFormat("en", {
  minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "exceptZero",
});

function makeChart(cohort: Cohort) {
  const template = document.querySelector<HTMLTemplateElement>("#budget-chart-template")!;
  const chart = template.content.cloneNode(true) as DocumentFragment;
  const header = chart.querySelector("header")!;
  header.querySelector("h3")!.textContent = cohort.dataset;
  header.querySelector("p")!.textContent = cohort.cases + " held-out cases";
  const summary = chart.querySelector<HTMLElement>("[data-budget-summary]")!;
  const rows = chart.querySelector<HTMLElement>(".budget-rows")!;
  const body = chart.querySelector("tbody")!;
  const caption = chart.querySelector("caption")!;
  const rowByBudget = new Map<number, HTMLElement>();
  for (const budget of cohort.budgets) {
    const row = document.createElement("div");
    row.className = "budget-row";
    row.setAttribute("aria-label", budget.labelled + " labelled training cases");
    row.setAttribute("role", "group");
    row.style.setProperty("--baseline-value", budget.baseline * 100 + "%");
    row.style.setProperty("--cps-value", budget.cps * 100 + "%");
    row.innerHTML = `
      <span aria-hidden="true" data-annotation-count></span>
      <div class="budget-plot" aria-hidden="true"><i></i><b></b></div>
      <span class="budget-scores">
        <span class="baseline"><span class="visually-hidden">SemiSAM+ baseline </span><span data-mean-baseline></span></span>
        <span class="cps"><span class="visually-hidden">CPS-SemiSAM+ </span><span data-mean-cps></span></span>
      </span>`;
    row.querySelector("[data-annotation-count]")!.textContent = String(budget.labelled);
    row.querySelector("[data-mean-baseline]")!.textContent = percent.format(budget.baseline);
    row.querySelector("[data-mean-cps]")!.textContent = percent.format(budget.cps);
    rows.append(row);
    rowByBudget.set(budget.labelled, row);
  }

  function select(labelled: number) {
    const budget = cohort.budgets.find(entry => entry.labelled === labelled)!;
    for (const [key, row] of rowByBudget) {
      if (key === labelled) row.setAttribute("aria-current", "true");
      else row.removeAttribute("aria-current");
    }
    let higher = 0;
    let lower = 0;
    const caseRows = budget.pairs.map(([baseline, cps], index) => {
      const delta = cps - baseline;
      if (delta > 1e-12) higher++;
      if (delta < -1e-12) lower++;
      const row = document.createElement("tr");
      const name = document.createElement("th");
      name.scope = "row";
      name.textContent = "Case " + (index + 1);
      row.append(name);
      for (const value of [percent.format(baseline), percent.format(cps), signedPoints.format(delta * 100)]) {
        row.insertCell().textContent = value;
      }
      return row;
    });
    const meanDelta = signedPoints.format((budget.cps - budget.baseline) * 100);
    summary.textContent = `${meanDelta} percentage points mean Dice. CPS was higher on ${higher}, equal on ${cohort.cases - higher - lower}, and lower on ${lower} cases.`;
    caption.textContent = `${cohort.dataset} per-case Dice with ${labelled} labelled training ${labelled === 1 ? "case" : "cases"}`;
    body.replaceChildren(...caseRows);
  }
  return { chart, select };
}

export async function initBudgetEvidence(): Promise<void> {
  const host = document.querySelector<HTMLElement>("#budget-evidence")!;
  try {
    const response = await fetch(import.meta.env.BASE_URL + "showcase/budget-evidence.json");
    if (!response.ok) throw new Error("Missing hold-out data");
    const cohorts = await response.json() as Cohort[];
    const toolbar = document.createElement("div");
    toolbar.className = "budget-toolbar";
    toolbar.innerHTML = `
      <div class="budget-picker"><label for="evidence-budget">Inspect labelled training cases</label><select id="evidence-budget"></select></div>
      <div class="budget-legend"><span class="legend baseline"><i aria-hidden="true"></i>SemiSAM+ baseline</span>
      <span class="legend cps"><i aria-hidden="true"></i>CPS-SemiSAM+</span></div>`;
    const budgetInput = toolbar.querySelector("select")!;
    for (const { labelled } of cohorts[0].budgets) budgetInput.add(new Option(String(labelled), String(labelled)));
    budgetInput.value = "2";
    const charts = cohorts.map(makeChart);
    const layout = document.createElement("div");
    layout.className = "budget-grid";
    layout.append(...charts.map(({ chart }) => chart));
    function select() {
      for (const chart of charts) chart.select(Number(budgetInput.value));
    }
    budgetInput.addEventListener("change", select);
    select();
    host.replaceChildren(toolbar, layout);
  } catch {
    host.querySelector("p")!.textContent = "The held-out budget results could not be opened. Reload the demo to retry.";
  }
}
