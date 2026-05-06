const stateSelect = document.getElementById("stateSelect");
const apiBaseInput = document.getElementById("apiBase");
const loadBtn = document.getElementById("loadBtn");
const tableBody = document.getElementById("tableBody");
const kpiTotal = document.getElementById("kpiTotal");
const kpiAvg = document.getElementById("kpiAvg");
const kpiModel = document.getElementById("kpiModel");
const freqBadge = document.getElementById("freqBadge");

let chart;

function formatNumber(num) {
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(num);
}

async function fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  return res.json();
}

async function loadStates() {
  const api = apiBaseInput.value.trim().replace(/\/$/, "");
  const data = await fetchJson(`${api}/states`);
  stateSelect.innerHTML = "";
  data.states.forEach((s) => {
    const option = document.createElement("option");
    option.value = s;
    option.textContent = s;
    stateSelect.appendChild(option);
  });
}

function renderChart(labels, values) {
  const ctx = document.getElementById("forecastChart").getContext("2d");
  if (chart) chart.destroy();

  chart = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Predicted Sales",
          data: values,
          borderColor: "#6d7cff",
          backgroundColor: "rgba(109,124,255,0.2)",
          borderWidth: 3,
          pointBackgroundColor: "#2dd4bf",
          pointRadius: 4,
          fill: true,
          tension: 0.3,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { labels: { color: "#eef2ff" } },
      },
      scales: {
        x: { ticks: { color: "#a9b2d1" }, grid: { color: "rgba(255,255,255,0.08)" } },
        y: { ticks: { color: "#a9b2d1" }, grid: { color: "rgba(255,255,255,0.08)" } },
      },
    },
  });
}

function renderTable(points) {
  tableBody.innerHTML = "";
  points.forEach((p) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${p.date}</td><td>${formatNumber(p.prediction)}</td>`;
    tableBody.appendChild(tr);
  });
}

async function loadForecast() {
  const api = apiBaseInput.value.trim().replace(/\/$/, "");
  const state = stateSelect.value;
  const data = await fetchJson(`${api}/forecast/${encodeURIComponent(state)}`);

  const labels = data.predictions.map((p) => p.date);
  const values = data.predictions.map((p) => p.prediction);

  renderChart(labels, values);
  renderTable(data.predictions);

  const total = values.reduce((a, b) => a + b, 0);
  const avg = total / values.length;
  kpiTotal.textContent = formatNumber(total);
  kpiAvg.textContent = formatNumber(avg);
  kpiModel.textContent = data.best_model.toUpperCase();
  freqBadge.textContent = `Frequency: ${data.freq}`;
}

loadBtn.addEventListener("click", async () => {
  try {
    if (!stateSelect.options.length) await loadStates();
    await loadForecast();
  } catch (err) {
    alert(`Could not load forecast. Ensure training is complete and API is running.\n\n${err.message}`);
  }
});

(async () => {
  try {
    await loadStates();
    if (stateSelect.options.length > 0) {
      await loadForecast();
    }
  } catch (err) {
    console.warn(err.message);
  }
})();
