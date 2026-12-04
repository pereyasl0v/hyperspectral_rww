const byId = id => document.getElementById(id);
const form = byId("form");
const source = byId("source");
const preset = byId("preset");
const channel = byId("channel");
const image = byId("preview");
const modes = {
  "Окно RAW": "visualization/preview.png",
  "RGB": "visualization/rgb.png",
  "Канал": null,
  "Среднее": "visualization/mean_spectrum.png",
  "Расстояние D²": "mahalanobis/mahalanobis_distance.png",
  "Отклонения": "mahalanobis/mahalanobis_anomalies_red.png",
};
let result;
let mode = "RGB";

function setFileName() {
  byId("filename").textContent = source.files[0]?.name || "Выберите RWW-файл";
}
source.addEventListener("change", setFileName);
for (const event of ["dragenter", "dragover", "dragleave", "drop"]) {
  byId("picker").addEventListener(event, e => {
    e.preventDefault();
    byId("picker").classList.toggle("drag", event === "dragenter" || event === "dragover");
    if (event === "drop" && e.dataTransfer.files.length === 1) {
      source.files = e.dataTransfer.files;
      setFileName();
    }
  });
}
preset.onchange = () => {
  const auto = preset.value === "auto";
  byId("manual-geometry").disabled = byId("manual-geometry").hidden = auto;
  if (!auto && preset.value) [byId("x").value, byId("k").value] = preset.value.split(",");
};
byId("view").onchange = () => {
  const hide = byId("view").value !== "channel";
  byId("preview-settings").disabled = byId("preview-settings").hidden = hide;
};
for (const field of ["x", "k"]) {
  byId(field).oninput = () => {
    const pair = [byId("x").value, byId("k").value].join(",");
    preset.value = Array.from(preset.options).some(option => option.value === pair) ? pair : "";
  };
}

function showMode() {
  for (const button of document.querySelectorAll(".views button")) {
    button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
  }
  byId("channel-tools").hidden = mode !== "Канал";
  byId("channel-value").value = channel.value;
  image.alt = mode === "Канал" ? "Спектральный канал " + channel.value : mode;
  if (mode === "Окно RAW") image.alt = "Канал " + result.preview[0] + " в заданном окне RAW";
  image.hidden = false;
  byId("image-error").hidden = true;
  const path = modes[mode] ?? ("visualization/channels/channel_" + channel.value.padStart(2, "0") + ".png");
  image.src = result.base + path;
}
for (const name of Object.keys(modes)) {
  const button = document.createElement("button");
  button.dataset.mode = name;
  button.textContent = name;
  button.onclick = () => { mode = name; showMode(); };
  document.querySelector(".views").appendChild(button);
}
channel.oninput = showMode;
image.onerror = () => { image.hidden = true; byId("image-error").hidden = false; };

function drawSpectrum(values) {
  const plot = byId("plot");
  plot.replaceChildren();
  function add(tag, attrs, label) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (label !== undefined) el.textContent = label;
    plot.appendChild(el);
  }
  const ceiling = Math.max(1, Math.ceil(Math.max(...values)));
  const y = value => 110 - value / ceiling * 98;
  for (const value of [0, ceiling / 2, ceiling]) {
    add("line", {x1:37, x2:636, y1:y(value), y2:y(value), stroke:"#d9e3dc"});
    add("text", {x:30, y:y(value)+4, "text-anchor":"end", "font-size":11, fill:"#526b62"}, String(value));
  }
  const points = values.map((value, i) => (37 + i * 599 / (values.length - 1)) + "," + y(value)).join(" ");
  add("polygon", {points:"37,110 " + points + " 636,110", fill:"#72bd9a", opacity:0.18});
  add("polyline", {points, fill:"none", stroke:"#13735d", "stroke-width":2.5});
  byId("last-channel").textContent = "Канал " + values.length;
}
function status(message, error = false) {
  byId("status").textContent = message;
  byId("status").classList.toggle("error", error);
}
async function requestJson(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("Не удалось получить ответ. Проверьте журнал локального сервера.");
  }
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new Error("Не удалось прочитать ответ сервера (HTTP " + response.status + ").");
  }
  if (!response.ok) throw new Error(payload.error || "Ошибка сервера (HTTP " + response.status + ").");
  return payload;
}

async function run(demo) {
  const file = source.files[0];
  if (!demo && !file) return;
  const title = demo ? "Демопример · синтетические данные" : file.name;
  const params = new URLSearchParams(new FormData(form));
  byId("submit").disabled = byId("demo").disabled = true;
  byId("dataset").textContent = title;
  byId("output").hidden = byId("download").hidden = true;
  status(demo ? "Рассчитываем демопример…" : "Проверяем параметры файла…");
  try {
    if (!demo) {
      const bytes = new Uint8Array(await file.slice(0, 32).arrayBuffer());
      const prefix = Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
      await requestJson("/validate?" + params + "&size=" + file.size + "&prefix=" + prefix);
      status("Обрабатываем файл…");
    }
    result = await requestJson(demo ? "/demo" : "/analyze?" + params, {
      method:"POST", headers:{"X-RWW-Client":"web"}, body:demo ? null : file,
    });
    for (const [id, value] of Object.entries({mx:result.x, my:result.y, mk:result.k, mc:result.count})) {
      byId(id).textContent = value.toLocaleString("ru-RU");
    }
    channel.max = result.k;
    const previewButton = document.querySelector('[data-mode="Окно RAW"]');
    previewButton.hidden = !result.preview;
    if (result.preview) {
      const [number, black, white] = result.preview;
      previewButton.textContent = "Канал " + number + " · RAW " + black + "–" + white;
    }
    channel.value = result.preview?.[0] || 1;
    mode = result.preview ? "Окно RAW" : "RGB";
    byId("dataset").textContent = title + " · " + result.encoding;
    showMode();
    drawSpectrum(result.spectrum);
    byId("output").hidden = byId("download").hidden = false;
    byId("download").href = result.base + "archive.zip";
    status("");
  } catch (error) {
    status(error.message, true);
  } finally {
    byId("submit").disabled = byId("demo").disabled = false;
  }
}
form.onsubmit = event => { event.preventDefault(); run(false); };
byId("demo").onclick = () => run(true);
run(true);
