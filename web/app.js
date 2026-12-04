const byId = id => document.getElementById(id);
const viewport = createViewport();
const layer = byId("layer"), source = byId("source");
const derived = {
  mean: "visualization/mean_spectrum.png",
  distance: "mahalanobis/mahalanobis_distance.png",
  mask: "mahalanobis/mahalanobis_anomalies_red.png",
};
let active, generation = 0, selection;
let layerRequest = 0, timer;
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
function showStatus(message, error = false) {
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

function reset() {
  clearTimeout(timer);
  active?.worker?.terminate();
  active?.controller.abort();
  active = null;
  layerRequest++;
  viewport.clear();
  byId("layers").disabled = byId("analyze").disabled = byId("save-png").disabled = true;
  byId("chart").hidden = byId("download").hidden = true;
  byId("result-layers").disabled = true;
  byId("analyze").textContent = "Запустить анализ";
  byId("layer-name").textContent = "—";
  byId("analysis-status").textContent = "";
  byId("file-info").textContent = "";
  showStatus("");
}
function visualSettings() {
  const lower = byId("lower").valueAsNumber, upper = byId("upper").valueAsNumber;
  if (!(lower >= 0 && upper <= 100 && lower < upper)) throw Error("Проверьте границы процентилей яркости.");
  return { lower, upper };
}
function viewOptions() {
  const rgb = layer.value === "rgb";
  const band = byId("band").valueAsNumber;
  const window = !rgb && byId("stretch").value === "window"
    ? [byId("black").valueAsNumber, byId("white").valueAsNumber] : null;
  if (!rgb && (!Number.isInteger(band) || band < 1 || band > active.meta.k)) throw Error("Проверьте номер канала.");
  if (window && !(window.every(Number.isInteger) && window[0] >= 0 && window[1] > window[0] && window[1] <= 65535))
    throw Error("Белый уровень должен быть больше чёрного. Допустимые значения RAW — 0–65535.");
  return { ...visualSettings(), band, rgb, window };
}
function display(drawable, label) {
  viewport.setImage(drawable, !active.visible);
  active.visible = true;
  byId("save-png").disabled = false;
  byId("analyze").disabled = active.analyzing;
  byId("layer-name").textContent = label;
  showStatus("");
}
function render() {
  if (!active) return;
  const id = ++layerRequest;
  byId("channel-tools").hidden = layer.value !== "channel";
  byId("raw-window").hidden = byId("stretch").value !== "window";
  try {
    if (Object.hasOwn(derived, layer.value)) {
      if (!active.analysis) return;
      const image = new Image();
      const label = layer.selectedOptions[0].textContent;
      image.onload = () => { if (layerRequest === id) display(image, label); };
      image.onerror = () => { if (layerRequest === id) showStatus("Результат недоступен. Повторите анализ.", true); };
      image.src = active.analysis.base + derived[layer.value];
      return;
    }
    const options = viewOptions();
    active.label = options.rgb ? "RGB" : "Канал " + options.band +
      (options.window ? " · RAW " + options.window.join("–") : "");
    const message = { id, ...options };
    if (!active.worker) {
      const current = active;
      current.worker = new Worker("/preview.js");
      current.worker.onmessage = ({ data }) => {
        if (active !== current || data.id !== layerRequest) return;
        if (data.error) return showStatus(data.error, true);
        display(new ImageData(data.pixels, current.meta.x, current.meta.y), current.label);
      };
      current.worker.onerror = () => {
        if (active === current) showStatus("Ошибка просмотра файла. Откройте его повторно.", true);
      };
      message.file = current.file;
      message.meta = current.meta;
    }
    active.worker.postMessage(message);
  } catch (error) { showStatus(error.message, true); }
}
async function openFile(file, title, version, demo = false) {
  if (version !== generation) return;
  selection = { file, title, demo };
  byId("reopen").disabled = false;
  byId("file-title").textContent = title;
  showStatus("Открываем изображение…");
  try {
    const params = new URLSearchParams(new FormData(byId("geometry-form")));
    if (demo) params.set("geometry", "auto");
    params.set("view", "reference");
    const bytes = new Uint8Array(await file.slice(0, 32).arrayBuffer());
    const prefix = Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
    const meta = await requestJson("/validate?" + params + "&size=" + file.size + "&prefix=" + prefix);
    if (version !== generation) return;
    active = { file, meta, params, controller: new AbortController(), analyzing: false, visible: false };
    byId("file-info").textContent = (meta.packed12 ? "RAW12" : "RAW8") + " · " +
      meta.x + " × " + meta.y + " пикс. · Каналов: " + meta.k + " · " +
      (file.size / 1024 ** 2).toLocaleString("ru-RU", { maximumFractionDigits: 1 }) + " МиБ";
    byId("layers").disabled = false;
    byId("band").max = byId("band-slider").max = meta.k;
    const [band, black, white] = meta.preview ?? [1, 0, meta.packed12 ? 4095 : 255];
    byId("band").value = byId("band-slider").value = band;
    byId("black").value = black;
    byId("white").value = white;
    byId("stretch").value = meta.preview ? "window" : "auto";
    layer.value = meta.preview ? "channel" : "rgb";
    render();
  } catch (error) {
    if (version !== generation) return;
    byId("geometry").open = true;
    showStatus(error.message, true);
  }
}
function selectFile(file) {
  const version = ++generation;
  reset();
  openFile(file, file.name, version);
}
async function demo() {
  const version = ++generation;
  reset();
  selection = null;
  byId("reopen").disabled = true;
  byId("file-title").textContent = "Демопример";
  showStatus("Открываем демопример…");
  try {
    const response = await fetch("/demo.rww");
    if (!response.ok) throw Error("Не удалось открыть демопример.");
    const file = new File([await response.blob()], "demo.rww");
    await openFile(file, "Демопример · синтетические данные", version, true);
  } catch (error) { if (version === generation) showStatus(error.message, true); }
}
async function analyze() {
  const current = active;
  if (!current?.visible || current.analyzing) return;
  const feedback = byId("analysis-status");
  try {
    const params = new URLSearchParams(current.params);
    const { lower, upper } = visualSettings();
    const anomaly = byId("anomaly").valueAsNumber;
    if (!(anomaly > 0 && anomaly < 100)) throw Error("Процентиль отклонений должен быть между 0 и 100.");
    params.set("lower", lower);
    params.set("upper", upper);
    params.set("anomaly", anomaly);
    if (layer.value === "channel") {
      const { window, band } = viewOptions();
      if (window) {
        params.set("view", "channel");
        params.set("number", band);
        params.set("black", window[0]);
        params.set("white", window[1]);
      } else params.set("view", "rgb");
    }
    current.analyzing = byId("analyze").disabled = true;
    feedback.classList.remove("error");
    feedback.textContent = "Идёт расчёт. Изображение доступно для просмотра.";
    const output = await requestJson("/analyze?" + params, { method: "POST",
      headers: { "X-RWW-Client": "web" }, body: current.file, signal: current.controller.signal });
    if (current !== active) return;
    current.analysis = output;
    byId("result-layers").disabled = false;
    byId("chart").hidden = byId("download").hidden = false;
    byId("download").href = output.base + "archive.zip";
    byId("analyze").textContent = "Пересчитать";
    feedback.textContent = "Выделено пикселей: " + output.count.toLocaleString("ru-RU") +
      " · процентиль " + anomaly.toLocaleString("ru-RU");
    drawSpectrum(output.spectrum);
    layer.value = "mask";
    render();
  } catch (error) {
    if (current === active) {
      feedback.textContent = error.message;
      feedback.classList.add("error");
    }
  } finally {
    if (current === active) current.analyzing = byId("analyze").disabled = false;
  }
}
byId("browse").onclick = () => source.click();
source.onchange = () => {
  const file = source.files[0];
  if (file) selectFile(file);
  source.value = "";
};
const stage = byId("stage");
for (const name of ["dragover", "drop"]) {
  window.addEventListener(name, e => {
    if (!e.dataTransfer.types.includes("Files")) return;
    e.preventDefault();
    stage.classList.toggle("drag", name === "dragover");
    if (name === "drop" && e.dataTransfer.files.length) selectFile(e.dataTransfer.files[0]);
  });
}
window.addEventListener("dragleave", e => { if (!e.relatedTarget) stage.classList.remove("drag"); });
byId("preset").onchange = e => {
  const value = e.target.value;
  byId("manual").hidden = byId("manual").disabled = value === "auto";
  if (value.includes(",")) [byId("x").value, byId("k").value] = value.split(",");
};
for (const name of ["x", "k"]) byId(name).oninput = () => { byId("preset").value = "custom"; };
byId("geometry-form").onsubmit = e => {
  e.preventDefault();
  if (!selection) return;
  const { file, title, demo } = selection;
  reset();
  openFile(file, title, ++generation, demo);
};
byId("demo").onclick = demo;
byId("analyze").onclick = analyze;
layer.onchange = byId("stretch").onchange = render;
for (const name of ["black", "white", "lower", "upper"]) byId(name).onchange = render;
byId("band").onchange = e => { byId("band-slider").value = e.target.value; render(); };
byId("band-slider").oninput = e => {
  byId("band").value = e.target.value;
  clearTimeout(timer);
  timer = setTimeout(render, 70);
};
byId("save-png").onclick = () => {
  const filename = active.file.name.replace(/\.rww$/i, "") + " - " + byId("layer-name").textContent + ".png";
  byId("raster").toBlob(blob => {
    if (!blob) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  });
};
demo();
