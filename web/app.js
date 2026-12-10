const byId = id => document.getElementById(id);
const viewport = createViewport({ onSelect: selectPixel });
const source = byId("source");
let selectedLayer = "channel";
const derived = {
  mean: "visualization/mean_spectrum.png",
  distance: "mahalanobis/mahalanobis_distance.png",
  mask: "mahalanobis/mahalanobis_anomalies_red.png",
  local_rx_distance: "local_rx/score.png", local_rx_mask: "local_rx/anomalies.png",
  sam_distance: "sam/score.png", sam_mask: "sam/anomalies.png",
};
let active, generation = 0, selection;
let layerRequest = 0, spectrumRequest = 0, timer;
let pixelSpectrum = null;
function selectPixel(x, y) {
  if (!active?.visible || !active.worker) return;
  const id = ++spectrumRequest;
  byId("chart").hidden = false;
  byId("chart").setAttribute("aria-busy", "true");
  byId("spectrum-status").textContent = "";
  active.spectrumPending = true;
  syncAnalysisControls();
  active.worker.postMessage({ action: "spectrum", id, x, y });
}
function drawSpectrum(values) {
  const plot = byId("plot");
  plot.replaceChildren();
  function add(tag, attrs, label) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (label !== undefined) el.textContent = label;
    plot.appendChild(el);
  }
  const expanded = byId("chart").getAttribute("aria-expanded") === "true";
  const width = expanded ? 640 : 320, height = expanded ? 250 : 110;
  plot.setAttribute("viewBox", "0 0 " + width + " " + height);
  const xStart = 36, xEnd = width - 6, baseline = height - 12;
  const ceiling = Math.max(1, Math.ceil(Math.max(...values)));
  const y = value => baseline - value / ceiling * (height - 24);
  for (const value of [0, ceiling / 2, ceiling]) {
    add("line", { x1:xStart, x2:xEnd, y1:y(value), y2:y(value), stroke:"#d6dfe6" });
    add("text", { x:xStart - 6, y:y(value) + 4, "text-anchor":"end",
      "font-size":expanded ? 13 : 11, fill:"#52616e" }, String(value));
  }
  const points = values.map((value, i) => (xStart + i * (xEnd - xStart) / (values.length - 1)) + "," + y(value)).join(" ");
  add("polygon", { points:xStart + "," + baseline + " " + points + " " + xEnd + "," + baseline, fill:"#244e73", opacity:0.10 });
  add("polyline", { points, fill:"none", stroke:"#244e73", "stroke-width":expanded ? 2 : 1.5 });
  byId("last-channel").textContent = "Канал " + values.length;
}
function expandSpectrum(expanded) {
  const chart = byId("chart");
  chart.setAttribute("aria-expanded", String(expanded));
  const label = expanded ? "Свернуть спектральную сигнатуру" : "Развернуть спектральную сигнатуру";
  chart.setAttribute("aria-label", label);
  chart.title = label;
  byId("spectrum-action").textContent = expanded ? "⤡" : "⤢";
  if (pixelSpectrum) drawSpectrum(pixelSpectrum.values);
}
byId("chart").onclick = () => expandSpectrum(byId("chart").getAttribute("aria-expanded") !== "true");
byId("chart").onkeydown = event => {
  if (event.key === "Escape" && byId("chart").getAttribute("aria-expanded") === "true") {
    event.preventDefault();
    event.stopPropagation();
    expandSpectrum(false);
  }
};
document.addEventListener("keydown", byId("chart").onkeydown);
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
  pixelSpectrum = null;
  byId("chart").hidden = byId("download").hidden = true;
  byId("chart").setAttribute("aria-busy", "false");
  byId("plot").replaceChildren();
  byId("spectrum-status").textContent = "";
  expandSpectrum(false);
  byId("result-tools").hidden = true;
  byId("layers").hidden = true;
  byId("image-empty").hidden = false;
  byId("analysis-controls").disabled = true;
  byId("contrast-controls").disabled = true;
  byId("geometry-info").textContent = "Файл не открыт.";
  byId("analyze").textContent = "Рассчитать";
  byId("analyze").setAttribute("aria-busy", "false");
  byId("layer-name").textContent = "—";
  byId("analysis-status").textContent = "";
  byId("file-info").textContent = "";
  showStatus("");
  syncAnalysisControls();
}
function syncAnalysisControls() {
  const method = byId("analysis-method").value;
  const sam = method === "sam", local = method === "local_rx" || (sam && byId("sam-reference").value === "local");
  const pixel = sam && byId("sam-reference").value === "pixel";
  byId("sam-controls").hidden = !sam;
  byId("local-controls").hidden = !local;
  byId("rx-controls").hidden = method !== "local_rx";
  byId("sam-pixel").hidden = !pixel;
  byId("sam-pixel").textContent = active?.spectrumPending ? "Чтение спектра…" : pixelSpectrum
    ? "X " + pixelSpectrum.x + " · Y " + pixelSpectrum.y : "Выберите пиксель на снимке";
  byId("analyze").disabled = !active?.visible || active.analyzing || (pixel && (!pixelSpectrum || active.spectrumPending));
  byId("method-note").textContent = method === "local_rx"
    ? "RX сравнивает пиксель с фоном в квадратном окне, исключая центральную зону. У границ окно обрезается. PCA сохраняет компоненты с наибольшей дисперсией. Ковариация регуляризуется с коэффициентом 0,01. Все каналы требуют больше времени."
    : sam ? "SAM сравнивает форму спектров. Угол дан в радианах. Больший угол означает большее отличие от эталона. Маска выделяет отличающиеся спектры. Нулевые спектры исключаются. Координаты эталона отсчитываются от нуля."
    : "Махаланобис оценивает отклонение от фона всего снимка по исходным отсчётам.";
}
function analysisForLayer(layer) {
  const method = layer.startsWith("sam_") ? "sam" : layer.startsWith("local_rx_") ? "local_rx" : "global_rx";
  return layer === "mean" ? active.analysis : active.analyses?.[method];
}
function syncResults() {
  for (const [prefix, method] of [["global", "global_rx"], ["local", "local_rx"], ["sam", "sam"]]) {
    byId("result-" + prefix + "-score").disabled = byId("result-" + prefix + "-mask").disabled = !active?.analyses?.[method];
  }
}
function visualSettings() {
  const lower = byId("lower").valueAsNumber, upper = byId("upper").valueAsNumber;
  if (!(lower >= 0 && upper <= 100 && lower < upper)) throw Error("Проверьте границы процентилей яркости.");
  return { lower, upper };
}
function viewOptions() {
  const rgb = selectedLayer === "rgb";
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
  syncAnalysisControls();
  byId("analysis-controls").disabled = false;
  byId("layer-name").textContent = label;
  showStatus("");
}
function changeBand(number) {
  if (!active) return;
  if (!Number.isInteger(number)) {
    showStatus("Введите целый номер спектрального канала.", true);
    return;
  }
  const value = Math.max(1, Math.min(active.meta.k, number));
  byId("band").value = byId("band-slider").value = value;
  render();
}
function syncControls() {
  const channel = selectedLayer === "channel", rgb = selectedLayer === "rgb";
  const manual = channel && byId("stretch").value === "window";
  byId("mode-channel").setAttribute("aria-pressed", String(channel));
  byId("mode-rgb").setAttribute("aria-pressed", String(rgb));
  byId("result-view").value = Object.hasOwn(derived, selectedLayer) ? selectedLayer : "";
  byId("channel-tools").hidden = !channel;
  byId("contrast-tools").hidden = false;
  byId("contrast-controls").disabled = !channel && !rgb;
  byId("stretch").disabled = !channel;
  byId("stretch").hidden = rgb;
  byId("raw-window").hidden = !manual;
  byId("percentile-tools").hidden = manual;
  byId("band-total").textContent = "из " + active.meta.k;
  byId("band-prev").disabled = byId("band").valueAsNumber <= 1;
  byId("band-next").disabled = byId("band").valueAsNumber >= active.meta.k;
}
function render() {
  if (!active) return;
  const id = ++layerRequest;
  syncControls();
  try {
    if (Object.hasOwn(derived, selectedLayer)) {
      const output = analysisForLayer(selectedLayer);
      if (!output) return;
      const image = new Image();
      const isMask = selectedLayer === "mask" || selectedLayer.endsWith("_mask");
      const label = selectedLayer === "mean" ? "Среднее изображение" : (isMask ? "Маска · " : "") + output.label;
      image.onload = () => { if (layerRequest === id) display(image, label); };
      image.onerror = () => { if (layerRequest === id) showStatus("Результат недоступен. Повторите анализ.", true); };
      image.src = output.base + derived[selectedLayer];
      byId("download").href = output.base + "archive.zip";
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
        if (active !== current) return;
        if (data.action === "spectrum") {
          if (data.id !== spectrumRequest) return;
          byId("chart").setAttribute("aria-busy", "false");
          current.spectrumPending = false;
          byId("spectrum-status").textContent = data.error || "";
          if (data.spectrum) {
            pixelSpectrum = { values: data.spectrum, x: data.x, y: data.y };
            byId("spectrum-title").textContent = "Сигнатура · X " + data.x + " · Y " + data.y;
            drawSpectrum(data.spectrum);
          }
          syncAnalysisControls();
          return;
        }
        if (data.id !== layerRequest) return;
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
async function openFile(file, title, version) {
  if (version !== generation) return;
  selection = { file, title };
  byId("reopen").disabled = false;
  byId("file-title").textContent = title;
  byId("file-title").title = title;
  showStatus("Открываем изображение…");
  try {
    const params = new URLSearchParams(new FormData(byId("geometry-form")));
    params.set("view", "reference");
    const bytes = new Uint8Array(await file.slice(0, 32).arrayBuffer());
    const prefix = Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
    const meta = await requestJson("/validate?" + params + "&size=" + file.size + "&prefix=" + prefix);
    if (version !== generation) return;
    active = { file, meta, params, analyses: {}, controller: new AbortController(), analyzing: false, visible: false };
    syncResults();
    byId("file-info").textContent = (meta.bits_per_sample + " бит на отсчёт") + " · " +
      meta.x + " × " + meta.y + " пикс. · Каналов: " + meta.k + " · " +
      (file.size / 1024 ** 2).toLocaleString("ru-RU", { maximumFractionDigits: 1 }) + " МиБ";
    byId("layers").disabled = byId("layers").hidden = false;
    byId("contrast-controls").disabled = false;
    byId("image-empty").hidden = true;
    byId("analysis-status").textContent = "";
    byId("geometry-info").textContent = meta.x + " × " + meta.y + " пикс. · " + meta.k + " каналов · " + meta.bits_per_sample + " бит на отсчёт";
    byId("band-max").textContent = meta.k;
    byId("band").max = byId("band-slider").max = meta.k;
    const [band, black, white] = meta.preview ?? [1, 0, meta.packed12 ? 4095 : 255];
    byId("band").value = byId("band-slider").value = band;
    byId("black").value = black;
    byId("white").value = white;
    byId("stretch").value = meta.preview ? "window" : "auto";
    selectedLayer = meta.preview ? "channel" : "rgb";
    render();
  } catch (error) {
    if (version !== generation) return;
    selectToolsTab("geometry");
    showTools(true);
    showStatus(error.message, true);
  }
}
function selectFile(file) {
  const version = ++generation;
  reset();
  openFile(file, file.name, version);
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
    const method = byId("analysis-method").value;
    const reference = byId("sam-reference").value;
    params.set("method", method);
    params.set("reference", reference);
    if (method === "local_rx" || (method === "sam" && reference === "local")) {
      const inner = byId("inner-window").valueAsNumber, outer = byId("outer-window").valueAsNumber;
      if (!(Number.isInteger(inner) && Number.isInteger(outer) && inner >= 1 && inner < outer && outer <= 101 && inner % 2 && outer % 2))
        throw Error("Окна должны быть нечётными: исключение меньше фона, фон не больше 101 пикс.");
      params.set("inner", inner);
      params.set("outer", outer);
    }
    if (method === "local_rx") params.set("components", byId("rx-components").value);
    if (method === "sam" && reference === "pixel") {
      if (!pixelSpectrum || current.spectrumPending) throw Error("Выберите эталонный пиксель на снимке.");
      params.set("pixel_x", pixelSpectrum.x);
      params.set("pixel_y", pixelSpectrum.y);
    }
    if (selectedLayer === "channel") {
      const { window, band } = viewOptions();
      if (window) {
        params.set("view", "channel");
        params.set("number", band);
        params.set("black", window[0]);
        params.set("white", window[1]);
      } else params.set("view", "rgb");
    }
    current.analyzing = byId("analyze").disabled = true;
    byId("analyze").textContent = "Выполняется расчёт…";
    byId("analyze").setAttribute("aria-busy", "true");
    feedback.classList.remove("error");
    feedback.textContent = "Идёт расчёт. Изображение доступно для просмотра.";
    const output = await requestJson("/analyze?" + params, { method: "POST",
      headers: { "X-RWW-Client": "web" }, body: current.file, signal: current.controller.signal });
    if (current !== active) return;
    current.analysis = output;
    current.analyses[method] = output;
    if (output.retained) for (const [name, result] of Object.entries(current.analyses)) {
      if (!output.retained.includes(result.base.split("/")[2])) delete current.analyses[name];
    }
    syncResults();
    byId("result-tools").hidden = false;
    byId("download").hidden = false;
    byId("download").href = output.base + "archive.zip";
    byId("analyze").textContent = "Пересчитать";
    feedback.textContent = output.label + " · выделено " + output.count.toLocaleString("ru-RU") +
      (output.parameters.invalid_pixels ? " · без спектра " + output.parameters.invalid_pixels.toLocaleString("ru-RU") : "");

    selectedLayer = method === "global_rx" ? "mask" : method + "_mask";
    render();
  } catch (error) {
    if (current === active) {
      feedback.textContent = error.message;
      feedback.classList.add("error");
    }
  } finally {
    if (current === active) {
      current.analyzing = false;
      syncAnalysisControls();
      byId("analyze").textContent = current.analysis ? "Пересчитать" : "Рассчитать";
      byId("analyze").setAttribute("aria-busy", "false");
    }
  }
}
byId("browse").onclick = byId("panel-browse").onclick = () => source.click();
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
  const { file, title } = selection;
  reset();
  openFile(file, title, ++generation);
};
byId("analyze").onclick = analyze;
byId("analysis-method").onchange = byId("sam-reference").onchange = syncAnalysisControls;
byId("mode-channel").onclick = () => { selectedLayer = "channel"; render(); };
byId("mode-rgb").onclick = () => { selectedLayer = "rgb"; render(); };
byId("result-view").onchange = e => {
  if (e.target.value) { selectedLayer = e.target.value; render(); }
};
byId("stretch").onchange = render;
byId("band-prev").onclick = () => changeBand(byId("band").valueAsNumber - 1);
byId("band-next").onclick = () => changeBand(byId("band").valueAsNumber + 1);
for (const name of ["black", "white", "lower", "upper"]) byId(name).onchange = render;
byId("band").onchange = () => changeBand(byId("band").valueAsNumber);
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


// Положение справки рассчитывается в координатах окна, вне обрезки панелей.
function positionInfo(info) {
  const box = info.querySelector(".info-body");
  const anchor = info.querySelector("summary").getBoundingClientRect();
  const bounds = box.getBoundingClientRect();
  const margin = 12;
  const left = Math.max(margin, Math.min(anchor.left, window.innerWidth - bounds.width - margin));
  const below = anchor.bottom + 7;
  const top = below + bounds.height <= window.innerHeight - margin
    ? below : Math.max(margin, anchor.top - bounds.height - 7);
  box.style.left = left + "px";
  box.style.top = top + "px";
}
for (const info of document.querySelectorAll("details.info")) {
  info.addEventListener("toggle", () => {
    if (info.open) positionInfo(info);
  });
}
function repositionInfo() {
  for (const info of document.querySelectorAll("details.info[open]")) positionInfo(info);
}
window.addEventListener("resize", repositionInfo);
document.addEventListener("scroll", repositionInfo, true);

// Справка открывается с клавиатуры и закрывается по Escape или щелчку вне блока.
document.addEventListener("keydown", event => {
  if (event.key !== "Escape") return;
  for (const info of document.querySelectorAll("details.info[open]")) {
    if (info.contains(document.activeElement)) info.querySelector("summary").focus();
    info.open = false;
  }
});
document.addEventListener("click", event => {
  for (const info of document.querySelectorAll("details.info[open]")) {
    if (!info.contains(event.target)) info.open = false;
  }
});


const toolsTabs = [...document.querySelectorAll('[role="tab"]')];
const compactTools = window.matchMedia("(max-width: 800px)");
function selectToolsTab(panelId) {
  for (const info of document.querySelectorAll("details.info[open]")) info.open = false;
  for (const tab of toolsTabs) {
    const selected = tab.getAttribute("aria-controls") === panelId;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    byId(tab.getAttribute("aria-controls")).hidden = !selected;
  }
}
function showTools(open) {
  byId("tools").hidden = compactTools.matches && !open;
  byId("tools-toggle").setAttribute("aria-expanded", String(!byId("tools").hidden));
}
for (const tab of toolsTabs) {
  tab.onclick = () => selectToolsTab(tab.getAttribute("aria-controls"));
  tab.onkeydown = event => {
    const current = toolsTabs.indexOf(tab);
    let next;
    if (event.key === "ArrowRight") next = (current + 1) % toolsTabs.length;
    else if (event.key === "ArrowLeft") next = (current - 1 + toolsTabs.length) % toolsTabs.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = toolsTabs.length - 1;
    else return;
    event.preventDefault();
    toolsTabs[next].click();
    toolsTabs[next].focus({ preventScroll: true });
  };
}
byId("tools-toggle").onclick = () => showTools(byId("tools").hidden);
byId("tools-close").onclick = () => {
  showTools(false);
  byId("tools-toggle").focus({ preventScroll: true });
};
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && compactTools.matches && !byId("tools").hidden) {
    showTools(false);
    byId("tools-toggle").focus({ preventScroll: true });
  }
});
compactTools.addEventListener("change", () => showTools(false));
showTools(false);
