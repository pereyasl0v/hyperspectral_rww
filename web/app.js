const byId = id => document.getElementById(id);
const viewport = createViewport({ onSelect: selectPixel });
const source = byId("source");
let selectedLayer = "channel";
const derived = {
  mean: "visualization/mean_spectrum.png",
  ground_truth: "ground_truth.png",
  distance: "mahalanobis/mahalanobis_distance.png",
  mask: "mahalanobis/mahalanobis_anomalies_red.png",
  local_rx_distance: "local_rx/score.png", local_rx_mask: "local_rx/anomalies.png",
  sam_distance: "sam/score.png", sam_mask: "sam/anomalies.png",
  filtered: "filtered/anomalies.png", local_rx_filtered: "filtered/anomalies.png", sam_filtered: "filtered/anomalies.png",
};
const resultMethods = [["global", "global_rx"], ["local", "local_rx"], ["sam", "sam"]];
const localContrasts = new Set();
const methodNotes = {
  mad: "RLSC — робастный локальный спектральный контраст. Для каждого канала отклонение от медианы фонового кольца нормируется на 1,4826 × MAD; вклад канала ограничивается сверху. Медиана и MAD устойчивы к единичным выбросам в фоне.",
  madshape: "MAD формы сравнивает спектры после деления каждого на сумму модулей выбранных каналов. Это уменьшает влияние общей яркости.",
  brightness: "Модуль разности средней яркости пикселя и средней яркости фона.",
  l1: "LSC — среднее по выбранным каналам абсолютное отклонение спектра пикселя от поканального среднего локального фонового кольца. Это базовый вариант для сравнения с робастным RLSC.",
  shape: "Средняя разность по модулю после нормировки каждого спектра по сумме модулей каналов.",
  alternate: "Поочерёдно берём пиксели из списков MAD и MAD формы, пропуская повторы. Большее значение означает более раннюю позицию в очереди.",
  raster: "Контроль без спектрального анализа. Первыми идут пиксели верхних строк слева направо. Маска показывает начало очереди.",
  random: "Контроль без спектрального анализа. Порядок случайный с фиксированным начальным значением 20261212. Маска показывает начало очереди.",
};
// Поддерживаем один список названий для анализа, слоёв и фильтрации.
for (const option of document.querySelectorAll("#analysis-method option[data-extra]")) {
  const method = option.value, title = option.textContent;
  if (option.dataset.extra === "contrast") localContrasts.add(method);
  resultMethods.push([method, method]);
  const group = document.createElement("optgroup");
  group.label = title;
  for (const [kind, suffix, prefix, path] of [
    ["score", "distance", "Карта", method + "/score.png"],
    ["mask", "mask", "Маска", method + "/anomalies.png"],
    ["filtered", "filtered", "После фильтров", "filtered/anomalies.png"],
  ]) {
    const value = method + "_" + suffix;
    derived[value] = path;
    const layer = new Option(prefix + " · " + title, value);
    layer.id = "result-" + method + "-" + kind;
    layer.disabled = true;
    group.appendChild(layer);
  }
  byId("result-view").appendChild(group);
  const mask = new Option(title, method);
  mask.id = "mask-option-" + method;
  mask.disabled = true;
  byId("mask-method").appendChild(mask);
}
function usesWindow(method, reference) {
  return localContrasts.has(method) || method === "local_rx" || (method === "sam" && reference === "local");
}
let active, generation = 0, selection;
let layerRequest = 0, overlayRequest = 0, spectrumRequest = 0, timer;
let pixelSpectrum = null;
const spatialFields = ["spatial_h", "spatial_v", "spatial_nu", "spatial_gsd"];
let spatialTimer, spatialRevision = 0, spatialEdited = false;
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
  clearTimeout(spatialTimer);
  spatialRevision++;
  active?.worker?.terminate();
  active?.controller.abort();
  active = null;
  layerRequest++;
  overlayRequest++;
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
  updateSpatialInfo();
  byId("spatial-status").textContent = "";
  byId("spatial-status").classList.remove("error");
  byId("analyze").textContent = "Рассчитать";
  byId("analyze").setAttribute("aria-busy", "false");
  byId("layer-name").textContent = "—";
  byId("analysis-status").textContent = "";
  byId("file-info").textContent = "";
  byId("mask-status").textContent = "";
  resetDownlink();
  loadMaskSettings(null);
  showStatus("");
  syncAnalysisControls();
}
function syncAnalysisControls() {
  const method = byId("analysis-method").value;
  const sam = method === "sam", local = usesWindow(method, byId("sam-reference").value);
  const pixel = sam && byId("sam-reference").value === "pixel";
  byId("sam-controls").hidden = !sam;
  byId("local-controls").hidden = !local;
  byId("contrast-bands-controls").hidden = !localContrasts.has(method);
  byId("compute-controls").hidden = !localContrasts.has(method);
  byId("rx-controls").hidden = method !== "local_rx";
  byId("sam-pixel").hidden = !pixel;
  byId("sam-pixel").textContent = active?.spectrumPending ? "Чтение спектра…" : pixelSpectrum
    ? "X " + pixelSpectrum.x + " · Y " + pixelSpectrum.y : "Выберите пиксель на снимке";
  byId("analyze").disabled = !active?.visible || active.analyzing || active.filtering || active.spatialPending || (pixel && (!pixelSpectrum || active.spectrumPending));
  byId("method-note").textContent = methodNotes[method] ?? (method === "local_rx"
    ? "RX сравнивает пиксель с фоном в квадратном окне, исключая центральную зону. У границ окно обрезается. PCA сохраняет компоненты с наибольшей дисперсией. Ковариация регуляризуется с коэффициентом 0,01. Все каналы требуют больше времени."
    : sam ? "SAM сравнивает форму спектров. Угол дан в радианах. Больший угол означает большее отличие от эталона. Маска выделяет отличающиеся спектры. Нулевые спектры исключаются. Координаты эталона отсчитываются от нуля."
    : "Махаланобис оценивает отклонение от фона всего снимка по численным отсчётам активного куба.");
  if (localContrasts.has(method)) byId("method-note").textContent +=
    " Фон берётся между двумя квадратами. На границах используется симметричное продолжение. Расчёт распараллелен на CPU; при доступной NVIDIA/CuPy для крупных карт автоматически используется GPU.";
  if (active?.spatial) byId("method-note").textContent += " Активный GSD: " +
    formatSpatial(active.spatial.target_gsd_m) + " м/пикс. Стороны окон в метрах равны числу пикселей × GSD. Проверьте размер фона и зоны исключения.";
  syncMaskControls();
}
function layerMethod(layer) {
  return resultMethods.find(([, method]) => layer.startsWith(method + "_"))?.[1] ?? "global_rx";
}
function analysisForLayer(layer) {
  if (layer === "ground_truth") return active?.analysis?.ground_truth?.image ? active.analysis : null;
  const method = layerMethod(layer);
  return layer === "mean" ? active.analysis : active.analyses?.[method];
}
function syncResults() {
  byId("result-ground-truth").disabled = !active?.analysis?.ground_truth?.image;
  for (const [prefix, method] of resultMethods) {
    byId("result-" + prefix + "-score").disabled = byId("result-" + prefix + "-mask").disabled = !active?.analyses?.[method];
    byId("result-" + prefix + "-filtered").disabled = !active?.analyses?.[method]?.filtered;
    byId("mask-option-" + prefix).disabled = !active?.analyses?.[method];
  }
  if (!active?.analyses?.[byId("mask-method").value]) byId("mask-method").value = Object.keys(active?.analyses ?? {})[0] || "";
  syncMaskControls();
}
function maskLayer(method, filtered) {
  return method === "global_rx" ? (filtered ? "filtered" : "mask") : method + (filtered ? "_filtered" : "_mask");
}
function syncMaskControls() {
  const method = byId("mask-method").value;
  const output = active?.analyses?.[method];
  const busy = active?.filtering || active?.analyzing || active?.spatialPending;
  byId("mask-controls").disabled = !output || busy;
  byId("geometry-filters").disabled = !output || busy || !byId("geometry-enabled").checked;
  byId("closing-radius").disabled = !output || busy || !byId("closing-enabled").checked;
  byId("apply-mask").disabled = byId("reset-mask").disabled = byId("show-raw-mask").disabled = !output || busy;
  byId("show-filtered-mask").disabled = !output?.filtered || busy;
  byId("show-raw-mask").setAttribute("aria-pressed", String(!!output && selectedLayer === maskLayer(method, false)));
  byId("show-filtered-mask").setAttribute("aria-pressed", String(!!output?.filtered && selectedLayer === maskLayer(method, true)));
  syncSpatialControls();
}
function loadMaskSettings(output) {
  const config = output?.filtered?.parameters;
  const percentile = output?.filtered?.threshold?.percentile ?? output?.parameters?.percentile ?? 98;
  byId("anomaly").value = byId("anomaly-slider").value = percentile;
  byId("closing-enabled").checked = !!config?.closing_radius;
  byId("closing-radius").value = config?.closing_radius || 1;
  byId("geometry-enabled").checked = !!config?.geometry;
  byId("filter-min-area").value = config?.min_area ?? 5;
  byId("filter-max-area").value = config ? config.max_area || "" : 1000;
  byId("filter-max-length").value = config?.max_length || "";
  byId("filter-elongation").value = config ? config.max_elongation || "" : 10;
  byId("filter-extent").value = (config?.min_extent ?? 0) * 100;
  byId("filter-connectivity").value = config?.connectivity || 8;
  const summary = output?.filtered?.summary;
  byId("mask-status").classList.remove("error");
  byId("mask-status").textContent = summary ? "Пикселей: " + summary.raw_pixels.toLocaleString("ru-RU") + " → " + summary.pixels.toLocaleString("ru-RU") +
    " · областей: " + summary.components_before.toLocaleString("ru-RU") + " → " + summary.components_after.toLocaleString("ru-RU") : "";
  syncMaskControls();
}
function resetDownlink() {
  byId("downlink-controls").disabled = true;
  byId("downlink-export").disabled = true;
  byId("downlink-download").hidden = true;
  byId("downlink-summary").hidden = true;
  byId("downlink-status").textContent = "";
  byId("downlink-context").textContent = "Сначала выполните анализ и сформируйте маску кандидатов.";
  if (active) active.downlinkDirty = false;
}
function syncDownlinkControls() {
  const method = byId("mask-method").value;
  const output = active?.analyses?.[method];
  const busy = !active || active.analyzing || active.filtering || active.spatialPending;
  const ready = !!output && !!active?.visible && !busy && !active.downlinkDirty;
  byId("downlink-controls").disabled = !ready;
  byId("downlink-export").disabled = !ready;
  byId("downlink-context").textContent = ready
    ? "Источник: " + method + (output.filtered ? " · используется маска после фильтрации" : " · используется пороговая маска") +
      ". Передаются только пиксели маски, локальный фон и служебные данные."
    : "Сначала выполните анализ и сформируйте маску кандидатов.";
}
function invalidateDownlink(message, stale = true) {
  if (active) active.downlinkDirty = stale;
  byId("downlink-download").hidden = true;
  byId("downlink-summary").hidden = true;
  byId("downlink-status").textContent = message || "Маска изменилась. Сформируйте пакет передачи заново.";
  syncDownlinkControls();
}
function formatBytes(value) {
  if (!Number.isFinite(value)) return "—";
  if (value < 1024) return value + " Б";
  if (value < 1024 ** 2) return (value / 1024).toLocaleString("ru-RU", {maximumFractionDigits:1}) + " КиБ";
  return (value / 1024 ** 2).toLocaleString("ru-RU", {maximumFractionDigits:2}) + " МиБ";
}
function showMask(filtered) {
  const method = byId("mask-method").value;
  if (!active?.analyses?.[method] || (filtered && !active.analyses[method].filtered)) return;
  selectedLayer = maskLayer(method, filtered);
  render();
}
function selectMaskMode(filters) {
  byId("mask-threshold-pane").hidden = filters;
  byId("mask-filters-pane").hidden = !filters;
  byId("threshold-note").hidden = filters;
  byId("mask-filter-info").hidden = !filters;
  byId("mask-mode-threshold").setAttribute("aria-pressed", String(!filters));
  byId("mask-mode-filters").setAttribute("aria-pressed", String(filters));
  for (const info of document.querySelectorAll("details.info[open]")) info.open = false;
}
function maskSettingsChanged() {
  syncMaskControls();
  byId("mask-status").classList.remove("error");
  byId("mask-status").textContent = "Параметры изменены. Обновите маску.";
  invalidateDownlink("Параметры маски изменены. Сначала обновите маску, затем сформируйте пакет.");
}
async function applyMask(showOriginal = false) {
  const current = active, method = byId("mask-method").value;
  const output = current?.analyses?.[method];
  if (!output || current.filtering || current.analyzing || current.spatialPending) return;
  const feedback = byId("mask-status");
  try {
    const percentile = byId("anomaly").valueAsNumber;
    if (!Number.isFinite(percentile) || !(percentile > 0 && percentile < 100)) throw Error("Процентиль маски должен быть между 0 и 100.");
    const config = {closing_radius:0, geometry:byId("geometry-enabled").checked ? 1 : 0,
      min_area:1, max_area:0, max_length:0, max_elongation:0, min_extent:0, connectivity:8};
    if (byId("closing-enabled").checked) {
      config.closing_radius = byId("closing-radius").valueAsNumber;
      if (!Number.isInteger(config.closing_radius) || config.closing_radius < 1 || config.closing_radius > 12)
        throw Error("Радиус замыкания должен быть целым числом от 1 до 12.");
    }
    if (config.geometry) {
      const optional = id => byId(id).value === "" ? 0 : byId(id).valueAsNumber;
      config.min_area = byId("filter-min-area").valueAsNumber;
      config.max_area = optional("filter-max-area");
      config.max_length = optional("filter-max-length");
      config.max_elongation = optional("filter-elongation");
      config.min_extent = byId("filter-extent").valueAsNumber / 100;
      config.connectivity = byId("filter-connectivity").valueAsNumber || Number(byId("filter-connectivity").value);
      if (!Number.isSafeInteger(config.min_area) || config.min_area < 1 ||
          !Number.isSafeInteger(config.max_area) || config.max_area < 0 ||
          (config.max_area && config.max_area < config.min_area)) throw Error("Проверьте минимальную и максимальную площадь.");
      if (!Number.isSafeInteger(config.max_length) || config.max_length < 0) throw Error("Проверьте ограничение длины.");
      if (!Number.isFinite(config.max_elongation) || (config.max_elongation !== 0 && config.max_elongation < 1)) throw Error("Вытянутость должна быть не меньше 1.");
      if (!Number.isFinite(config.min_extent) || config.min_extent < 0 || config.min_extent > 1) throw Error("Заполненность должна быть от 0 до 100%.");
    }
    const params = new URLSearchParams(config);
    params.set("percentile", percentile);
    params.set("result", output.base.split("/")[2]);
    current.filtering = true;
    byId("apply-mask").setAttribute("aria-busy", "true");
    syncAnalysisControls();
    feedback.classList.remove("error");
    feedback.textContent = "Обработка маски…";
    const result = await requestJson("/filter-mask?" + params, {method:"POST", headers:{"X-RWW-Client":"web"}, signal:current.controller.signal});
    if (active !== current || current.analyses[method] !== output) return;
    output.filtered = result;
    invalidateDownlink("Маска обновлена. Сформируйте новый пакет передачи.", false);
    syncResults();
    if (byId("mask-method").value === method) {
      loadMaskSettings(output);
      showMask(!showOriginal && !!(result.parameters.geometry || result.parameters.closing_radius));
    }
  } catch (error) {
    if (active === current) {
      feedback.textContent = error.message;
      feedback.classList.add("error");
    }
  } finally {
    if (active === current) {
      current.filtering = false;
      byId("apply-mask").setAttribute("aria-busy", "false");
      syncAnalysisControls();
      syncDownlinkControls();
    }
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
  active.backgroundLabel = label;
  viewport.setImage(drawable, !active.visible, active.overlayImage || null);
  active.visible = true;
  byId("save-png").disabled = false;
  syncAnalysisControls();
  byId("analysis-controls").disabled = false;
  byId("layer-name").textContent = label + (active.overlayLabel ? " · " + active.overlayLabel : "");
  byId("layer-name").title = byId("layer-name").textContent;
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
  syncMaskControls();
}
function render() {
  if (!active) return;
  syncControls();
  try {
    const filtered = selectedLayer.endsWith("filtered");
    const isMask = selectedLayer === "mask" || selectedLayer.endsWith("_mask") || filtered;
    if (isMask) {
      const current = active, output = analysisForLayer(selectedLayer);
      if (!output || (filtered && !output.filtered)) return;
      const id = ++overlayRequest, image = new Image();
      const folder = output.method === "global_rx" ? "mahalanobis" : output.method;
      const path = filtered ? output.filtered.overlay : output.filtered?.raw_overlay || output.layers?.mask_layer || folder + "/mask.png";
      const label = (filtered ? "После фильтров · " : "Маска · ") + output.label;
      image.onload = () => {
        if (active !== current || overlayRequest !== id) return;
        try {
          viewport.setOverlay(image);
          current.overlayImage = image;
          current.overlayLabel = label;
          byId("layer-name").textContent = current.backgroundLabel + " · " + label;
          byId("layer-name").title = byId("layer-name").textContent;
          showStatus("");
        } catch (error) { showStatus(error.message, true); }
      };
      image.onerror = () => { if (overlayRequest === id) showStatus("Маска недоступна. Обновите её.", true); };
      image.src = output.base + path;
      byId("download").href = output.base + "archive.zip";
      return;
    }
    const id = ++layerRequest;
    overlayRequest++;
    if (active.overlayImage) viewport.setOverlay(null);
    active.overlayImage = active.overlayLabel = null;
    if (Object.hasOwn(derived, selectedLayer)) {
      const output = analysisForLayer(selectedLayer);
      if (!output) return;
      const image = new Image();
      const label = selectedLayer === "ground_truth" ? "Эталонная разметка" :
        selectedLayer === "mean" ? "Среднее изображение" : output.label;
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
      message.file = current.previewFile || current.file;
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
    let meta, previewFile = null;
    if (/\.mat$/i.test(file.name)) {
      const response = await fetch("/mat-preview?" + params, {
        method:"POST", headers:{"X-RWW-Client":"web"}, body:file
      });
      if (!response.ok) {
        let payload = {};
        try { payload = await response.json(); } catch {}
        throw new Error(payload.error || "Не удалось прочитать MATLAB MAT-файл.");
      }
      meta = JSON.parse(response.headers.get("X-MAT-Meta") || "{}");
      previewFile = await response.blob();
      if (!meta.x || !meta.y || !meta.k || previewFile.size !== meta.x * meta.y * meta.k * 4)
        throw new Error("Сервер вернул неполный гиперспектральный куб MAT.");
      params.set("format", "mat");
      params.set("mat_variable", meta.variable);
      params.set("mat_axis_order", meta.axis_order);
    } else {
      params.set("view", "reference");
      const bytes = new Uint8Array(await file.slice(0, 32).arrayBuffer());
      const prefix = Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
      meta = await requestJson("/validate?" + params + "&size=" + file.size + "&prefix=" + prefix);
      params.set("format", "rww");
    }
    if (version !== generation) return;
    active = { file, previewFile, basePreviewFile:previewFile, meta, originalMeta:meta, params,
      analyses:{}, controller:new AbortController(), analyzing:false, visible:false };
    const compute = meta.compute || {};
    byId("compute-gpu-option").disabled = !compute.gpu_available;
    byId("compute-backend").value = "auto";
    byId("compute-info").textContent = compute.gpu_available
      ? "NVIDIA " + compute.gpu_name + " · свободно " + compute.gpu_memory_free_mb + " из " + compute.gpu_memory_total_mb + " МиБ VRAM. Авто выберет GPU для крупных карт."
      : "GPU пока недоступна для вычислений. Многопоточный CPU работает." +
        (compute.gpu_error ? " Диагностика: " + compute.gpu_error : " Проверьте установку CuPy и CUDA по README.");
    updateSpatialInfo();
    if (spatialEdited) refreshSpatialDraft();
    syncResults();
    const formatLabel = meta.input_format === "mat" ? "MAT · переменная " + meta.variable : meta.bits_per_sample + " бит на отсчёт";
    const groundTruthLabel = meta.ground_truth_available ? " · Ground Truth: " + meta.ground_truth_variable : "";
    byId("file-info").textContent = formatLabel + " · " +
      meta.x + " × " + meta.y + " пикс. · Каналов: " + meta.k + " · " +
      (file.size / 1024 ** 2).toLocaleString("ru-RU", { maximumFractionDigits: 1 }) + " МиБ" + groundTruthLabel;
    byId("layers").disabled = byId("layers").hidden = false;
    byId("contrast-controls").disabled = false;
    byId("image-empty").hidden = true;
    byId("analysis-status").textContent = "";
    byId("geometry-info").textContent = meta.x + " × " + meta.y + " пикс. · " + meta.k + " каналов · " +
      (meta.input_format === "mat" ? "MATLAB MAT · " : "") + meta.bits_per_sample + " бит на отсчёт";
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
function formatSpatial(number) {
  return Number.isFinite(number) ? number.toLocaleString("ru-RU", {maximumSignificantDigits: 7}) : "—";
}
function draftValues() {
  return spatialFields.map(id => byId(id).valueAsNumber);
}
function draftKey(values) {
  return values.every(v => Number.isFinite(v) && v > 0) ? values.join("|") : null;
}
function appliedKey(current) {
  return current?.spatial ? spatialFields.map(id => Number(current.params.get(id))).join("|") : null;
}
function syncSpatialControls() {
  const busy = active?.analyzing || active?.filtering || active?.spatialPending;
  const key = draftKey(draftValues());
  const ready = !!active?.draft?.plan && active.draft.key === key;
  const same = !!active?.spatial && key === appliedKey(active);
  byId("spatial-inputs").disabled = !active || !!busy;
  byId("spatial-apply").disabled = !active?.visible || !!busy || !ready || same;
  byId("spatial-apply").textContent = active?.spatialPending ? "Усреднение…" : same ? "Применено" : "Укрупнить";
  byId("spatial-apply").setAttribute("aria-busy", String(!!active?.spatialPending));
  byId("spatial-reset").disabled = !active?.spatial || !!busy;
  byId("spatial-download").disabled = !active?.spatial || !!busy;
  byId("spatial-to-analysis").disabled = !active?.visible || !!busy;
  byId("spatial-undo-draft").hidden = !active?.spatial || same || !!busy;
  byId("spatial-mask-note").textContent = active?.spatial
    ? "Площадь пикселя: " + formatSpatial(active.spatial.pixel_area_m2) +
      " м². Площади в пикселях умножаются на эту величину, длины — на GSD. Проверьте фильтры для нового масштаба."
    : "Площади и длины заданы в пикселях активного куба.";
  syncPhysicalScale();
  syncPanelContext();
}
function syncPanelContext() {
  const ready = !!active?.visible;
  const raw = selectedLayer === "channel" || selectedLayer === "rgb";
  const methods = Object.keys(active?.analyses || {});
  const output = active?.analyses?.[byId("mask-method").value];
  byId("view-to-contrast").disabled = !ready || !raw;
  byId("contrast-reset").disabled = !ready || !raw;
  byId("analysis-to-mask").disabled = !methods.length || !!(active?.analyzing || active?.filtering || active?.spatialPending);
  byId("contrast-context").textContent = !ready ? "Откройте изображение."
    : !raw ? "Контраст карты или маски фиксирован. Выберите канал или RGB во вкладке «Вид»."
    : selectedLayer === "rgb" ? "RGB · процентили применяются отдельно к каждой компоненте."
    : "Спектральный канал · настройки меняют только отображение.";
  byId("analysis-context").textContent = !ready ? "Откройте гиперспектральный файл для анализа."
    : methods.length ? "Готовых карт: " + methods.length + ". Порог и фильтры настраиваются без повторного анализа."
    : "Выберите метод и рассчитайте карту активного куба.";
  byId("mask-context").textContent = !output ? "Сначала рассчитайте карту во вкладке «Анализ»."
    : "Порог и фильтры применяются к готовой карте, без повторного спектрального расчёта.";
}
function syncPhysicalScale() {
  const g = active?.spatial?.target_gsd_m, f = formatSpatial;
  const windowNote = byId("spatial-window-scale"), areaNote = byId("spatial-area-scale");
  windowNote.hidden = areaNote.hidden = !g;
  if (!g) return;
  const inner = byId("inner-window").valueAsNumber, outer = byId("outer-window").valueAsNumber;
  windowNote.textContent = "Фон: " + f(outer*g) + " × " + f(outer*g) + " м; исключение: " + f(inner*g) + " × " + f(inner*g) + " м.";
  const min = byId("filter-min-area").valueAsNumber, max = byId("filter-max-area").valueAsNumber;
  areaNote.textContent = "Площадь: от " + f(min*g*g) + " м²" + (max > 0 ? " до " + f(max*g*g) + " м²" : " (без верхней границы)") + ".";
}
function updateSpatialInfo() {
  const meta = active?.originalMeta, applied = active?.spatial, draft = active?.draft, plan = draft?.plan;
  const f = formatSpatial, shape = values => values.map(f).join(" × ");
  const put = (id, value) => { byId("spatial-" + id).textContent = value; };
  byId("spatial-active").setAttribute("data-mode", applied ? "coarse" : "original");
  put("active-mode", applied ? "Укрупнённый · " + f(applied.target_gsd_m) + " м/пикс."
    : meta ? (meta.input_format === "mat" ? "Исходный MAT" : "Исходный RWW") : "Файл не открыт");
  put("active-shape", meta ? "Y × X × K: " + shape(applied?.result_shape_yxk || [meta.y,meta.x,meta.k]) + (applied ? " · float32" : " · RAW" + meta.bits_per_sample) : "—");
  const values = draftValues(), valid = v => Number.isFinite(v) && v > 0;
  const gx = meta && valid(values[0]) ? 0.38 * (values[0]/1000) : NaN;
  const gy = meta && valid(values[1]) && valid(values[2]) ? values[1]/values[2] : NaN;
  put("source-x", "X " + f(gx) + " м");
  put("source-y", "Y " + f(gy) + " м");
  const lower = Math.max(gx,gy), upper = meta ? Math.min(meta.x*gx,meta.y*gy) : NaN;
  put("limits", Number.isFinite(lower) && Number.isFinite(upper)
    ? lower <= upper ? "Допустимый GSD: " + f(lower) + "–" + f(upper) + " м."
      : "Для этой геометрии нет допустимого целевого GSD."
    : "Введите параметры съёмки для оценки диапазона.");
  const [ny,nx,nk] = plan?.result_shape_yxk || [];
  const count = meta ? meta.x*meta.y : NaN, ncount = ny*nx;
  for (const [id,value] of Object.entries({gx,gy,tx:plan?.target_gsd_m,ty:plan?.target_gsd_m,
    x:meta?.x,y:meta?.y,k:meta?.k,nx,ny,nk,count,ncount,area:gx*gy,narea:plan?.pixel_area_m2}))
    put("compare-"+id,f(value));
  byId("spatial-metrics").hidden = !plan;
  put("factors",plan ? f(plan.factors.x) + "× / " + f(plan.factors.y) + "×" : "—");
  put("reduction",plan ? f(count/ncount) + "×" : "—");
  put("memory",plan ? f(ncount*nk*4/1024**2) + " МиБ" : "—");
  put("retained",plan ? f(plan.retained_fraction*100) + "%" : "—");
  byId("spatial-coverage").value = plan?.retained_fraction ?? 0;
  put("crop",plan ? "Обрезано справа / снизу: " + f(plan.cropped_m.x) + " / " + f(plan.cropped_m.y) + " м." : "");
  const same = !!applied && draftKey(values) === appliedKey(active);
  const state = draft?.error ? "error" : draft?.pending ? "pending" : plan ? (same ? "applied" : "draft") : "empty";
  put("preview-state", {error:"Ошибка",pending:"Расчёт…",applied:"Применено",draft:"Предварительно",empty:"Нет расчёта"}[state]);
  byId("spatial-preview-state").setAttribute("data-state",state);
  const info = byId("spatial-info");
  info.classList.toggle("error", !!draft?.error);
  info.textContent = !meta ? "Откройте RWW-файл." : draft?.error || (draft?.pending ? "Проверка геометрии без загрузки снимка." :
    !plan ? "Заполните все четыре поля положительными числами." :
    same ? "Просмотр и анализ используют эту сетку." :
    ncount < 2 ? "Останется один пиксель: RX и локальный фон недоступны." :
    "Предварительная оценка. Активный куб не изменён.");
  for (const [i,id] of spatialFields.entries()) {
    const field = byId(id);
    const invalid = spatialEdited && field.value !== "" && !valid(values[i]);
    field.setAttribute("aria-invalid", String(invalid || (id === "spatial_gsd" && !!draft?.error)));
  }
}
function refreshSpatialDraft(delay = 0) {
  clearTimeout(spatialTimer);
  const current = active, revision = ++spatialRevision;
  if (!current) return;
  const values = draftValues(), key = draftKey(values);
  if (key && current.draft?.key === key && current.draft.plan) return;
  current.draft = null;
  byId("spatial-status").textContent = "";
  byId("spatial-status").classList.remove("error");
  if (key && key === appliedKey(current)) current.draft = {key,plan:current.spatial};
  else if (key) current.draft = {key,pending:true};
  updateSpatialInfo();
  syncSpatialControls();
  if (!current.draft?.pending) return;
  const run = async () => {
    const meta = current.originalMeta;
    const params = new URLSearchParams({x:meta.x,y:meta.y,k:meta.k});
    spatialFields.forEach((id,i) => params.set(id,values[i]));
    try {
      const plan = await requestJson("/spatial-plan?" + params, {signal:current.controller.signal});
      if (active !== current || revision !== spatialRevision) return;
      current.draft = {key,plan};
    } catch (error) {
      if (active !== current || revision !== spatialRevision) return;
      current.draft = {key,error:error.message};
    }
    updateSpatialInfo();
    syncSpatialControls();
  };
  if (delay) spatialTimer = setTimeout(run,delay);
  else return run();
}
for (const id of spatialFields) {
  byId(id).oninput = () => { spatialEdited = true; refreshSpatialDraft(180); };
  byId(id).onchange = () => { spatialEdited = true; return refreshSpatialDraft(); };
}
byId("spatial-form").onsubmit = event => { event.preventDefault(); return applySpatial(); };
byId("spatial-undo-draft").onclick = () => {
  if (!active?.spatial) return;
  spatialFields.forEach(id => { byId(id).value = active.params.get(id); });
  return refreshSpatialDraft();
};
byId("spatial-to-analysis").onclick = () => { selectToolsTab("analysis-settings"); showTools(true); };
function switchSpatial(current, params, plan, blob) {
  const originalMeta = current.originalMeta;
  const draft = current.draft;
  const meta = plan ? {...originalMeta, y:plan.result_shape_yxk[0], x:plan.result_shape_yxk[1], floatCube:true} : originalMeta;
  const layer = selectedLayer === "channel" ? "channel" : "rgb";
  const fileInfo = byId("file-info").textContent.split(" · GSD ")[0];
  reset();
  const basePreviewFile = current.basePreviewFile || null;
  active = {file:current.file, originalMeta, meta, params, spatial:plan,
    previewFile:plan ? blob : basePreviewFile, basePreviewFile,
    draft:plan ? {key:spatialFields.map(id => Number(params.get(id))).join("|"),plan} : draft,
    analyses:{}, controller:new AbortController(), analyzing:false, visible:false};
  selectedLayer = layer;
  byId("file-info").textContent = fileInfo + (plan
    ? " · GSD " + formatSpatial(plan.target_gsd_m) + " м · " + meta.x + " × " + meta.y + " пикс. (float32)" : "");
  byId("geometry-info").textContent = originalMeta.x + " × " + originalMeta.y + " пикс. · " + originalMeta.k +
    " каналов · " + originalMeta.bits_per_sample + " бит на отсчёт (исходный файл)";
  byId("layers").disabled = byId("layers").hidden = false;
  byId("contrast-controls").disabled = false;
  byId("image-empty").hidden = true;
  updateSpatialInfo();
  if (!plan && draft?.pending) refreshSpatialDraft();
  syncResults();
  render();
}
async function applySpatial() {
  const current = active;
  if (!current?.visible || current.analyzing || current.filtering || current.spatialPending) return;
  const feedback = byId("spatial-status");
  try {
    const params = new URLSearchParams(current.params);
    for (const id of spatialFields) {
      const value = byId(id).valueAsNumber;
      if (!Number.isFinite(value) || value <= 0) throw Error("Введите положительные H, V, ν и GSD спутника.");
      params.set(id, value);
    }
    if (!current.draft?.plan || current.draft.key !== draftKey(draftValues())) throw Error("Сначала проверьте параметры GSD.");
    if (current.draft.key === appliedKey(current)) return;
    current.spatialPending = true;
    syncAnalysisControls();
    feedback.classList.remove("error");
    feedback.textContent = "Усреднение исходного куба…";
    const response = await fetch("/spatial?" + params, {method:"POST",
      headers:{"X-RWW-Client":"web"}, body:current.file, signal:current.controller.signal});
    if (!response.ok) throw Error((await response.json()).error || "Ошибка укрупнения");
    const plan = JSON.parse(response.headers.get("X-RWW-Spatial"));
    const blob = await response.blob();
    if (active !== current) return;
    if (!plan || blob.size !== plan.result_shape_yxk.reduce((a,b) => a*b, 4))
      throw Error("Сервер вернул неполный вещественный куб.");
    switchSpatial(current, params, plan, blob);
    feedback.textContent = "Укрупнение применено. Карты и маски сброшены; запустите анализ отдельно.";
  } catch (error) {
    if (active === current) {
      feedback.textContent = error.message;
      feedback.classList.add("error");
    }
  } finally {
    if (active === current) {
      current.spatialPending = false;
      syncAnalysisControls();
    }
  }
}
function restoreSpatial() {
  const current = active;
  if (!current?.spatial || current.analyzing || current.filtering || current.spatialPending) return;
  const params = new URLSearchParams(current.params);
  for (const id of spatialFields) params.delete(id);
  switchSpatial(current, params, null, null);
  byId("spatial-status").textContent = "Исходный куб восстановлен. Для него запустите новый анализ.";
}
byId("spatial-apply").onclick = event => { event?.preventDefault(); return applySpatial(); };
byId("spatial-reset").onclick = restoreSpatial;
byId("spatial-download").onclick = () => {
  if (!active?.spatial) return;
  const blob = new Blob([JSON.stringify(active.spatial, null, 2)], {type:"application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "spatial.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};

function selectFile(file) {
  const version = ++generation;
  reset();
  openFile(file, file.name, version);
}
async function analyze() {
  const current = active;
  if (!current?.visible || current.analyzing || current.filtering || current.spatialPending) return;
  const feedback = byId("analysis-status");
  try {
    const params = new URLSearchParams(current.params);
    const { lower, upper } = visualSettings();
    params.set("lower", lower);
    params.set("upper", upper);
    params.delete("anomaly");
    const method = byId("analysis-method").value;
    const reference = byId("sam-reference").value;
    params.set("method", method);
    params.set("reference", reference);
    if (localContrasts.has(method)) {
      params.set("bands", byId("contrast-bands").value);
      params.set("backend", byId("compute-backend").value);
    }
    if (usesWindow(method, reference)) {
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
    syncMaskControls();
    syncDownlinkControls();
    byId("analyze").textContent = "Выполняется расчёт…";
    byId("analyze").setAttribute("aria-busy", "true");
    feedback.classList.remove("error");
    feedback.textContent = "Идёт расчёт. Изображение доступно для просмотра.";
    const output = await requestJson("/analyze?" + params, { method: "POST",
      headers: { "X-RWW-Client": "web" }, body: current.file, signal: current.controller.signal });
    if (current !== active) return;
    current.analysis = output;
    current.analyses[method] = output;
    byId("mask-method").value = method;
    loadMaskSettings(output);
    invalidateDownlink("Анализ завершён. Можно сформировать пакет передачи.", false);
    if (output.retained) for (const [name, result] of Object.entries(current.analyses)) {
      if (!output.retained.includes(result.base.split("/")[2])) delete current.analyses[name];
    }
    syncResults();
    byId("result-tools").hidden = false;
    byId("download").hidden = false;
    byId("download").href = output.base + "archive.zip";
    byId("analyze").textContent = "Пересчитать";
    const elapsed = output.parameters?.algorithm_seconds;
    const backend = output.parameters?.compute_backend;
    feedback.textContent = Number.isFinite(elapsed)
      ? "Карта рассчитана за " + elapsed.toLocaleString("ru-RU", {maximumFractionDigits:2}) + " с" +
        (backend ? " · " + (backend === "gpu" ? "GPU" : "CPU · " + output.parameters.workers + " потока") : "") + "."
      : "Карта значений рассчитана.";

    selectedLayer = method === "global_rx" ? "distance" : method + "_distance";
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
      syncDownlinkControls();
    }
  }
}
byId("browse").onclick = byId("panel-browse").onclick = byId("file-browse").onclick = () => source.click();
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
byId("contrast-preset").onclick = () => {
  byId("contrast-bands").value = "12";
  byId("inner-window").value = "3";
  byId("outer-window").value = "11";
  syncPhysicalScale();
};
byId("analysis-method").onchange = byId("sam-reference").onchange = syncAnalysisControls;
for (const id of ["inner-window","outer-window","filter-min-area","filter-max-area"]) byId(id).oninput = syncPhysicalScale;
byId("mode-channel").onclick = () => { selectedLayer = "channel"; render(); };
byId("mode-rgb").onclick = () => { selectedLayer = "rgb"; render(); };
byId("result-view").onchange = e => {
  if (e.target.value) {
    selectedLayer = e.target.value;
    if (selectedLayer !== "mean" && selectedLayer !== "ground_truth") {
      byId("mask-method").value = layerMethod(selectedLayer);
      loadMaskSettings(analysisForLayer(selectedLayer));
      invalidateDownlink("Выбран другой результат. Сформируйте пакет для этой маски.", false);
    }
    render();
  }
};
byId("mask-method").onchange = () => {
  const output = active?.analyses?.[byId("mask-method").value];
  loadMaskSettings(output);
  showMask(!!output?.filtered);
  invalidateDownlink("Выбран другой метод. Сформируйте пакет для выбранной маски.", false);
};
byId("downlink-margin").onchange = () => invalidateDownlink("Ширина фонового кольца изменена. Сформируйте пакет заново.", false);
byId("downlink-export").onclick = async () => {
  const method = byId("mask-method").value;
  const output = active?.analyses?.[method];
  if (!output || active.analyzing || active.filtering || active.spatialPending) return;
  const feedback = byId("downlink-status");
  byId("downlink-export").disabled = true;
  byId("downlink-export").setAttribute("aria-busy", "true");
  feedback.classList.remove("error");
  feedback.textContent = "Формирование пакета: чтение спектров кандидатов и локального фона…";
  try {
    const key = output.base.split("/")[2];
    const margin = byId("downlink-margin").value;
    const result = await requestJson("/downlink-export?result=" + encodeURIComponent(key) + "&margin=" + encodeURIComponent(margin), {
      method:"POST", headers:{"X-RWW-Client":"web"}, signal:active.controller.signal
    });
    if (!active || active.analyses?.[method] !== output) return;
    byId("downlink-download").href = result.download_url;
    byId("downlink-download").hidden = false;
    byId("downlink-mask-pixels").textContent = result.mask_pixels.toLocaleString("ru-RU");
    byId("downlink-candidates").textContent = result.candidate_count.toLocaleString("ru-RU");
    byId("downlink-samples").textContent = result.spectral_samples.toLocaleString("ru-RU") + " × " + result.spectral_channels;
    byId("downlink-size").textContent = formatBytes(result.package_bytes);
    byId("downlink-reduction").textContent = Number.isFinite(result.reduction_percent)
      ? result.reduction_percent.toLocaleString("ru-RU", {maximumFractionDigits:1}) + "%"
      : "—";
    byId("downlink-summary").hidden = false;
    if (active) active.downlinkDirty = false;
    feedback.textContent = "Пакет сформирован. Он содержит только маску, спектры кандидатов, средний локальный фон и предпросмотр.";
  } catch (error) {
    feedback.textContent = error.message;
    feedback.classList.add("error");
  } finally {
    byId("downlink-export").setAttribute("aria-busy", "false");
    syncDownlinkControls();
  }
};
byId("apply-mask").onclick = () => applyMask();
byId("reset-mask").onclick = () => {
  const percentile = byId("anomaly").value;
  loadMaskSettings(null);
  byId("anomaly").value = byId("anomaly-slider").value = percentile;
  return applyMask(true);
};
byId("mask-mode-threshold").onclick = () => selectMaskMode(false);
byId("mask-mode-filters").onclick = () => selectMaskMode(true);
byId("anomaly").oninput = () => {
  byId("anomaly-slider").value = byId("anomaly").value;
  maskSettingsChanged();
};
byId("anomaly-slider").oninput = () => {
  byId("anomaly").value = byId("anomaly-slider").value;
  maskSettingsChanged();
};
byId("anomaly").onchange = byId("anomaly-slider").onchange = () => applyMask();
byId("anomaly").onkeydown = event => {
  if (event.key === "Enter") { event.preventDefault(); return applyMask(); }
};
byId("show-raw-mask").onclick = () => showMask(false);
byId("show-filtered-mask").onclick = () => showMask(true);
for (const id of ["closing-enabled", "geometry-enabled", "closing-radius", "filter-min-area", "filter-max-area", "filter-max-length", "filter-elongation", "filter-extent", "filter-connectivity"]) {
  byId(id).onchange = () => {
    maskSettingsChanged();
  };
}
byId("stretch").onchange = render;
byId("contrast-reset").onclick = () => {
  if (!active?.visible || !["channel","rgb"].includes(selectedLayer)) return;
  byId("stretch").value = "auto";
  byId("lower").value = 1;
  byId("upper").value = 98;
  byId("black").value = 0;
  byId("white").value = active.originalMeta.packed12 ? 4095 : 255;
  render();
};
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
  const filename = active.file.name.replace(/\.(?:rww|mat)$/i, "") + " - " + byId("layer-name").textContent + ".png";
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
const workspace = byId("workspace"), toolsPanel = byId("tools"), splitter = byId("tools-resize");
const layoutStorage = "rww.tools.layout.v1";
let preferredWidth = null, density = "compact", returnWidth = null, panelColumns = 3, drag = null;
try {
  const saved = JSON.parse(localStorage.getItem(layoutStorage) || "{}");
  if (Number.isFinite(saved.width) && saved.width >= 300 && saved.width <= 720) preferredWidth = saved.width;
  if (saved.density === "comfortable") density = "comfortable";
} catch { /* Хранилище может быть отключено; настройки работают в рамках страницы. */ }
function saveToolsLayout() {
  try { localStorage.setItem(layoutStorage, JSON.stringify({width:preferredWidth,density})); } catch {}
}
function toolsLimits() {
  const screen = window.innerWidth || 1200;
  return {min:300,max:Math.max(300,Math.min(720,screen-340)),
    normal:Math.round(Math.max(330,Math.min(460,screen*0.36)))};
}
function effectiveToolsWidth() {
  const {min,max,normal} = toolsLimits();
  return Math.round(Math.max(min,Math.min(max,preferredWidth ?? normal)));
}
function layoutTools() {
  const width = effectiveToolsWidth(), {min,max} = toolsLimits();
  workspace.style?.setProperty("--tools-width",width+"px");
  const actual = compactTools.matches ? Math.min(440,(window.innerWidth || 375)-12) : width;
  panelColumns = actual >= 390 ? 6 : 3;
  toolsPanel.setAttribute("data-wide",String(panelColumns === 6));
  toolsPanel.setAttribute("data-roomy",String(actual >= 560));
  toolsPanel.setAttribute("data-density",density);
  byId("tools-density").setAttribute("aria-pressed",String(density === "compact"));
  byId("tools-density").textContent = density === "compact" ? "Компактно" : "Обычно";
  byId("tools-expand").setAttribute("aria-pressed",String(width === max));
  byId("tools-expand").textContent = width === max ? "Уже" : "Шире";
  splitter.setAttribute("aria-valuemin",String(min));
  splitter.setAttribute("aria-valuemax",String(max));
  splitter.setAttribute("aria-valuenow",String(width));
  splitter.setAttribute("aria-valuetext",width+" пикселей");
}
function setToolsWidth(width, save=true) {
  const {min,max} = toolsLimits();
  preferredWidth = width == null ? null : Math.round(Math.max(min,Math.min(max,width)));
  layoutTools();
  if (save) saveToolsLayout();
}
byId("tools-density").onclick = () => {
  density = density === "compact" ? "comfortable" : "compact";
  layoutTools();
  saveToolsLayout();
};
byId("tools-expand").onclick = () => {
  if (compactTools.matches) return;
  const {max,normal} = toolsLimits();
  if (effectiveToolsWidth() === max) {
    setToolsWidth(returnWidth == null ? normal : returnWidth);
    returnWidth = null;
  } else {
    returnWidth = effectiveToolsWidth();
    setToolsWidth(max);
  }
};
splitter.onpointerdown = event => {
  if (compactTools.matches || event.button !== 0) return;
  event.preventDefault();
  drag = {id:event.pointerId,x:event.clientX,width:effectiveToolsWidth()};
  splitter.setPointerCapture(event.pointerId);
  workspace.setAttribute("data-resizing","true");
};
splitter.onpointermove = event => {
  if (drag?.id !== event.pointerId) return;
  setToolsWidth(drag.width + drag.x - event.clientX,false);
};
function finishResize(event) {
  if (drag?.id !== event.pointerId) return;
  drag = null;
  workspace.setAttribute("data-resizing","false");
  saveToolsLayout();
}
splitter.onpointerup = splitter.onpointercancel = splitter.onlostpointercapture = finishResize;
splitter.ondblclick = () => { returnWidth = null; setToolsWidth(null); };
splitter.onkeydown = event => {
  const {min,max} = toolsLimits(), step = event.shiftKey ? 60 : 20;
  const width = effectiveToolsWidth();
  const next = {ArrowLeft:width+step,ArrowRight:width-step,Home:min,End:max}[event.key];
  if (next === undefined) return;
  event.preventDefault();
  setToolsWidth(next);
};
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
  toolsPanel.hidden = !open;
  splitter.hidden = !open || compactTools.matches;
  workspace.setAttribute("data-tools-open",String(open));
  byId("tools-toggle").setAttribute("aria-expanded",String(open));
  byId("tools-toggle").setAttribute("aria-label",open ? "Скрыть панель параметров" : "Показать панель параметров");
  if (!open) for (const info of document.querySelectorAll("details.info[open]")) info.open = false;
}
for (const tab of toolsTabs) {
  tab.onclick = () => selectToolsTab(tab.getAttribute("aria-controls"));
  tab.onkeydown = event => {
    const current = toolsTabs.indexOf(tab);
    let next;
    if (event.key === "ArrowRight") next = (current + 1) % toolsTabs.length;
    else if (event.key === "ArrowLeft") next = (current - 1 + toolsTabs.length) % toolsTabs.length;
    else if (event.key === "ArrowDown" && current + panelColumns < toolsTabs.length) next = current + panelColumns;
    else if (event.key === "ArrowUp" && current >= panelColumns) next = current - panelColumns;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = toolsTabs.length - 1;
    else return;
    event.preventDefault();
    toolsTabs[next].click();
    toolsTabs[next].focus({ preventScroll: true });
  };
}
for (const button of document.querySelectorAll("[data-tools-target]")) {
  button.onclick = () => {
    const target = button.getAttribute("data-tools-target");
    showTools(true);
    selectToolsTab(target);
    toolsTabs.find(tab => tab.getAttribute("aria-controls") === target)?.focus({preventScroll:true});
  };
}
byId("tools-toggle").onclick = () => showTools(toolsPanel.hidden);
byId("tools-close").onclick = () => {
  showTools(false);
  byId("tools-toggle").focus({ preventScroll: true });
};
document.addEventListener("keydown", event => {
  if (event.ctrlKey && event.altKey && event.code === "KeyP") {
    event.preventDefault();
    showTools(toolsPanel.hidden);
    return;
  }
  if (event.key === "Escape" && compactTools.matches && !toolsPanel.hidden && !event.defaultPrevented) {
    showTools(false);
    byId("tools-toggle").focus({ preventScroll: true });
  }
});
window.addEventListener("resize",layoutTools);
compactTools.addEventListener("change", () => { layoutTools(); showTools(!compactTools.matches); });
layoutTools();
showTools(!compactTools.matches);
