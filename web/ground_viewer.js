const byId = id => document.getElementById(id);
let packet = null, selectedCandidate = null, selectedCandidateData = null, activeLayer = "quicklook";
const number = value => Number(value).toLocaleString("ru-RU");
const bytes = value => value < 1024 ? value + " Б" : value < 1024 ** 2
  ? (value / 1024).toLocaleString("ru-RU", {maximumFractionDigits:1}) + " КиБ"
  : (value / 1024 ** 2).toLocaleString("ru-RU", {maximumFractionDigits:2}) + " МиБ";

async function jsonRequest(url, options) {
  const response = await fetch(url, options);
  let payload;
  try { payload = await response.json(); }
  catch { throw new Error("Сервер вернул некорректный ответ."); }
  if (!response.ok) throw new Error(payload.error || "Ошибка приёма пакета (HTTP " + response.status + ").");
  return payload;
}

function drawSpectrum(data) {
  const canvas = byId("spectrum-plot"), ctx = canvas.getContext("2d");
  const width = canvas.width, height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  const series = [data.object_mean_spectrum, data.background_mean_spectrum];
  const finite = series.flat().filter(Number.isFinite);
  if (!finite.length) { byId("spectrum-status").textContent = "Нет конечных спектральных значений для построения графика."; return; }
  const low = Math.min(0, ...finite), high = Math.max(...finite), span = Math.max(1e-9, high - low);
  const left = 64, right = width - 24, top = 24, bottom = height - 48;
  const x = index => left + index * (right - left) / Math.max(1, data.wavelengths_nm.length - 1);
  const y = value => bottom - (value - low) / span * (bottom - top);
  ctx.font = "16px system-ui"; ctx.fillStyle = "#60717d"; ctx.strokeStyle = "#e2e8eb"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const value = low + span * i / 4, yy = y(value);
    ctx.beginPath(); ctx.moveTo(left, yy); ctx.lineTo(right, yy); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(value.toLocaleString("ru-RU", {maximumFractionDigits:2}), left - 10, yy + 5);
  }
  const colors = ["#176b83", "#c47732"];
  series.forEach((values, seriesIndex) => {
    ctx.beginPath(); let started = false;
    values.forEach((value, index) => {
      if (!Number.isFinite(value)) { started = false; return; }
      if (!started) { ctx.moveTo(x(index), y(value)); started = true; }
      else ctx.lineTo(x(index), y(value));
    });
    ctx.strokeStyle = colors[seriesIndex]; ctx.lineWidth = 3; ctx.stroke();
  });
  ctx.fillStyle = "#60717d"; ctx.textAlign = "center";
  const first = data.wavelengths_nm[0], last = data.wavelengths_nm.at(-1);
  ctx.fillText("Длина волны (линейная оценка по каналам)", (left + right) / 2, 16);
  ctx.fillText(number(first) + " нм", left, height - 12);
  ctx.fillText(number(last) + " нм", right, height - 12);
  byId("spectrum-status").textContent = "Сплошная линия — средний спектр пикселей кандидата; вторая линия — средний спектр локального фонового кольца.";
}

function positionCandidateBox() {
  const box = byId("selected-box"), image = byId("scene-image"), frame = image.parentElement;
  if (!selectedCandidateData || !image.complete || !image.naturalWidth || !image.naturalHeight) {
    box.hidden = true; return;
  }
  const imageRect = image.getBoundingClientRect(), frameRect = frame.getBoundingClientRect();
  const candidate = selectedCandidateData;
  box.style.left = (imageRect.left - frameRect.left + candidate.x / image.naturalWidth * imageRect.width) + "px";
  box.style.top = (imageRect.top - frameRect.top + candidate.y / image.naturalHeight * imageRect.height) + "px";
  box.style.width = (candidate.width / image.naturalWidth * imageRect.width) + "px";
  box.style.height = (candidate.height / image.naturalHeight * imageRect.height) + "px";
  box.hidden = false;
}

function setLayer(layer) {
  if (!packet) return;
  activeLayer = layer;
  byId("scene-image").src = packet.assets[layer];
  for (const button of document.querySelectorAll("[data-layer]"))
    button.setAttribute("aria-pressed", String(button.dataset.layer === layer));
  byId("scene-caption").textContent = ({
    quicklook:"RGB-предпросмотр, сформированный бортовым сегментом.",
    overlay:"Красным показаны пиксели маски кандидатов.",
    mask:"Бинарная маска: белый — передаваемые пиксели кандидатов, чёрный — фон.",
  })[layer];
  positionCandidateBox();
}

async function selectCandidate(candidate, button) {
  selectedCandidate = candidate.candidate_id;
  selectedCandidateData = candidate;
  positionCandidateBox();
  for (const item of document.querySelectorAll(".candidate")) item.setAttribute("aria-pressed", String(item === button));
  byId("spectrum-heading").textContent = "Кандидат " + candidate.candidate_id + " · средний спектр и фон";
  byId("spectrum-pixel-count").textContent = number(candidate.pixel_count) + " пикс.";
  byId("spectrum-status").textContent = "Загрузка спектральных данных…";
  try {
    const data = await jsonRequest(packet.candidate_spectrum_base + candidate.candidate_id);
    drawSpectrum(data);
    byId("spectrum-pixel-count").textContent = number(candidate.pixel_count) + " пикс. · фон " + number(data.background_pixel_count);
  } catch (error) { byId("spectrum-status").textContent = error.message; }
}

function renderCandidates() {
  const container = byId("candidate-list");
  container.replaceChildren();
  byId("candidate-total").textContent = number(packet.candidates.length);
  if (!packet.candidates.length) {
    const empty = document.createElement("p"); empty.className = "empty";
    empty.textContent = "Маска не содержит кандидатов. В пакет включены сцена и пустая маска.";
    container.appendChild(empty); return;
  }
  packet.candidates.forEach(candidate => {
    const button = document.createElement("button"); button.type = "button"; button.className = "candidate";
    button.setAttribute("aria-pressed", "false");
    const title = document.createElement("strong"); title.textContent = "Кандидат " + candidate.candidate_id;
    const count = document.createElement("span"); count.textContent = number(candidate.pixel_count) + " пикс.";
    const box = document.createElement("span"); box.textContent = "X " + candidate.x + "–" + (candidate.x + candidate.width - 1) + " · Y " + candidate.y + "–" + (candidate.y + candidate.height - 1);
    const score = document.createElement("span"); score.textContent = candidate.score_mean == null ? "" : "Средняя оценка: " + Number(candidate.score_mean).toPrecision(4);
    button.append(title, count, box, score);
    button.onclick = () => selectCandidate(candidate, button);
    container.appendChild(button);
  });
  const first = container.querySelector(".candidate");
  if (first) first.click();
}

function renderPacket(payload, fileBytes) {
  packet = payload;
  const manifest = payload.manifest, scene = manifest.scene;
  byId("ground-workspace").hidden = false;
  byId("scene-size").textContent = number(scene.width) + " × " + number(scene.height);
  byId("channel-count").textContent = number(scene.spectral_channels);
  byId("candidate-count").textContent = number(payload.candidates.length);
  byId("mask-count").textContent = number(manifest.mask.pixels);
  byId("packet-size").textContent = bytes(fileBytes);
  const reduction = manifest.source_file_bytes
    ? 100 * (1 - fileBytes / manifest.source_file_bytes) : null;
  byId("reduction").textContent = Number.isFinite(reduction) ? reduction.toLocaleString("ru-RU", {maximumFractionDigits:1}) + "%" : "—";
  byId("scene-method").textContent = manifest.detection?.label || manifest.detection?.method || "Метод не указан";
  byId("manifest-view").textContent = JSON.stringify(manifest, null, 2);
  setLayer("quicklook");
  renderCandidates();
}

byId("packet-form").onsubmit = async event => {
  event.preventDefault();
  const file = byId("packet-file").files[0];
  if (!file) return;
  if (file.size > 256 * 1024 ** 2) { byId("receive-status").textContent = "ZIP превышает лимит 256 МиБ."; byId("receive-status").classList.add("error"); return; }
  const button = byId("receive-button");
  button.disabled = true;
  byId("receive-status").classList.remove("error");
  byId("receive-status").textContent = "Приём и проверка пакета…";
  try {
    const payload = await jsonRequest("/ground-viewer/open", {
      method:"POST", headers:{"X-RWW-Client":"web"}, body:file
    });
    renderPacket(payload, file.size);
    byId("receive-status").textContent = "Пакет принят и проверен. Просмотр строится только по переданным файлам.";
  } catch (error) {
    byId("receive-status").textContent = error.message;
    byId("receive-status").classList.add("error");
  } finally { button.disabled = false; }
};

byId("scene-image").onload = positionCandidateBox;
window.addEventListener("resize", positionCandidateBox);
for (const button of document.querySelectorAll("[data-layer]")) button.onclick = () => setLayer(button.dataset.layer);
