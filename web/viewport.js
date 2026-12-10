/* Image coordinates are expressed in native pixels; offsets in CSS pixels. */
function createViewport({ onSelect = () => {} } = {}) {
  let selected = null, origin = null, moved = false;
  const get = id => document.getElementById(id);
  const stage = get("stage"), canvas = get("raster"), mini = get("mini");
  const map = get("overview"), extent = get("extent");
  const pointers = new Map();
  let width = 0, height = 0, scale = 1, left = 0, top = 0, fitted = true;
  let baseImage = null, overlay = null;
  let previousWidth = stage.clientWidth, previousHeight = stage.clientHeight;
  const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
  const fitScale = () => Math.min(stage.clientWidth / width, stage.clientHeight / height);
  const center = () => ({ x: stage.clientWidth / 2, y: stage.clientHeight / 2 });
  function local(event, element = stage) {
    const rect = element.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  }
  function offset(position, view, size) {
    return size <= view ? (view - size) / 2 : clamp(position, view - size, 0);
  }
  function paint() {
    if (!width || !height) return;
    const w = stage.clientWidth, h = stage.clientHeight;
    left = offset(left, w, width * scale);
    top = offset(top, h, height * scale);
    canvas.style.transform = 'translate(' + left + 'px,' + top + 'px) scale(' + scale + ')';
    get("zoom").value = +(scale * 100).toFixed(2);
    if (selected) {
      get("pixel-marker").style.left = left + (selected.x + 0.5) * scale + "px";
      get("pixel-marker").style.top = top + (selected.y + 0.5) * scale + "px";
    }
    const sx = clamp(-left / (width * scale), 0, 1);
    const sy = clamp(-top / (height * scale), 0, 1);
    extent.style.left = sx * 100 + "%";
    extent.style.top = sy * 100 + "%";
    extent.style.width = Math.min(1, w / (width * scale)) * 100 + "%";
    extent.style.height = Math.min(1, h / (height * scale)) * 100 + "%";
    get("vertical-position").disabled = height * scale <= h + 1;
    const travel = height * scale - h;
    get("vertical-position").value = travel > 0 ? Math.round(-top / travel * 1000) : 0;
    const first = Math.max(0, Math.floor(-top / scale));
    const last = Math.min(height - 1, Math.ceil((h - top) / scale) - 1);
    get("vertical-range").textContent = "Y " + first + "–" + last;
  }
  function fit() {
    if (!width) return;
    fitted = true;
    scale = fitScale();
    paint();
  }
  function zoomTo(value, before = center(), after = before) {
    if (!width) return;
    const next = clamp(value, Math.min(1, fitScale()) / 4, Math.max(32, fitScale()));
    left = after.x - (before.x - left) * next / scale;
    top = after.y - (before.y - top) * next / scale;
    scale = next;
    fitted = false;
    paint();
  }
  function fitWidth() {
    if (!width) return;
    zoomTo(stage.clientWidth / width);
    top = 0;
    paint();
  }
  get("zoom").onchange = () => {
    const value = get("zoom").valueAsNumber;
    if (Number.isFinite(value) && value > 0) zoomTo(value / 100);
    else paint();
  };
  get("zoom").onkeydown = e => {
    if (e.key === "Enter") { get("zoom").onchange(); stage.focus({ preventScroll: true }); }
    if (e.key === "Escape") { paint(); stage.focus({ preventScroll: true }); }
  };
  get("vertical-position").oninput = e => {
    top = -Number(e.target.value) / 1000 * Math.max(0, height * scale - stage.clientHeight);
    paint();
  };
  function drawLayers() {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, width, height);
    if (baseImage instanceof ImageData) ctx.putImageData(baseImage, 0, 0);
    else ctx.drawImage(baseImage, 0, 0);
    if (overlay) ctx.drawImage(overlay, 0, 0);
  }
  function setOverlay(drawable) {
    if (!baseImage) return;
    if (drawable && (drawable.width !== width || drawable.height !== height))
      throw Error("Размер маски не совпадает с изображением");
    overlay = drawable;
    drawLayers();
    updateOverview();
  }
  function setImage(drawable, reset, mask = null) {
    const changed = width !== drawable.width || height !== drawable.height;
    if (reset || changed) { selected = null; get("pixel-marker").hidden = true; }
    width = drawable.width;
    height = drawable.height;
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    baseImage = drawable;
    overlay = mask;
    drawLayers();
    canvas.hidden = map.hidden = get("vertical-nav").hidden = false;
    get("view-controls").disabled = false;
    get("empty").hidden = true;
    updateOverview();
    previousWidth = stage.clientWidth;
    previousHeight = stage.clientHeight;
    if (reset || changed) { if (height > width * 2) fitWidth(); else fit(); }
    else paint();
  }
  function updateOverview() {
    const ratio = Math.min(Math.min(152, get("viewport-area").clientWidth / 5) / width, Math.min(220, Math.max(1, stage.clientHeight - 24)) / height);
    const miniWidth = Math.max(1, Math.round(width * ratio));
    const miniHeight = Math.max(1, Math.round(height * ratio));
    if (mini.width !== miniWidth) mini.width = miniWidth;
    if (mini.height !== miniHeight) mini.height = miniHeight;
    map.style.width = mini.width + 2 + "px";
    map.style.height = mini.height + 2 + "px";
    mini.getContext("2d").drawImage(canvas, 0, 0, mini.width, mini.height);
  }
  function clear() {
    width = height = 0;
    baseImage = overlay = null;
    selected = null;
    get("pixel-marker").hidden = true;
    pointers.clear();
    map.hidden = canvas.hidden = true;
    get("empty").hidden = false;
    get("zoom").value = "";
    get("view-controls").disabled = true;
    get("vertical-nav").hidden = true;
    get("coords").textContent = "X — · Y —";
  }
  function coordinates(p) {
    const x = Math.floor((p.x - left) / scale), y = Math.floor((p.y - top) / scale);
    get("coords").textContent = x >= 0 && y >= 0 && x < width && y < height ? "X " + x + " · Y " + y : "X — · Y —";
  }
  get("plus").onclick = () => zoomTo(scale * 1.5);
  get("minus").onclick = () => zoomTo(scale / 1.5);
  get("actual").onclick = () => zoomTo(1);
  get("fit").onclick = fit;
  get("fit-width").onclick = fitWidth;
  stage.ondblclick = fit;
  const frame = get("frame"), full = get("fullscreen");
  full.hidden = !document.fullscreenEnabled;
  full.onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await frame.requestFullscreen();
    } catch { full.title = "Полноэкранный режим недоступен"; }
  };
  document.addEventListener("fullscreenchange", () => {
    full.textContent = document.fullscreenElement ? "Свернуть" : "На весь экран";
  });
  stage.addEventListener("wheel", e => {
    if (!width) return;
    e.preventDefault();
    const dy = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? stage.clientHeight : 1);
    zoomTo(scale * Math.exp(-clamp(dy, -350, 350) * 0.0025), local(e));
  }, { passive: false });
  stage.onpointerdown = e => {
    if (!width || e.button !== 0 || pointers.size >= 2) return;
    stage.focus({ preventScroll: true });
    if (pointers.size === 0) { origin = local(e); moved = false; }
    else moved = true;
    stage.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, local(e));
  };
  stage.onpointermove = e => {
    const p = local(e), prev = pointers.get(e.pointerId);
    if (prev) {
      if (origin && Math.hypot(p.x - origin.x, p.y - origin.y) > 4) moved = true;
      pointers.delete(e.pointerId);
      const other = pointers.values().next().value;
      if (other) {
        const mid = a => ({ x: (a.x + other.x) / 2, y: (a.y + other.y) / 2 });
        const dist = a => Math.hypot(a.x - other.x, a.y - other.y);
        if (dist(prev) > 0) zoomTo(scale * dist(p) / dist(prev), mid(prev), mid(p));
      } else {
        left += p.x - prev.x;
        top += p.y - prev.y;
        paint();
      }
      pointers.set(e.pointerId, p);
    }
    coordinates(p);
  };
  function pick(p) {
    const x = Math.floor((p.x - left) / scale), y = Math.floor((p.y - top) / scale);
    if (x < 0 || y < 0 || x >= width || y >= height) return;
    selected = { x, y };
    get("pixel-marker").hidden = false;
    paint();
    onSelect(x, y);
  }
  stage.onpointerup = e => {
    if (pointers.has(e.pointerId) && !moved && origin) pick(origin);
    pointers.delete(e.pointerId);
  };
  stage.onpointercancel = stage.onlostpointercapture = e => {
    moved = true;
    pointers.delete(e.pointerId);
  };
  stage.onpointerleave = () => { get("coords").textContent = "X — · Y —"; };
  stage.onkeydown = e => {
    if (!width) return;
    const step = e.shiftKey ? 120 : 40;
    switch (e.key) {
      case "Enter": pick(center()); break;
      case "ArrowLeft": left += step; break;
      case "ArrowRight": left -= step; break;
      case "ArrowUp": top += step; break;
      case "ArrowDown": top -= step; break;
      case "+": case "=": zoomTo(scale * 1.5); break;
      case "-": zoomTo(scale / 1.5); break;
      case "0": fit(); break;
      case "w": case "W": case "ц": case "Ц": fitWidth(); break;
      case "1": zoomTo(1); break;
      default: return;
    }
    e.preventDefault();
    paint();
  };
  function relocate(e) {
    const p = local(e, mini);
    left = stage.clientWidth / 2 - p.x / mini.clientWidth * width * scale;
    top = stage.clientHeight / 2 - p.y / mini.clientHeight * height * scale;
    paint();
  }
  map.onpointerdown = e => { map.setPointerCapture(e.pointerId); relocate(e); };
  map.onpointermove = e => { if (map.hasPointerCapture(e.pointerId)) relocate(e); };
  new ResizeObserver(() => {
    const w = stage.clientWidth, h = stage.clientHeight;
    if (width && height) updateOverview();
    if (fitted) fit();
    else {
      left += (w - previousWidth) / 2;
      top += (h - previousHeight) / 2;
      paint();
    }
    previousWidth = w;
    previousHeight = h;
  }).observe(stage);
  return { setImage, setOverlay, clear };
}
