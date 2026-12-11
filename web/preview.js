// Один worker на активный куб. RAW8/12 или подготовленный сервером float32 [Y,X,K].
let bytesReady;
let geometry;

function sample(bytes, index) {
  if (geometry.floatCube) return bytes.getFloat32(index * 4, true);
  const { header, packed12 } = geometry;
  if (!packed12) return bytes[header + index];
  const start = header + Math.floor(index / 2) * 3;
  const low = bytes[start + 2];
  return index % 2 ? (bytes[start + 1] << 4) | (low >> 4) : (bytes[start] << 4) | (low & 15);
}

function sampleIndex(row, col, band) {
  const { x, k, floatCube } = geometry;
  return floatCube ? (row * x + col) * k + band : (row * k + band) * x + col;
}

function readBand(bytes, band) {
  const { x, y, packed12, floatCube } = geometry;
  const pixels = floatCube ? new Float32Array(x * y) : new Uint16Array(x * y);
  const hist = floatCube ? null : new Uint32Array(packed12 ? 4096 : 256);
  let dest = 0;
  for (let row = 0; row < y; row++) {
    for (let col = 0; col < x; col++, dest++) {
      const value = sample(bytes, sampleIndex(row, col, band));
      pixels[dest] = value;
      if (hist) hist[value]++;
    }
  }
  return { pixels, hist };
}

function sortedPercentile(sorted, percent) {
  const rank = (sorted.length - 1) * percent / 100;
  const low = Math.floor(rank), high = Math.ceil(rank);
  return sorted[low] + (sorted[high] - sorted[low]) * (rank - low);
}

function percentile(hist, count, percent) {
  const rank = (count - 1) * percent / 100;
  let total = 0, low = -1;
  for (let i = 0; i < hist.length; i++) {
    total += hist[i];
    if (low < 0 && total > Math.floor(rank)) low = i;
    if (total > Math.ceil(rank)) return low + (i - low) * (rank % 1);
  }
  return hist.length - 1;
}

self.onmessage = async ({ data }) => {
  const { id, file, meta, band, rgb, window, lower, upper } = data;
  try {
    if (file) {
      geometry = meta;
      bytesReady = file.arrayBuffer().then(buffer => {
        if (!meta.floatCube) return new Uint8Array(buffer);
        if (buffer.byteLength !== meta.x * meta.y * meta.k * 4) throw Error("Неверный размер вещественного куба");
        return new DataView(buffer);
      });
    }
    const bytes = await bytesReady;
    if (data.action === "spectrum") {
      const { x, y } = data;
      if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || y < 0 || x >= geometry.x || y >= geometry.y)
        throw Error("Пиксель находится вне изображения");
      const spectrum = Array.from({ length: geometry.k }, (_, channel) =>
        sample(bytes, sampleIndex(y, x, channel)));
      self.postMessage({ id, action: "spectrum", spectrum, x, y });
      return;
    }
    const bands = rgb ? geometry.rgb : [band - 1];
    const planes = new Map();
    for (const index of new Set(bands)) {
      const plane = readBand(bytes, index);
      const n = plane.pixels.length;
      let limits = window;
      if (!limits) {
        if (plane.hist) limits = [percentile(plane.hist, n, lower), percentile(plane.hist, n, upper)];
        else {
          const sorted = plane.pixels.slice().sort();
          limits = [sortedPercentile(sorted, lower), sortedPercentile(sorted, upper)];
        }
      }
      const [black, white] = limits;
      const mapped = new Uint8ClampedArray(n);
      const factor = white > black ? 255 / (white - black) : 0;
      for (let i = 0; i < n; i++) {
        // В вещественном режиме делим перед масштабированием: 0.5 -> 127.5 -> 128.
        mapped[i] = geometry.floatCube && white > black
          ? (plane.pixels[i] - black) / (white - black) * 255
          : (plane.pixels[i] - black) * factor;
      }
      planes.set(index, mapped);
    }
    const [red, green = red, blue = red] = bands.map(index => planes.get(index));
    const pixels = new Uint8ClampedArray(red.length * 4);
    for (let i = 0; i < red.length; i++) {
      pixels[i * 4] = red[i];
      pixels[i * 4 + 1] = green[i];
      pixels[i * 4 + 2] = blue[i];
      pixels[i * 4 + 3] = 255;
    }
    self.postMessage({ id, pixels }, [pixels.buffer]);
  } catch (error) {
    self.postMessage({ id, action: data.action, error: "Не удалось открыть изображение: " + error.message });
  }
};
