// Run with: node --test tests/test_preview.cjs
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

function previewer() {
  let response;
  const self = { postMessage: value => { response = value; } };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../web/preview.js"), "utf8"), { self });
  return async data => {
    await self.onmessage({ data: { lower: 0, upper: 100, ...data } });
    assert.equal(response.error, undefined);
    return [...response.pixels];
  };
}

test("RAW12: channel starts on the second sample of a pair and spans two frames", async () => {
  const render = previewer();
  const file = new Blob([Uint8Array.from([0, 0,
    0, 0, 0x10, 0, 1, 0x02, 2, 3, 0,
    0, 0, 0x10, 0, 4, 0x02, 5, 6, 0])]);
  const pixels = await render({ file, meta: { header:2, x:3, k:2, y:2, packed12:true },
    band:2, window:[0,255] });
  assert.deepEqual(pixels.filter((_, i) => i % 4 === 0), [16,32,48,64,80,96]);
  assert(pixels.filter((_, i) => i % 4 === 3).every(value => value === 255));
});

test("RAW8: RGB, constant plane and switching channel without reopening the file", async () => {
  const render = previewer();
  const file = new Blob([Uint8Array.from([10,20,30, 5,5,5, 90,30,60])]);
  const meta = { header:0, x:3, k:3, y:1, packed12:false, rgb:[2,1,0] };
  const rgba = await render({ file, meta, rgb:true });
  assert.deepEqual(rgba, [255,0,0,255, 0,0,128,255, 128,0,255,255]);
  const gray = await render({ band:1, lower:25, upper:75 });
  assert.deepEqual(gray.filter((_, i) => i % 4 === 0), [0,128,255]);
});

test("viewport keeps the zoom anchor, pans within image bounds and preserves view across layers", () => {
  const elements = new Map();
  function get(id) {
    if (!elements.has(id)) elements.set(id, {
      clientWidth: 800, clientHeight: 450, style: {}, events: {},
      getBoundingClientRect: () => ({left:0, top:0}),
      getContext: () => ({putImageData() {}, drawImage() {}}),
      addEventListener(name, fn) { this.events[name] = fn; },
      focus() {}, setPointerCapture() {},
    });
    return elements.get(id);
  }
  class ImageData { constructor(width, height) { Object.assign(this, {width, height}); } }
  const doc = {getElementById:get, addEventListener() {}};
  const context = vm.createContext({document:doc, ImageData, ResizeObserver:class {observe() {}}});
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/viewport.js"), "utf8"), context);
  const viewer = context.createViewport(), stage = get("stage"), raster = get("raster");
  viewer.setImage(new ImageData(1600, 900), true);
  assert.equal(get("zoom").textContent, "50%");
  assert(get("overview").hidden);
  stage.events.wheel({deltaY:-Math.log(2)/0.0025,deltaMode:0,clientX:240,clientY:100,preventDefault() {}});
  assert.equal(raster.style.transform, "translate(-240px,-100px) scale(1)");
  assert.equal(get("overview").hidden, false);
  stage.onpointerdown({button:0,pointerId:1,clientX:200,clientY:200});
  stage.onpointermove({pointerId:1,clientX:100,clientY:150});
  assert.equal(raster.style.transform, "translate(-340px,-150px) scale(1)");
  viewer.setImage(new ImageData(1600, 900), false);
  assert.equal(raster.style.transform, "translate(-340px,-150px) scale(1)");
  stage.onpointerup({pointerId:1});
  stage.onkeydown({key:"0",preventDefault() {}});
  assert.equal(get("zoom").textContent, "50%");
  assert(get("overview").hidden);
});
