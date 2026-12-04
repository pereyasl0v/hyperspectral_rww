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
    return [...(response.spectrum ?? response.pixels)];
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
  assert.deepEqual(await render({action:"spectrum", x:1, y:1}), [1,80]);
});

test("RAW8: RGB, constant plane and switching channel without reopening the file", async () => {
  const render = previewer();
  const file = new Blob([Uint8Array.from([10,20,30, 5,5,5, 90,30,60])]);
  const meta = { header:0, x:3, k:3, y:1, packed12:false, rgb:[2,1,0] };
  const rgba = await render({ file, meta, rgb:true });
  assert.deepEqual(rgba, [255,0,0,255, 0,0,128,255, 128,0,255,255]);
  assert.deepEqual(await render({action:"spectrum", x:2, y:0}), [30,5,60]);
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
      get valueAsNumber() { return Number(this.value); },
      addEventListener(name, fn) { this.events[name] = fn; },
      focus() {}, setPointerCapture() {},
    });
    return elements.get(id);
  }
  class ImageData { constructor(width, height) { Object.assign(this, {width, height}); } }
  const doc = {getElementById:get, addEventListener() {}};
  const context = vm.createContext({document:doc, ImageData, ResizeObserver:class {observe() {}}});
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/viewport.js"), "utf8"), context);
  const picked = [];
  const viewer = context.createViewport({onSelect:(x,y)=>picked.push([x,y])}), stage = get("stage"), raster = get("raster");
  viewer.setImage(new ImageData(1600, 900), true);
  assert.equal(get("zoom").value, 50);
  assert.equal(get("overview").hidden, false);
  stage.events.wheel({deltaY:-Math.log(2)/0.0025,deltaMode:0,clientX:240,clientY:100,preventDefault() {}});
  assert.equal(raster.style.transform, "translate(-240px,-100px) scale(1)");
  assert.equal(get("overview").hidden, false);
  stage.onpointerdown({button:0,pointerId:1,clientX:200,clientY:200});
  stage.onpointermove({pointerId:1,clientX:100,clientY:150});
  assert.equal(raster.style.transform, "translate(-340px,-150px) scale(1)");
  viewer.setImage(new ImageData(1600, 900), false);
  assert.equal(raster.style.transform, "translate(-340px,-150px) scale(1)");
  stage.onpointerup({pointerId:1});
  assert.equal(picked.length,0);
  stage.onpointerdown({button:0,pointerId:2,clientX:100,clientY:100});
  stage.onpointerup({pointerId:2});
  assert.deepEqual(picked, [[440,250]]);
  assert.equal(get("pixel-marker").hidden,false);
  stage.onkeydown({key:"0",preventDefault() {}});
  assert.equal(get("zoom").value, 50);
  assert.equal(get("overview").hidden, false);
  get("zoom").value = 200;
  get("zoom").onchange();
  assert.equal(get("zoom").value, 200);
  viewer.setImage(new ImageData(600, 4000), true);
  assert.equal(get("zoom").value, 133.33);
  assert.equal(get("vertical-nav").hidden, false);
  get("vertical-position").oninput({target:{value:"1000"}});
  assert.equal(get("vertical-range").textContent, "Y 3662–3999");
  get("fit").onclick();
  assert.equal(get("vertical-nav").hidden, true);
});
