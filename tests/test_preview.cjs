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
  let canvasResets = 0;
  function get(id) {
    if (!elements.has(id)) elements.set(id, {
      clientWidth: 800, clientHeight: 450, style: {}, events: {},
      getBoundingClientRect: () => ({left:0, top:0}),
      getContext: () => ({putImageData() {}, drawImage() {}}),
      get valueAsNumber() { return Number(this.value); },
      addEventListener(name, fn) { this.events[name] = fn; },
      focus() {}, setPointerCapture() {},
    });
    if (id === "raster" && !elements.get(id).tracked) {
      let w = 0, h = 0;
      Object.defineProperties(elements.get(id), {
        width:{get:()=>w,set:value=>{w=value;canvasResets++;}},
        height:{get:()=>h,set:value=>{h=value;canvasResets++;}},
      });
      elements.get(id).tracked = true;
    }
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
  assert.equal(canvasResets,2);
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
  assert.equal(get("vertical-position").disabled, true);
});

test("pixel spectrum updates and expansion do not redraw or reset the image", async () => {
  function element() {
    return {
      hidden:true, value:"1", children:[], attrs:{}, textContent:"",
      classList:{toggle(){},add(){},remove(){}},
      setAttribute(name,value) { this.attrs[name] = value; },
      getAttribute(name) { return this.attrs[name]; },
      appendChild(child) { this.children.push(child); },
      replaceChildren() { this.children = []; },
      get valueAsNumber() { return Number(this.value); },
    };
  }
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, element());
    return elements.get(id);
  };
  const panels = ["image-settings","contrast-settings","analysis-settings","geometry"];
  const tabs = panels.map((panel, i) => {
    const tab = element();
    tab.attrs["aria-controls"] = panel;
    tab.click = () => tab.onclick();
    tab.focus = () => {};
    return tab;
  });
  const media = {matches:false,addEventListener(name,fn){this.change=fn;}};
  let worker, select, draws = 0;
  class Worker {
    constructor() { worker = this; }
    postMessage(data) { this.request = data; }
    terminate() {}
  }
  const context = vm.createContext({
    document:{getElementById:get, createElementNS:element, querySelectorAll:selector=>selector === '[role="tab"]' ? tabs : [], addEventListener(){}},
    window:{addEventListener(){},matchMedia:()=>media}, Worker, AbortController, URLSearchParams,
    FormData:class extends URLSearchParams { constructor() { super({geometry:"auto"}); } },
    ImageData:class {},
    createViewport:({onSelect}) => { select = onSelect; return {clear(){},setImage(){draws++;}}; },
    fetch:async () => ({ok:true,json:async()=>({x:2,y:2,k:2,header:0,packed12:false,bits_per_sample:8,rgb:[0,1,1]})}),
    clearTimeout, setTimeout,
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/app.js"), "utf8"), context);
  tabs[1].click();
  assert.equal(get("contrast-settings").hidden,false);
  assert.equal(get("image-settings").hidden,true);
  media.matches = true;
  media.change();
  assert.equal(get("tools").hidden,true);
  get("tools-toggle").onclick();
  assert.equal(get("tools").hidden,false);
  tabs[1].onkeydown({key:"End",preventDefault(){}});
  assert.equal(get("geometry").hidden,false);
  assert.equal(get("contrast-settings").hidden,true);
  tabs[0].click();
  const file = new Blob([new Uint8Array(8)]);
  file.name = "test.rww";
  get("lower").value = "0";
  get("upper").value = "100";
  get("chart").setAttribute("aria-expanded","false");
  context.selectFile(file);
  await new Promise(resolve => setImmediate(resolve));
  worker.onmessage({data:{id:worker.request.id,pixels:new Uint8ClampedArray(16)}});
  assert.equal(draws,1);

  select(0,0);
  worker.onmessage({data:{action:"spectrum",id:worker.request.id,x:0,y:0,spectrum:[8,32]}});
  const oldCurve = get("plot").children;
  select(1,1);
  assert.equal(get("plot").children,oldCurve);
  const latest = worker.request.id;
  worker.onmessage({data:{action:"spectrum",id:latest-1,x:0,y:0,spectrum:[99,99]}});
  assert.equal(get("plot").children,oldCurve);
  worker.onmessage({data:{action:"spectrum",id:latest,x:1,y:1,spectrum:[4,16]}});
  assert.equal(get("spectrum-title").textContent,"Сигнатура · X 1 · Y 1");
  get("chart").onclick();
  assert.equal(get("chart").getAttribute("aria-expanded"),"true");
  assert.equal(get("plot").getAttribute("viewBox"),"0 0 640 250");
  get("chart").onkeydown({key:"Escape",preventDefault(){},stopPropagation(){}});
  assert.equal(get("chart").getAttribute("aria-expanded"),"false");
  assert.equal(get("plot").getAttribute("viewBox"),"0 0 320 110");
  assert.equal(draws,1);
});
