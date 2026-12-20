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

test("float32: fractional spectra, channel percentile and RGB use the active [Y,X,K] cube", async () => {
  const render = previewer();
  const values = [0.5,100.25, 2.5,50.25, 4.5,0.25];
  const buffer = new ArrayBuffer(values.length * 4);
  const bytes = new DataView(buffer);
  values.forEach((value,i) => bytes.setFloat32(i*4,value,true));
  const file = new Blob([buffer]);
  const meta = {x:3,y:1,k:2,floatCube:true,rgb:[1,0,1]};
  const gray = await render({file,meta,band:1,lower:25,upper:75});
  assert.deepEqual(gray.filter((_,i)=>i%4===0),[0,128,255]);
  assert.deepEqual(await render({action:"spectrum",x:1,y:0}),[2.5,50.25]);
  const rgb = await render({rgb:true});
  assert.deepEqual(rgb,[255,0,255,255,128,128,128,255,0,255,0,255]);
});

test("viewport keeps the zoom anchor, pans within image bounds and preserves view across layers", () => {
  const elements = new Map();
  const rasterDraws = [];
  let canvasResets = 0;
  function get(id) {
    if (!elements.has(id)) elements.set(id, {
      clientWidth: 800, clientHeight: 450, style: {}, events: {},
      getBoundingClientRect: () => ({left:0, top:0}),
      getContext: () => ({
        clearRect() { if(id === "raster") rasterDraws.push(["clear"]); },
        putImageData(data) { if(id === "raster") rasterDraws.push(["base",data]); },
        drawImage(data) { if(id === "raster") rasterDraws.push(["image",data]); },
      }),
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
  const background = new ImageData(1600, 900);
  viewer.setImage(background, false);
  assert.equal(canvasResets,2);
  assert.equal(raster.style.transform, "translate(-340px,-150px) scale(1)");
  stage.onpointerup({pointerId:1});
  assert.equal(picked.length,0);
  stage.onpointerdown({button:0,pointerId:2,clientX:100,clientY:100});
  stage.onpointerup({pointerId:2});
  assert.deepEqual(picked, [[440,250]]);
  assert.equal(get("pixel-marker").hidden,false);
  const transform = raster.style.transform, marker = {...get("pixel-marker").style};
  const mask = {width:1600,height:900};
  viewer.setOverlay(mask);
  assert.deepEqual(rasterDraws.slice(-3),[["clear"],["base",background],["image",mask]]);
  assert.equal(canvasResets,2);
  assert.equal(raster.style.transform,transform);
  assert.deepEqual({...get("pixel-marker").style},marker);
  const nextMask = {width:1600,height:900};
  viewer.setOverlay(nextMask);
  assert.deepEqual(rasterDraws.slice(-3),[["clear"],["base",background],["image",nextMask]]);
  viewer.setOverlay(null);
  assert.deepEqual(rasterDraws.slice(-2),[["clear"],["base",background]]);
  assert.throws(()=>viewer.setOverlay({width:1,height:1}),/Размер маски/);
  assert.equal(canvasResets,2);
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
  const panels = ["image-settings","contrast-settings","analysis-settings","mask-settings","spatial-settings","geometry"];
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

test("analysis sends method-specific parameters and restores layers for local methods and control queues", async () => {
  const elements = new Map(), draws = [], calls = [], loaded = [], overlays = [], backgrounds = [];
  const labels = {distance:"Махаланобис",mask:"Маска · Махаланобис",sam_distance:"SAM · угол, рад",sam_mask:"Маска отличий · SAM",local_rx_mask:"Маска · локальный RX"};
  const get = id => {
    if (!elements.has(id)) elements.set(id, {
      value:"", attrs:{}, hidden:true, disabled:false, textContent:"", children:[],
      classList:{toggle(){},add(){},remove(){}},
      setAttribute(k,v){this.attrs[k]=v;},getAttribute(k){return this.attrs[k];},
      replaceChildren(){this.children=[];},appendChild(child){this.children.push(child);},
      get valueAsNumber(){return Number(this.value);},
      get selectedOptions(){return [{textContent:labels[this.value] || this.value}];},
    });
    return elements.get(id);
  };
  let select, worker, serial = 0, holdFilter = false, releaseFilter, releasePlan;
  const retained = [];
  class Worker {
    constructor(){worker=this;}
    postMessage(data){this.request=data;}
    terminate(){}
  }
  class Image {
    set src(value){loaded.push(value); this.onload();}
  }
  const html = fs.readFileSync(path.join(__dirname, "../web/index.html"), "utf8");
  const extra = Array.from(html.matchAll(/<option value="(\w+)" data-extra="(\w+)">([^<]+)</g),
    ([,value,kind,textContent]) => ({value, dataset:{extra:kind}, textContent}));
  assert.equal(extra.length, 8);
  const ctx = vm.createContext({
    Option: class {
      constructor(text, value) { this.textContent=text; this.value=value; }
      set id(name) { elements.set(name,this); }
    },
    document:{getElementById:get,createElementNS:()=>get("svg-"+Math.random()),
      createElement:()=>get("group-"+Math.random()),
      querySelectorAll:selector=>selector==="#analysis-method option[data-extra]" ? extra : [],addEventListener(){}},
    window:{addEventListener(){},matchMedia:()=>({matches:false,addEventListener(){}})},
    createViewport:({onSelect})=>{select=onSelect;return {clear(){},setImage:(image,reset,mask)=>{draws.push(reset);backgrounds.push({image,mask});},setOverlay:mask=>overlays.push(mask)};},
    Worker,Image,ImageData:class {},AbortController,URLSearchParams,setTimeout,clearTimeout,
    FormData:class extends URLSearchParams {constructor(){super({geometry:"auto"});}},
    fetch:async (url,options)=>{
      calls.push({url,options});
      if(url.startsWith("/validate")) return {ok:true,json:async()=>({x:3,y:4,k:2,header:0,packed12:false,bits_per_sample:8,rgb:[0,1,1]})};
      if(url.startsWith("/spatial-plan?")) {
        const g=Number(new URLSearchParams(url.split("?")[1]).get("spatial_gsd"));
        if(g===0.1) return {ok:false,json:async()=>({error:"Требуется повышение детализации"})};
        if(g===0.8) await new Promise(resolve=>{releasePlan=resolve;});
        const plan={source_shape_yxk:[4,3,2],result_shape_yxk:[2,1,2],source_gsd_m:{x:0.38,y:0.38},
          result_gsd_m:{x:g,y:g},factors:{x:g/0.38,y:g/0.38},cropped_m:{x:0.38,y:0},
          target_gsd_m:g,pixel_area_m2:g*g,retained_fraction:2/3};
        return {ok:true,json:async()=>plan};
      }
      if(url.startsWith("/spatial?")) {
        const plan={source_shape_yxk:[4,3,2],result_shape_yxk:[2,1,2],source_gsd_m:{x:0.38,y:0.38},
          result_gsd_m:{x:0.76,y:0.76},factors:{x:2,y:2},cropped_m:{x:0.38,y:0},
          target_gsd_m:0.76,pixel_area_m2:0.76**2,retained_fraction:2/3};
        return {ok:true,headers:{get:()=>JSON.stringify(plan)},blob:async()=>new Blob([new Float32Array([1.5,2.5,3.5,4.5])])};
      }
      if(url.startsWith("/filter-mask")) {
        if(holdFilter) await new Promise(resolve=>{releaseFilter=resolve;});
        const parameters=Object.fromEntries(new URLSearchParams(url.split("?")[1]));
        for(const key of Object.keys(parameters)) if(key!=="result") parameters[key]=Number(parameters[key]);
        const percentile=parameters.percentile;
        delete parameters.percentile;
        parameters.geometry=!!parameters.geometry;
        return {ok:true,json:async()=>({method:"sam",image:"filtered/anomalies.png?v=test",raw_image:"filtered/threshold_anomalies.png?v=test",overlay:"filtered/mask.png?v=test",raw_overlay:"filtered/threshold_mask.png?v=test",threshold:{percentile,value:.5},
          summary:{raw_pixels:8,pixels:parameters.geometry?4:8,components_before:3,components_after:parameters.geometry?1:3},parameters})};
      }
      const method=new URLSearchParams(url.split("?")[1]).get("method");
      const key=(++serial).toString(16).padStart(32,"0");
      retained.push(key);
      if(retained.length>3) retained.shift();
      return {ok:true,json:async()=>({method,base:"/results/"+key+"/",count:2,label:method,parameters:{invalid_pixels:0},retained:[...retained]})};
    },
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname,"../web/app.js"),"utf8"),ctx);
  for(const [id,value] of Object.entries({lower:"1",upper:"98",anomaly:"98","analysis-method":"sam","sam-reference":"pixel","inner-window":"1","outer-window":"5","rx-components":"8","compute-backend":"auto"})) get(id).value=value;
  const file=new Blob([new Uint8Array(24)]);file.name="test.rww";
  ctx.selectFile(file);
  await new Promise(resolve=>setImmediate(resolve));
  worker.onmessage({data:{id:worker.request.id,pixels:new Uint8ClampedArray(48)}});
  assert.equal(calls.length,1);
  assert.equal(get("analyze").disabled,true);
  select(2,3);
  worker.onmessage({data:{action:"spectrum",id:worker.request.id,x:2,y:3,spectrum:[8,16]}});
  assert.equal(get("sam-pixel").textContent,"X 2 · Y 3");
  assert.equal(get("analyze").disabled,false);
  get("anomaly").value="77";
  await get("analyze").onclick();
  let params=new URLSearchParams(calls.at(-1).url.split("?")[1]);
  assert.equal(params.get("method"),"sam");
  assert.equal(params.get("pixel_x"),"2");
  assert.equal(params.get("pixel_y"),"3");
  assert.equal(params.has("anomaly"),false);
  assert.equal(get("layer-name").textContent,"sam");
  assert.equal(draws.at(-1),false);
  assert.equal(get("result-sam-score").disabled,false);
  const samUrl=loaded.at(-1).replace("anomalies.png","score.png");
  get("mask-mode-filters").onclick();
  assert.equal(get("mask-filters-pane").hidden,false);
  assert.equal(get("mask-threshold-pane").hidden,true);
  get("mask-mode-threshold").onclick();
  assert.equal(get("mask-threshold-pane").hidden,false);
  const beforeThreshold=calls.length;
  const beforeThresholdBackground=backgrounds.at(-1).image, beforeThresholdDraws=draws.length;
  get("anomaly-slider").value="90";
  get("anomaly-slider").oninput();
  assert.equal(get("anomaly").value,"90");
  assert.equal(calls.length,beforeThreshold);
  await get("anomaly-slider").onchange();
  assert.equal(new URLSearchParams(calls.at(-1).url.split("?")[1]).get("percentile"),"90");
  assert(calls.at(-1).url.startsWith("/filter-mask?"));
  assert.equal(calls.at(-1).options.body,undefined);
  assert.equal(draws.at(-1),false);
  assert.match(loaded.at(-1),/filtered\/threshold_mask.png\?v=test/);
  assert.equal(draws.length,beforeThresholdDraws);
  assert.equal(backgrounds.at(-1).image,beforeThresholdBackground);
  assert(overlays.at(-1));
  get("anomaly").value="85";
  await get("anomaly").onchange();
  assert.equal(new URLSearchParams(calls.at(-1).url.split("?")[1]).get("percentile"),"85");
  assert.equal(calls.filter(call=>call.url.startsWith("/analyze?")).length,1);
  const previousCalls=calls.length;
  get("closing-enabled").checked=true;
  get("geometry-enabled").checked=true;
  for(const [id,value] of Object.entries({"filter-min-area":"5","filter-max-area":"5000000","filter-max-length":"70000","filter-elongation":"10","filter-extent":"20","closing-radius":"1"})) get(id).value=value;
  get("geometry-enabled").onchange();
  assert.equal(calls.length,previousCalls);
  await get("apply-mask").onclick();
  let filterParams=new URLSearchParams(calls.at(-1).url.split("?")[1]);
  assert(calls.at(-1).url.startsWith("/filter-mask?"));
  assert.equal(calls.at(-1).options.body,undefined);
  assert.equal(filterParams.get("closing_radius"),"1");
  assert.equal(filterParams.get("max_area"),"5000000");
  assert.equal(filterParams.get("max_length"),"70000");
  assert.equal(filterParams.get("min_extent"),"0.2");
  assert.equal(get("result-sam-filtered").disabled,false);
  assert.equal(draws.at(-1),false);
  assert.match(loaded.at(-1),/filtered\/mask.png\?v=test/);
  const filteredCalls=calls.length;
  get("show-raw-mask").onclick();
  assert.equal(loaded.at(-1),samUrl.replace("sam/score.png","filtered/threshold_mask.png?v=test"));
  get("show-filtered-mask").onclick();
  assert.equal(calls.length,filteredCalls);
  get("closing-radius").value="0";
  await get("apply-mask").onclick();
  assert.equal(calls.length,filteredCalls);
  assert.match(get("mask-status").textContent,/Радиус/);
  await get("reset-mask").onclick();
  filterParams=new URLSearchParams(calls.at(-1).url.split("?")[1]);
  assert.equal(filterParams.get("closing_radius"),"0");
  assert.equal(filterParams.get("geometry"),"0");
  assert.equal(filterParams.get("percentile"),"85");
  assert.equal(loaded.at(-1),samUrl.replace("sam/score.png","filtered/threshold_mask.png?v=test"));
  get("mode-rgb").onclick();
  worker.onmessage({data:{id:worker.request.id,pixels:new Uint8ClampedArray(48).fill(17)}});
  const rgbBackground=backgrounds.at(-1).image, rgbDraws=draws.length;
  get("anomaly").value="86";
  await get("anomaly").onchange();
  assert.equal(draws.length,rgbDraws);
  assert.equal(backgrounds.at(-1).image,rgbBackground);
  assert.match(get("layer-name").textContent,/^RGB · Маска/);
  get("band").value="2";
  get("mode-channel").onclick();
  worker.onmessage({data:{id:worker.request.id,pixels:new Uint8ClampedArray(48).fill(23)}});
  const bandBackground=backgrounds.at(-1).image, bandDraws=draws.length;
  get("anomaly").value="85";
  await get("anomaly").onchange();
  assert.equal(draws.length,bandDraws);
  assert.equal(backgrounds.at(-1).image,bandBackground);
  assert.match(get("layer-name").textContent,/^Канал 2 · Маска/);
  // Отложенный ответ канала должен обновить подложку, сохранив уже загруженную маску.
  get("mode-rgb").onclick();
  const rgbRequest=worker.request.id;
  await get("apply-mask").onclick();
  const currentOverlay=overlays.at(-1);
  worker.onmessage({data:{id:rgbRequest,pixels:new Uint8ClampedArray(48).fill(31)}});
  assert.equal(backgrounds.at(-1).mask,currentOverlay);
  assert.match(get("layer-name").textContent,/^RGB · Маска/);
  get("analysis-method").value="local_rx";
  get("analysis-method").onchange();
  assert.equal(get("local-controls").hidden,false);
  assert.equal(get("sam-controls").hidden,true);
  await get("analyze").onclick();
  params=new URLSearchParams(calls.at(-1).url.split("?")[1]);
  assert.equal(params.get("method"),"local_rx");
  assert.equal(params.get("inner"),"1");
  assert.equal(params.get("outer"),"5");
  assert.equal(params.get("components"),"8");
  assert.equal(params.has("anomaly"),false);
  const before=calls.length;
  get("result-view").value="sam_distance";
  get("result-view").onchange({target:get("result-view")});
  assert.equal(calls.length,before);
  assert.equal(loaded.at(-1),samUrl);
  assert.equal(get("anomaly").value,85);
  assert.equal(get("download").href,samUrl.replace("sam/score.png","archive.zip"));
  assert.equal(draws.at(-1),false);
  get("analysis-method").value="global_rx";
  await get("analyze").onclick();
  get("result-view").value="sam_mask";
  get("result-view").onchange({target:get("result-view")});
  holdFilter=true;
  const pendingFilter=get("apply-mask").onclick();
  get("result-view").value="distance";
  get("result-view").onchange({target:get("result-view")});
  assert.equal(get("mask-method").value,"global_rx");
  releaseFilter();
  await pendingFilter;
  holdFilter=false;
  assert.equal(get("mask-method").value,"global_rx");
  assert.equal(get("layer-name").textContent,"global_rx");
  get("analysis-method").value="local_rx";
  await get("analyze").onclick();
  assert.equal(get("result-sam-score").disabled,true);
  assert.equal(get("result-local-score").disabled,false);
  get("outer-window").value="4";
  const previous=calls.length;
  await get("analyze").onclick();
  assert.equal(calls.length,previous);
  assert.match(get("analysis-status").textContent,/нечётными/);

  // Смена геометрии не запускает анализ, удаляет несовместимые слои и пиксель.
  for(const [id,value] of Object.entries({spatial_h:"1000",spatial_v:"0.38",spatial_nu:"1",spatial_gsd:"0.76"})) get(id).value=value;
  await get("spatial_gsd").onchange();
  assert.equal(calls.length,previous+1);
  assert.match(calls.at(-1).url,/^\/spatial-plan\?/);
  assert.equal(calls.at(-1).options.body,undefined);
  assert.equal(get("spatial-preview-state").textContent,"Предварительно");
  assert.equal(get("spatial-active-mode").textContent,"Исходный RWW");
  assert.equal(get("result-local-score").disabled,false);
  assert.equal(get("spatial-apply").disabled,false);
  const oldWorker=worker, oldRequest=oldWorker.request.id;
  await get("spatial-apply").onclick();
  assert.equal(calls.length,previous+2);
  assert.match(calls.at(-1).url,/^\/spatial\?/);
  assert.equal(calls.at(-1).options.body,file);
  assert.equal(worker.request.meta.floatCube,true);
  assert.equal(worker.request.meta.x,1);
  assert.equal(worker.request.meta.y,2);
  assert.equal(get("result-local-score").disabled,true);
  assert.equal(get("mask-controls").disabled,true);
  assert.equal(get("download").hidden,true);
  assert.equal(get("chart").hidden,true);
  const beforeStale=draws.length;
  oldWorker.onmessage({data:{id:oldRequest,pixels:new Uint8ClampedArray(48)}});
  assert.equal(draws.length,beforeStale);
  worker.onmessage({data:{id:worker.request.id,pixels:new Uint8ClampedArray(8)}});
  assert.equal(draws.at(-1),true);
  assert.equal(get("spatial-preview-state").textContent,"Применено");
  assert.equal(get("spatial-apply").disabled,true);
  assert.match(get("spatial-active-mode").textContent,/Укрупнённый/);
  get("spatial_gsd").value="0.8";
  const oldPlan=get("spatial_gsd").onchange();
  get("spatial_gsd").value="0.1";
  await get("spatial_gsd").onchange();
  assert.equal(get("spatial-preview-state").textContent,"Ошибка");
  assert.equal(get("spatial-apply").disabled,true);
  assert.match(get("spatial-info").textContent,/детализации/);
  releasePlan();
  await oldPlan;
  assert.equal(get("spatial-preview-state").textContent,"Ошибка");
  assert.match(get("spatial-active-mode").textContent,/Укрупнённый/);
  await get("spatial-undo-draft").onclick();
  assert.equal(Number(get("spatial_gsd").value),0.76);
  assert.equal(get("spatial-preview-state").textContent,"Применено");
  assert.equal(get("spatial-apply").disabled,true);
  assert.equal(get("spatial-window-scale").hidden,false);
  get("analysis-method").value="sam";
  get("sam-reference").value="pixel";
  get("analysis-method").onchange();
  assert.equal(get("analyze").disabled,true);
  select(0,1);
  worker.onmessage({data:{action:"spectrum",id:worker.request.id,x:0,y:1,spectrum:[3.5,4.5]}});
  await get("analyze").onclick();
  params=new URLSearchParams(calls.at(-1).url.split("?")[1]);
  assert.equal(params.get("spatial_gsd"),"0.76");
  assert.equal(params.get("pixel_x"),"0");
  assert.equal(params.get("pixel_y"),"1");
  assert.equal(calls.at(-1).options.body,file);
  const beforeRestore=calls.length;
  get("spatial-reset").onclick();
  assert.equal(calls.length,beforeRestore);
  assert.equal(worker.request.file,file);
  assert.equal(worker.request.meta.x,3);
  assert.equal(worker.request.meta.y,4);
  assert.equal(worker.request.meta.floatCube,undefined);
  assert.equal(get("spatial-preview-state").textContent,"Предварительно");
  assert.equal(get("spatial-active-mode").textContent,"Исходный RWW");
  assert.equal(get("spatial-window-scale").hidden,true);
  assert.equal(get("result-sam-score").disabled,true);
  worker.onmessage({data:{id:worker.request.id,pixels:new Uint8ClampedArray(48)}});
  get("analysis-method").value="global_rx";
  get("analysis-method").onchange();
  await get("analyze").onclick();
  params=new URLSearchParams(calls.at(-1).url.split("?")[1]);
  assert.equal(params.has("spatial_gsd"),false);
  assert.equal(get("result-view").children.length,extra.length);
  assert.equal(get("mask-method").children.length,extra.length);
  for (const {value, dataset} of extra) {
    get("analysis-method").value=value;
    get("analysis-method").onchange();
    const local=dataset.extra==="contrast";
    assert.equal(get("contrast-bands-controls").hidden,!local);
    assert.equal(get("local-controls").hidden,!local);
    assert.equal(get("sam-controls").hidden,true);
    assert.equal(get("rx-controls").hidden,true);
    if(local) get("contrast-preset").onclick();
    await get("analyze").onclick();
    params=new URLSearchParams(calls.at(-1).url.split("?")[1]);
    assert.equal(params.get("method"),value);
    assert.equal(params.get("bands"),local ? "12" : null);
    assert.equal(params.get("outer"),local ? "11" : null);
    assert.equal(params.get("inner"),local ? "3" : null);
    assert.equal(get("result-"+value+"-score").disabled,false);
    assert.equal(get("mask-option-"+value).disabled,false);
    assert.ok(loaded.at(-1).endsWith("/"+value+"/score.png"));
    get("result-view").value=value+"_mask";
    get("result-view").onchange({target:get("result-view")});
    assert.equal(get("mask-method").value,value);
    assert.ok(loaded.at(-1).endsWith("/"+value+"/mask.png"));
  }
});
