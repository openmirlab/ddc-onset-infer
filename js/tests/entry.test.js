import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {createDDCOnset, MODEL} from '../index.js';
import {pickOnsets} from '../frontend.js';

const sha = b => createHash('sha256').update(b).digest('hex');
const graph = new TextEncoder().encode('test graph');
const frontend = new TextEncoder().encode(JSON.stringify(Object.fromEntries([1024,2048,4096].map(n => [n,{window:Array(n).fill(1),mel:Array.from({length:80},()=>[[1,1]])}]))));
function setup({badHash=false,failFetch=false,badOutput=false,runWait}={}) {
  const state={fetches:0,creates:0,runs:0,releases:0,tensorsDisposed:0};
  class Tensor {
    constructor(type,data,dims){this.type=type;this.data=data;this.dims=dims;}
    dispose(){state.tensorsDisposed++;}
  }
  const ort={Tensor,InferenceSession:{async create(){state.creates++;return {
    inputNames:['features'],outputNames:['salience'],
    async run({features}){state.runs++;if(runWait)await runWait;return {salience:new Tensor('float32',new Float32Array(features.dims[0]).fill(badOutput?NaN:.3),[features.dims[0]])};},
    async release(){state.releases++;}
  };}}};
  const options={ort,model:{url:'model',sha256:badHash?'0'.repeat(64):sha(graph)},frontend:{url:'frontend',sha256:sha(frontend)},fetch:async url=>{state.fetches++;if(failFetch)throw Error('offline');return new Response(url==='model'?graph:frontend);}};
  return {state,options};
}
test('metadata pins verified published model and frontend assets',()=>{
  assert.equal(MODEL.repo,'openmirlab/ddc-onset-onnx');
  assert.match(MODEL.revision,/^[a-f0-9]{40}$/);
  for(const asset of [MODEL.model,MODEL.frontend]){
    assert.ok(asset.url.includes(`/resolve/${MODEL.revision}/`));
    assert.match(asset.sha256,/^[a-f0-9]{64}$/);
    assert.ok(Object.isFrozen(asset));
  }
});
test('published defaults construct lazily without download',()=>{
  const {options}=setup();let fetches=0;
  createDDCOnset({ort:options.ort,fetch:()=>{fetches++;throw Error('unexpected download');}});
  assert.equal(fetches,0);
});
test('invalid PCM and threshold reject before fetch/model work',async()=>{
  const {state,options}=setup(),entry=createDDCOnset(options);
  for(const audio of [[],new Float32Array(),Float32Array.of(NaN),Float32Array.of(Infinity)])await assert.rejects(entry.analyze(audio),TypeError);
  await assert.rejects(entry.analyze(Float32Array.of(0),{threshold:2}),RangeError);
  assert.equal(state.fetches,0);assert.equal(state.creates,0);
});
test('asset overrides require explicit SHA256',()=>{
  const {options}=setup();assert.throws(()=>createDDCOnset({...options,model:{url:'elsewhere'}}),TypeError);
});
test('pre-aborted call stops before fetch',async()=>{
  const {state,options}=setup();const c=new AbortController();c.abort();await assert.rejects(createDDCOnset(options).analyze(Float32Array.of(0),{signal:c.signal}),{name:'AbortError'});assert.equal(state.fetches,0);
});
test('SHA corruption stops before session creation',async()=>{
  const {state,options}=setup({badHash:true});await assert.rejects(createDDCOnset(options).analyze(Float32Array.of(0)),/SHA256/);assert.equal(state.creates,0);
});
test('sessions reuse across calls; dispose frees and permits reload',async()=>{
  const {state,options}=setup();const entry=createDDCOnset(options),audio=new Float32Array(882);
  const a=await entry.analyze(audio);const b=await entry.analyze(audio);
  assert.equal(a.sampleRate,44100);assert.equal(a.frameRate,100);assert.equal(a.difficulty,'CHALLENGE');assert.deepEqual(a.onsets,b.onsets);assert.equal(a.salience.length,Math.ceil((882+512)/441));assert.equal(state.creates,1);assert.equal(state.fetches,2);
  await entry.dispose();await entry.dispose();assert.equal(state.releases,1);
  await entry.analyze(audio);assert.equal(state.creates,2);await entry.dispose();assert.equal(state.releases,2);assert.equal(state.tensorsDisposed,6);
});
test('failed downloads can be retried without poisoned session state',async()=>{
  const {state,options}=setup();const original=options.fetch;let fail=true;options.fetch=async(...args)=>{if(fail)throw Error('offline');return original(...args);};
  const entry=createDDCOnset(options);await assert.rejects(entry.analyze(Float32Array.of(0)),/offline/);fail=false;await entry.analyze(Float32Array.of(0));assert.equal(state.creates,1);await entry.dispose();
});
test('malformed frontend constants reject before model creation',async()=>{
  const {state,options}=setup();const bytes=new TextEncoder().encode('{}');const original=options.fetch;
  options.frontend={url:'broken',sha256:sha(bytes)};options.fetch=url=>url==='broken'?Promise.resolve(new Response(bytes)):original(url);
  await assert.rejects(createDDCOnset(options).analyze(Float32Array.of(0)),/frontend/);assert.equal(state.creates,0);
});
test('nonfinite model output is rejected and tensors are disposed',async()=>{
  const {state,options}=setup({badOutput:true});const entry=createDDCOnset(options);await assert.rejects(entry.analyze(Float32Array.of(0)),/salience/);assert.equal(state.tensorsDisposed,2);await entry.dispose();
});
test('abort after frontend stops before model inference',async()=>{
  const {state,options}=setup();const controller=new AbortController();const entry=createDDCOnset(options);
  await assert.rejects(entry.analyze(Float32Array.of(0),{signal:controller.signal,onProgress:p=>{if(p.stage==='inference')controller.abort();}}),{name:'AbortError'});
  assert.equal(state.runs,0);await entry.dispose();
});
test('overlapping analysis/dispose is rejected',async()=>{
  let finish;const wait=new Promise(resolve=>{finish=resolve;});const {options}=setup({runWait:wait});const entry=createDDCOnset(options);
  const pending=entry.analyze(Float32Array.of(0));await assert.rejects(entry.analyze(Float32Array.of(0)),/busy/);await assert.rejects(entry.dispose(),/busy/);finish();await pending;await entry.dispose();
});
test('native peak grid preserves ties, frame threshold and seconds',()=>{
  const s=Float32Array.from([0,.5,0,.5,0]);const a=pickOnsets(s,.2);assert.deepEqual(a.onsetFrames,[1,3]);assert.deepEqual(a.onsets,[.01,.03]);assert.deepEqual(pickOnsets(s,.9).onsets,[]);
});
