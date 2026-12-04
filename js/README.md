# DDC onset JavaScript entry

This native ES-module entry owns the DDC frontend, verified ONNX execution and
native music peak picking. The host supplies ONNX Runtime and canonical finite
mono float32 PCM at **44,100 Hz**. No npm publication or Python-to-JS bridge is
required. Model difficulty is fixed to CHALLENGE; music threshold defaults to0.20.

## Source-copy installation

The maintained [Git repository](https://github.com/openmirlab/ddc-onset-infer)
is public. Clone it, select a reviewed source commit, then copy the JS modules
and notices into your application:

```sh
git clone https://github.com/openmirlab/ddc-onset-infer.git
git -C ddc-onset-infer checkout "$DDC_SOURCE_REVISION"
mkdir -p public/vendor/ddc-onset
cp -R ddc-onset-infer/js/. public/vendor/ddc-onset/
cp ddc-onset-infer/LICENSE public/vendor/ddc-onset/LICENSE
npm install onnxruntime-web@1.23.2
mkdir -p public/ort
cp node_modules/onnxruntime-web/dist/ort-wasm* public/ort/
```

Set `DDC_SOURCE_REVISION` to the reviewed commit in your delivery handoff.
The earlier sanitized HF archive remains an alternative pinned installation:
The [HF model card](https://huggingface.co/openmirlab/ddc-onset-onnx) links the
final sanitized source archive using its immutable revision and SHA256. Set
`SOURCE_URL` and `SOURCE_SHA256` to that linked archive and digest, then extract
outside any existing checkout. The source archive revision can differ from the
model/DSP revision embedded in `MODEL`; do not substitute one for the other:

```sh
curl -fL "$SOURCE_URL" -o source.tar.gz
echo "$SOURCE_SHA256  source.tar.gz" | sha256sum --check -
mkdir ddc-source
tar -xzf source.tar.gz -C ddc-source
mkdir -p public/vendor/ddc-onset
cp -R ddc-source/ddc-onset-source/js/. public/vendor/ddc-onset/
cp ddc-source/ddc-onset-source/LICENSE public/vendor/ddc-onset/LICENSE
npm install onnxruntime-web@1.23.2
mkdir -p public/ort
cp node_modules/onnxruntime-web/dist/ort-wasm* public/ort/
```

The archive has a `ddc-onset-source/` top-level directory; extraction above places
it inside `ddc-source/`. Keep both the copied LICENSE and third-party notices.

Serve `public/` using HTTP localhost or HTTPS. A bundler may instead import the
whole `js/` directory; keep its adjacent modules and notices. `index.d.ts` supplies
types. Python installation is independent and does not install this browser entry.

```js
import * as ort from 'onnxruntime-web';
import { createDDCOnset } from './vendor/ddc-onset/index.js';

ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = 1;
// The entry downloads its pinned HF model and DSP assets and verifies SHA256.
const detector = createDDCOnset({ ort });
const result = await detector.analyze(pcm44100, { signal });
console.log(result.onsets); // input-relative seconds
await detector.dispose();
```

The default model and DSP assets are pinned to HF revision
`f30b26179313a7507fced84afd1767c138993314`. Exported `MODEL` declares their exact
URLs and SHA256. Optional `model`/`frontend` overrides each use `{url,sha256}`;
custom URLs must provide matching SHA256. Corruption rejects before model creation.

## Results and lifecycle

`salience` is a float32 100Hz onset-salience curve, not calibrated confidence.
`onsetFrames` are selected native frame indices; `onsets` are those indices/100
in input-relative seconds. The native frame count is `ceil((samples+512)/441)`:
tail frames are preserved, so output extends beyond the supplied sample duration.
The picker uses native five-point Hamming smoothing, local maxima including ties,
and the *unsmoothed* value threshold. This is onset detection, not beat tracking.

`analyze(pcm, {threshold})` can override the construction threshold within[0,1].
Repeated analysis reuses loaded constants/model; `dispose()` releases the session,
is idempotent and permits later reloading. Overlapping analyze/dispose calls reject.
Invalid/empty/nonfinite input rejects before download or model work. Failed model
downloads can be retried. Input audio is not modified.

AbortSignal is checked around download, frontend blocks and ONNX calls. The FFT
frontend and picker are synchronous: cancellation dispatched on that same thread
cannot interrupt them while they block. ONNX `run()` itself is not promised to be
interruptible. Use a host Worker for responsiveness; Worker execution is not yet a
tested platform claim. Keep model/session ownership inside that worker.

## Verification and limits

Run `node --test js/tests/*.test.js` for contract, integrity, failure/retry,
reuse/disposal, input and native picker tests. The delivery browser receipt tests
this actual entry with Chromium/ORT-Web1.23.2 against an independently loaded
unpatched PyTorch pipeline. Source-copy installation and canonical PCM are the
tested route; file decoding, downmix/resampling, mobile, Firefox/Safari, WebGPU,
streaming and arbitrary chunk equivalence are not established here.

Code, model and DSP assets are MIT; retain [third-party notices](THIRD_PARTY_NOTICES.md).
See the model card for upstream training provenance and the DDC citation.
