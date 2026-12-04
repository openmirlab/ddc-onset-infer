# DDC onset JavaScript entry

This native ES-module entry owns the DDC frontend, verified ONNX execution and
native music peak picking. The host supplies ONNX Runtime and canonical finite
mono float32 PCM at **44,100 Hz**. No npm publication or Python-to-JS bridge is
required. Model difficulty is fixed to CHALLENGE; music threshold defaults to0.20.

## Source-copy installation

The maintained Git repository is private. Public consumers use the sanitized,
versioned `source.tar.gz` in `openmirlab/ddc-onset-onnx`, not private Git credentials.
The HF model card and delivery receipt specify its immutable revision and SHA256.
Set `SOURCE_REVISION` to that published source revision, verify the listed digest,
then extract outside any existing checkout:

```sh
curl -fL "https://huggingface.co/openmirlab/ddc-onset-onnx/resolve/${SOURCE_REVISION}/source.tar.gz" -o source.tar.gz
sha256sum source.tar.gz
mkdir ddc-source
tar -xzf source.tar.gz -C ddc-source
mkdir -p public/vendor/ddc-onset
cp -R ddc-source/js/. public/vendor/ddc-onset/
npm install onnxruntime-web@1.23.2
mkdir -p public/ort
cp node_modules/onnxruntime-web/dist/ort-wasm* public/ort/
```

Serve `public/` using HTTP localhost or HTTPS. A bundler may instead import the
whole `js/` directory; keep its adjacent modules and notices. `index.d.ts` supplies
types. Python installation is independent and does not install this browser entry.

```js
import * as ort from 'onnxruntime-web';
import { createDDCOnset } from './vendor/ddc-onset/index.js';

ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = 1;
// Use the immutable model/frontend URLs and SHA256 values from the model card.
const detector = createDDCOnset({ ort, model, frontend });
const result = await detector.analyze(pcm44100, { signal });
console.log(result.onsets); // input-relative seconds
await detector.dispose();
```

Publication defaults are installed after the immutable artifact revision is known.
Until then the explicit `model` and `frontend` arguments are required; no unpublished
URL is represented as a working default. Each asset is `{url,sha256}`; custom URLs
must provide matching SHA256. Corruption rejects before model creation.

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
