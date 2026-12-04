# DDC onset source snapshot

This sanitized snapshot exposes the maintained DDC inference source, verified ONNX
export tool, generated percussion regression and JavaScript entry. The maintained
repository's historical recordings and their derived fixtures are excluded.
The source commit and this archive's SHA256 remain in the HF model card/receipt;
the archive contains no Git history. The maintained repository is now public:
https://github.com/openmirlab/ddc-onset-infer .

The model is Chris Donahue's PyTorch port of Dance Dance Convolution, by Donahue,
Lipton and McAuley (ICML2017): https://github.com/chrisdonahue/ddc_onset
Original source: `d02aad36297a90e00848c32f6492fad1b43b7912`. Code and bundled native
checkpoints retain MIT. The browser ONNX and exact algorithmic frontend constants
are separate immutable HF artifacts.

The archive's top-level directory is `ddc-onset-source/`. Install native Python
inference from that extracted directory with `pip install .`.
It accepts finite mono float32 arrays at44100Hz; use the Python README/API docs
from the upstream project for advanced processor behavior. Existing model default
CHALLENGE difficulty and music onset threshold0.20 are preserved.

For verified export, install tool dependencies with `pip install '.[onnx]'`, then:

```sh
python tools/export_onnx.py exported-artifacts
```

The default comparison uses original deterministic generated percussion and real
zero-valued silence, with nonempty onset output on the percussion. Supply audio
paths after the output directory to add independent native comparisons. Optional
`--fixture-cache` accepts the documented licensed librosa sources and expands
verification to the original selected real-music cases. Export failure leaves
an existing accepted destination unchanged.

See `js/README.md` for JavaScript installation and usage. No npm package publication
or Git credentials are necessary for that source-copy route. The host
owns media decoding/downmix/resampling; the entry owns frontend/model/peak picking.
