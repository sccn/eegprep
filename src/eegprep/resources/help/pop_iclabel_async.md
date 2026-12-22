POP_ICLABEL_ASYNC - Classify independent components with ICLabel from an awaitable call.

Usage:

    EEG = await pop_iclabel_async(EEG)
    EEG = await pop_iclabel_async(EEG, 'default')
    EEG, command = await pop_iclabel_async(EEG, 'default', return_com=True)

Inputs and results are the same as POP_ICLABEL: `EEG`, `icversion`, `gui`,
`renderer`, `engine`, and `return_com`. The history command is
`EEG = await pop_iclabel_async(EEG, 'default');`, and it replays in
`eegprep-console` with `await`. In the GUI and console session that form stays in `ALLCOM`,
while the dataset's own history records `EEG = pop_iclabel(EEG, 'default');`, so a saved
`.set` file replays in MATLAB EEGLAB, which has no `await`.

Behavior:

- Use it in Pyodide/Emscripten, where the synchronous `pop_iclabel` and `iclabel`
  raise `RuntimeError` because Open Neural Network Exchange (ONNX) Runtime Web is asynchronous.
- On native Python it runs the same `onnxruntime` network as `pop_iclabel`, so it needs
  the `iclabel` extra (`pip install "eegprep[iclabel]"`) there as well.
- `engine='matlab'` and `engine='octave'` are not available under Pyodide/Emscripten.
- In `eegprep-console` and the GUI the result is committed to the shared session only if the
  selected dataset is unchanged while the call is running; otherwise a `RuntimeError` reports
  the discarded result. A Save that assigns a new file name or path, such as the first Save of a
  dataset, counts as a change and discards the result; marking the dataset saved alone does not.

Browser host contract:

Before the first call, the host page must set `globalThis.eegprep_iclabel_web` to an object
with one method and one property, and EEGPrep runs the network through it:

    run(imageData, imageShape, psdmedData, psdmedShape, autocorrData, autocorrShape)
    modelBytes

- Each `*Data` argument is a flat `Float32Array` and each `*Shape` argument is an array of integers.
- The shapes are `[N, 1, 32, 32]` for `image` and `[N, 1, 1, 100]` for `psdmed` and `autocorr`.
  `N` is four times the number of components, because ICLabel classifies four augmented copies of each.
- `run` returns a `Promise` that resolves to the flat `Float32Array` of the network output named
  `output`: seven class scores for each of the `N` rows, row after row. A NaN or infinite value
  raises a `RuntimeError`.
- The network inputs are named `image`, `psdmed`, and `autocorr`.
- `modelBytes` is the `Uint8Array` of the model that `run` uses. Before every call EEGPrep compares
  its SHA-256 digest with the packaged `iclabel_int8.onnx` and raises a `RuntimeError` naming both
  digests when they differ.

In the EEGPrep source repository, `tools/pyodide/iclabel_web_bridge.mjs` (`createIcLabelWebBridge`)
is the reference implementation: it creates one `onnxruntime-web` session from the bytes of the
packaged `iclabel_int8.onnx`, the 8-bit network meant for the browser.
The bridge runs on one thread unless the host passes `numThreads` in its options argument or has already set
`ort.env.wasm.numThreads` itself, which the bridge then leaves alone; ONNX Runtime Web reads that
count once, when its WebAssembly backend starts, so a host that already created another session decides it.
A host may run Pyodide in a Web Worker to keep the page responsive.
If no bridge is registered, the call raises an error that names it.

The largest absolute probability difference between the browser and native
networks was 0.01346 across 2,526 components. A class needs at least 20 components
and at least 0.95 agreement on both the top label and the default keep or reject
decision for verification. The results were
Brain (588, verified), Muscle (311, verified), Eye (92, verified),
Heart (2, unverified), Line Noise (176, verified),
Channel Noise (295, verified), and Other (1062, verified).

See also: POP_ICLABEL
