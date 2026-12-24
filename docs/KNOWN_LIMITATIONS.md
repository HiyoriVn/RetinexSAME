# Known Limitations & Failure Cases

## 1. Missing External Assets (Blocked Items)
1. **Trained V4 Checkpoint (`V4_best_z.pth`):** Not present in the environment. Place the verified file (SHA256 `fdd3c73bca95bd092cb1c9798eae9addf30e26cc6c7bc4774a829fd6224b29fe`) in `models/checkpoints/V4_best_z.pth` before Monday's live defense.
2. **Authoritative SAME V2.1 D04 Source:** Not present in the workspace. Currently running a transparent Reference Prototype in `algorithms/same_adapter.py`. Bind the original research file via `authoritative_source_path` in `configs/algorithms.json` once available.
3. **Authoritative Competition Evaluator Script:** Parity against external evaluator code could not be executed because the external script was not supplied. `core/metrics.py` implements the exact documented Lab L `[0,1]` / `ddof=0` / upper-left AG specification.
4. **CUDA Execution:** Tested on CPU only in this remote Linux VM (no NVIDIA GPU attached). CUDA code path (`DeviceManager.resolve_device`, `RetinexformerAdapter.infer`) is implemented and guarded by automatic fallback, and should be smoke-tested on the target Windows GPU laptop before the defense.

## 2. Algorithmic & Practical Failure Cases
- **Extreme Sensor Noise / Pitch-Black Regions:** Without a denoised neural backbone (e.g., running `Identity + SAME D04`), CLAHE (`clip=6`) and fine-scale detail amplification will amplify dark sensor noise. Always pair SAME D04 with trained Retinexformer V4 weights for real low-light photography.
- **High-Resolution Images on CPU:** Running `RetinexFormer` on 4K images on CPU can take tens of seconds. Use a CUDA GPU or resize/crop for rapid interactive demos.
- **Z-Reference Interpretation:** Z-Reference depends on fixed reference mean/std statistics in `configs/metrics_reference.json` and must not be equated with official competition leaderboard Z unless those exact reference statistics are confirmed.
- **V6 Not Yet Implemented:** V6 is intentionally exposed only as a non-functional plugin slot until its actual source and checkpoint are validated.
