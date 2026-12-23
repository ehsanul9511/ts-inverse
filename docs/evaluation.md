# Reports and checkpoints

The launcher writes timestamped JSON and Markdown reports to `outputs/evaluation_results/`. Smoke results use `outputs/smoke/evaluation_results/`. Use `--output-dir PATH` to choose another root. Existing results in the original evaluation_results/ and reconstructions/ directories are left in place.

The FL report records design, clients, warmup statistics, per-round forecasting validation MSE and property estimates on fixed held-out auxiliary batches. The final client property report measures separately recorded client gradients. Compare MAE and RMSE with the constant baseline on the same batches. Check signed bias and coordinate errors. Comparisons across the calibration boundary require the same decoder. See [the FL guide](fedavg_property_poisoning.md) for local and aggregate diagnostics.

The active FL preset starts from model initialization. It requires no files from models/. Centralized preparation can train a new checkpoint or load a matching one. Its identity includes source paths and timestamps, so a copied checkpoint can be rejected after a move. Keep old checkpoints separate and regenerate when identities differ. Do not bypass validation.

Optional reconstruction workflows write batch artifacts under reconstructions/ within the selected output directory. See [reconstruction evaluation](../src/pi_eval/README.md). TS2Vec trains its reference encoder when no matching cache exists. The default cache is in outputs/cache/_evaluation/ and an explicit ts2vec_checkpoint can override it. The optional catch22 metric requires the metrics extra. Auxiliary and gradient caches also live under outputs/cache/. Old data/_evaluation/ files stay local. Regenerate caches after switching input locations or model settings.
