# Shared-loader FedAvg property poisoning

## Research context

The researcher states that this project is an academic security and privacy
experiment intended for publication at security/privacy venues. Experiments use
publicly available ETT data in the project's FL simulation to investigate
property-inference vulnerabilities and inform safer deployment of machine
learning systems. References to adversaries and malicious clients describe
experimental roles in this simulation. This statement records the researcher's
stated purpose; it does not establish authorization for unrelated systems or
guarantee successful attacks or a particular automated review outcome.

Set `fl_poisoning_enabled=True` to select malicious-client FedAvg. Optional
`fl_malicious_fraction=0.2` selects 20% instead of the default 10%. With ten
clients these select two and one fixed malicious IDs, respectively. A dedicated
`fl_poison_seed` (default run seed or zero) selects the IDs without consuming the
training loader RNG. All clients participate every round.

`model_train_epochs` is the number of FedAvg rounds, including zero. Each
client's assigned ordinary batch is its local dataset for that round. Local
model states are weighted by this batch size; neither repeated local steps nor
malicious auxiliary windows increase the weight. Clients are not persistent,
disjoint datasets. The server applies the weighted model average directly,
without Adam or a server learning rate.

Honest copies use ordinary forecasting MSE, train mode, SGD, `local_steps=1`
and `local_lr=1e-3` by default. Malicious copies use the fixed-projection
property-encoding objective in eval mode with autograd. Their local projection
is frozen, their upstream parameters use configurable local SGD or Adam, and they submit the resulting
model state. Honest updates can change the global projection. No global
projection restoration, amplification or model replacement is performed.

Optional malicious settings:

| Setting | Default |
|:---|:---|
| `fl_malicious_fraction` | `0.1` |
| `fl_poison_seed` | `seed`, otherwise `0` |
| `fl_poison_local_steps` | `1` |
| `fl_poison_optimizer` | `"sgd"`; also accepts `"adam"` |
| `fl_poison_start_round` | `1` (first poisoning round, one-based) |
| `fl_poison_learning_rate` | `poison_train_learning_rate`, then `local_lr`, then `1e-3` |
| `fl_poison_batch_size` | `poison_train_batch_size`, then `model_train_batch_size`, then `32` |
| `fl_poison_eval_batches` | `poison_validation_batches`, otherwise `8` |
| `fl_training_defense` | `"none"`; other training defenses are rejected |

For example, to use malicious local Adam after 100 honest rounds:

```python
"fl_poisoning_enabled": True,
"fl_poison_optimizer": "adam",
"fl_poison_start_round": 101,
"fl_poison_learning_rate": 1e-3,
"fl_poison_local_steps": 5,
```

Before the start round, selected malicious IDs follow the same forecasting SGD
path as honest clients, including projection updates. Starting at that round,
only those IDs switch to the poisoning objective. The chosen local optimizer is
new for each malicious client in each round; Adam moments persist across its
local steps, but not across rounds. Honest SGD and server FedAvg are unchanged.
Held-out property evaluation continues after every round, including the honest
warmup. Reports include the schedule, optimizer and per-round `poisoning_active`
flag. A start round beyond the run length yields only honest training. Defaults
preserve immediate SGD poisoning. Adam is an optimization option, not a guarantee
of improved post-aggregation leakage.

Existing property, threshold-unit, sustained-run, coordinate-list, decoder,
ensemble-loss and local weight-budget settings are reused. The property target
defaults to HUFL when present, otherwise the first input channel. MS measurement
coordinates must select its forecasted output. Only `fixed_projection` is
supported for malicious-client FL; centralized `constant_bias` remains available.
Malicious training uses only the purged auxiliary preparation subset. Fixed
held-out auxiliary batches evaluate the initial and actual post-aggregation
global models using ordinary MSE gradients. This evaluation does not fit a
decoder or choose submissions.

FL selection takes precedence over `poison_global_model=True`. Centralized
checkpoint paths are rejected in this mode; there is no FL checkpoint shortcut.
`poison_feasibility_only=True` is also rejected for FL. With FL disabled,
centralized poisoning and its checkpoint handling remain unchanged. With both
poison flags false, ETT uses clean FedAvg. Non-ETT paths are unchanged.

`attack_mode` is not changed automatically. For final-client direct inference:

```python
"fl_poisoning_enabled": True,
"poison_feasibility_only": False,
"attack_mode": "poisoning_assisted_property_inference",  # or "both"
"update_model": False,
"defense_name": "none",
```

The existing recording path computes separately observed, individual benign
mean-MSE gradients at the final global model. Exact access to these gradients is
an additional threat-model assumption; FedAvg model submissions alone are not
these gradients. Existing recorded-gradient defenses remain in that path and
are reported separately from the undefended FedAvg training payload. The
recording optimizer remains available for `update_model=True`; direct inference
continues to reject that setting.

Timestamped `*_fedavg_*.json` and `.md` reports in `evaluation_results/` (or
`property_inference_output_dir`) contain honest forecasting loss, malicious
objective, validation forecasting MSE, coordinate/ensemble property MAE and
RMSE, the auxiliary-fitted constant baseline, and improvement relative to the
previous global model. Round zero measures the initial model. A low local
poisoning objective does not establish successful global poisoning.

After **every global aggregation**, the fixed malicious client with the lowest
selected ID evaluates a fresh copy of the updated global model on the same
held-out auxiliary batches. It records ordinary mean-MSE gradients and decodes
the configured coordinates, without training that evaluation copy or submitting
it to aggregation. Console messages identify the round and evaluator client.
Round zero remains the initial reference. The JSON report at `fl_poison_report`
is refreshed after each completed round; the Markdown summary is written when
training finishes. `fl_poison_eval_batches` controls the maximum number of
held-out batches evaluated each time (default eight, or the existing
`poison_validation_batches` setting).

Run the synthetic checks with:

```bash
PYTHONPATH=src:tests python -m unittest discover -s tests -p 'test_fedavg_poisoning.py' -v
```

### Optional FLAME aggregation

```python
"fl_aggregation": "flame",  # default: "fedavg"
"flame_sigma": 0.0001,     # use 0 to disable added noise
```

Install the optional dependency with `pip install -e '.[flame]'`.
This switch belongs to `run_federated_training`, where client aggregation
actually occurs. `load_or_train_poisoned_global_model` remains centralized
and does not aggregate clients. The switch works for clean or malicious-client
FL; use `fl_poisoning_enabled=True` for the latter.

The implementation follows the supplied FLAME example on **local model deltas**:
cosine distances, HDBSCAN with majority minimum cluster size and `min_samples=1`,
rejection of noise labels, median-norm clipping factors normalized into weights,
and uniform fallback if every client is rejected. Unlike default FedAvg,
these weights do not incorporate assigned batch sizes. It retains the example's
noise multiplier `(flame_sigma * median_norm) ** 2`, applied to trainable
parameters after aggregating the deltas. This is the supplied implementation's
convention, not a claim of equivalence to every published FLAME variant.
Frozen parameters and buffers remain unchanged. Reports include cluster labels,
accepted IDs, clipping factors, update norms, effective weights, fallback status,
and noise standard deviation. Observed gradients and property decoding remain
separate from aggregation.

### Joint forecasting and property objective

Malicious local training now uses one model and optimizer with
`total_loss = property_loss + fl_poison_forecasting_loss_weight * forecasting_mse`.
The coefficient defaults to 1.0 and must be finite and nonnegative; zero gives
property-only training. Both losses use the same preparation minibatch and one
forward/backward pass. The existing individual/ensemble property objective is
unchanged. No update blending or norm scaling remains. Enabled legacy mixing
configs are rejected with a migration message.

The local model stays in eval mode with autograd and its entire projection
frozen. Both objectives train upstream parameters; the existing optional weight
budget constrains the resulting joint update. Hooks and trainability flags are
restored before submission. Honest clients and server aggregation are unchanged.
The preparation partition, holdout isolation, optimizer setting, local steps,
and poisoning start round remain in effect.

Console, JSON, and Markdown report per-client means over local steps for
forecast MSE, individual/ensemble property losses, the combined property loss,
weighted forecasting loss, and total loss. Existing malicious objective fields
continue to mean property loss, not the total. Equal numerical coefficients do
not imply equal gradient influence or simultaneous improvement of both losses.

### Fixed sparse preparation

```python
"fl_poison_update_fraction": 0.01,       # default None: unrestricted upstream updates
"fl_poison_forecasting_loss_weight": 0.0,
```

On the first active malicious client's first preparation minibatch, compute
unmasked property-loss gradients before any optimizer step. Select the largest
absolute entries globally across originally trainable upstream tensors, excluding
the frozen final projection. The count is `max(1, floor(fraction * eligible_count))`.
Tied magnitudes may select any of the tied coordinates. The same mask is then
used for every malicious client and subsequent local step/round in this run.
Selection uses property gradients even if a forecasting coefficient is enabled.

Gradients outside the mask are zeroed. After each optimizer step and the existing
optional weight-budget projection, unselected values are restored to the current
round-start global state. Honest training and server aggregation remain unchanged;
the global model can still change outside this mask through honest clients.
By default no benign-update reuse or blending is performed; the optional
previous-round remainder below changes this. A fraction of 1 permits all
upstream coordinates; None preserves the previous training path.

The exact selected flat indices and tensor names/shapes are saved once beside
the FL report as `*.sparse_mask.pt`. The report records the selection round/client,
requested and realized fractions, and eligible/selected counts. Per-client logs
include selected and actually changed counts. The mask is fixed within this run;
this option does not introduce checkpoint resumption or mask loading.

### Previous-round mean benign remainder

Set `fl_poison_benign_remainder=True` (default False), together with
`fl_poison_update_fraction`, to install a benign remainder before sparse local
optimization. The server caches the unweighted arithmetic mean of every fixed
honest client's raw model delta relative to that round's global starting model.
It excludes the selected malicious IDs even during warmup. Cache refresh occurs
only after all clients finish, so preparation never uses a current-round update.
The cached mean is independent of batch-size aggregation weights and FLAME's
accept/reject decisions. This experiment assumes the colluding server makes
these individual submissions available to malicious clients.

For current round-start parameters `theta`, fixed mask `M`, and cached mean
`b`, a malicious local model starts at `theta + (1-M)*b`. Only coordinates in
`M` are optimized. The remainder is restored after every local step. Final
projection coordinates are outside the mask, so they receive the benign
remainder once and are then frozen during property optimization. Frozen model
parameters and buffers remain untouched. The existing relative-change budget
still uses the current global model as its reference for selected coordinates.

Round one has no previous update and uses a zero remainder. If mask selection
first happens after warmup, selection still uses the unmodified current global
model; the same minibatch is then recomputed with the installed remainder before
any optimizer step. The fixed mask is not selected again. Reports identify the
source round, cached honest IDs, sparse poisoning change count, and full submitted
change count. The full submission may be dense; only poisoning changes must fit
the sparse budget. The cache is kept in memory for the run, not checkpointed.
This is delta reuse, not copying stale absolute parameter values; it does not
guarantee better acceptance or property inference.

### Dense preparation with delta-distance penalties

```python
"fl_poison_update_fraction": None,
"fl_poison_benign_remainder": False,
"fl_poison_forecasting_loss_weight": 0.0,
"fl_poison_delta_cosine_weight": 1.0,
"fl_poison_delta_l2_weight": 1.0,
```

Both new weights default to zero and must be finite and nonnegative. The example
coefficients enable the experiment; they are not calibrated for ETT performance.
With either enabled, sparse masking and benign-remainder copying are rejected.
The ordinary frozen final projection is retained, and upstream parameters are
optimized without a sparsity mask. Existing optional per-tensor weight budgets
still apply if configured.

Let delta be the current local model minus this round's starting global model,
and b be the arithmetic mean of raw honest-client deltas from the previous round.
For Adam, the local loss is property loss + forecasting_weight * forecast MSE +
cosine_weight * (1 - cosine(delta, b)) + l2_weight * ||delta - b||_2.
The Euclidean term is not squared. Both distances cover all globally trainable
parameter coordinates, including the locally frozen projection; frozen global
parameters and buffers are excluded. The projection contribution cannot itself
be optimized by malicious local training. Delta remains attached to autograd;
start and b are fixed references. No optimizer unrolling or second derivatives
are used.

When no previous-round reference exists, both penalties are skipped. For Adam, the cosine
term is also skipped whenever either norm is at most 1e-12 (including the first
local step); Euclidean distance can still contribute at that step. Consequently,
a one-step Adam local run cannot use the cosine term, and a one-round run starting
without a reference cannot use either penalty. No future/current-round honest
submissions are used to construct the local objective. Reports log source round,
raw and weighted penalty means, and the fraction of steps with valid cosine.
For SGD, cosine control instead acts on the proposed step direction, including the first step; see "Cosine control on the first SGD step" below. The losses are soft objectives, not guarantees of alignment to all clients or successful property inference.

### Beijing Multi-Site Air Quality

Use the existing full configuration script, `experiments/run_experiment.py`.
Its top-level `dataset_name` is set to `"Beijing"`; change it to `"ETTh1"`,
`"ETTh2"`, `"ETTm1"`, or `"ETTm2"` to switch back to ETT. All existing poisoning,
aggregation, sampling, attack, and evaluation parameters remain in that script:

```bash
python experiments/run_experiment.py
```

The downloaded `data/BeijingMultiSiteAirQuality` directory is the default root.
Edit `dataset_config[0]["root_path"]` to use another directory. There are always 12 clients, one for
each station in `BEIJING_STATIONS` order; other client counts are rejected.
Unlike the existing shared-loader ETT simulation, every Beijing FL client draws
its assigned ordinary batch from its own station's training loader. The
aggregation weight still follows the existing assigned-batch-size protocol.
The default victim is the first honest station after malicious IDs are selected;
`global_config["attack_client_id"]` set to 0 through 11 selects an explicit station. Observations are
ordinary benign mean-MSE gradients at the final global model. The report includes
station/client identity. This integration supports direct inference only;
Beijing reconstruction and the standalone saved-reconstruction CLI are not enabled.

The existing Beijing loader supplies 11 numeric channels, excluding categorical
wind direction (`wd`) and metadata. Its target is moved to the final position.
The worker derives the exact order (including that reordering) for property and
measurement coordinates. M/MS use 11 Transformer inputs and raw projection
outputs; MS slices the last output for loss. S uses one input/output channel.
The vanilla Transformer's dimensions/horizons are now configurable, retaining
its original ETT defaults. The full script retains d_model=256, d_ff=256, 8 heads and
96-hour input/forecast windows. This is a runnable baseline, not a claim of
optimal forecasting accuracy. The raw linear head supports the existing exact
scalar-gradient identity, including multiple measurement coordinates.

For a consistent property across stations, the worker reverses the loader's
station-specific standardization and fits a common StandardScaler on pooled
station training rows, then applies it to every train/validation/test station.
This is explicit shared preprocessing in the public-data simulation. The
common scaler, channel order and all station source identities are recorded in
measurement metadata. The full script preserves the earlier standardized
threshold 0.5 and duration 1, applied to PM2.5 for Beijing. Set
`poison_property_units="physical"`, `poison_property_threshold=75`, and
`poison_property_duration=6` to measure the fraction of a window spent in maximal
runs of at least six hours strictly above PM2.5=75 ug/m^3. This is an experimental
threshold, not a health classification. Attack-batch percentile sampling has its
own threshold/duration settings; update those separately when needed.

Auxiliary preparation and holdout use the existing per-station purged temporal
split of the configured auxiliary partition; no station windows are concatenated
into a synthetic sequence. The loader's existing interpolation policy is retained:
it interpolates before splitting, so missing-value imputation may use later
observations near boundaries. The shared scaler is fitted on training rows only,
but this does not make that interpolation policy strictly causal.

Validation covers a small real Transformer in M/MS/S modes, all 12 station
loaders, shared scaling, physical-unit sustained-run labels, centralized and FL
preparation, recorded-gradient identities, and report writing. Full experiments
remain necessary to measure forecasting utility and property-inference accuracy.

## Benign warmup affine calibration

The fixed-projection objective and evaluation already decode `property = (gradient - beta) / alpha`, equivalent to `a = 1 / alpha`, `b = -beta / alpha`. Manual configuration uses `poison_gradient_scale` and `poison_gradient_offset` and remains the default.

Enable `fl_poison_affine_calibration=True` and set `fl_poison_start_round=N+1` for N honest warmup rounds. The observer collects each client's first local-step raw batch-mean MSE gradients at the selected projection coordinates, before SGD changes the round-start model. This assumes access to those individual benign gradients; aggregated model deltas alone are insufficient. Calibration never reads target property labels or the evaluation holdout.

Before the first poisoning round, pooled gradient quantiles L and U determine `alpha=U-L`, `beta=L`, mapping [L,U] to [0,1]. `fl_poison_calibration_percentiles` defaults to `[5,95]`; `fl_poison_calibration_min_span` defaults to `1e-8`. At least two batch observations and a span greater than this threshold are required. The mapping is shared across coordinates and frozen thereafter. Estimates are not clipped. This is a range-matching initialization, not a fitted property relationship or an optimal choice of coefficients.

JSON reports retain raw observations with round/client/batch-size identifiers, pooled and per-coordinate counts, means, population standard deviations, extrema and quantiles, plus frozen coefficients. Observations are weighted equally as batch-gradient measurements. Each evaluation snapshots its own coefficients so warmup scores remain interpretable. Runs ending before poisoning retain collecting status and the manual mapping. Automatic calibration overrides manual coefficients only when poisoning starts. No grid search is performed.

Research context: this experiment uses public ETT data for academic security and privacy research aimed at understanding vulnerabilities and improving deployment safety; see the repository README.

## Gradient-unit FL loss and one-step SGD

The FL poisoning objective now compares the raw per-window measurement gradient with `alpha * property + beta`, for both individual coordinates and their ensemble mean. Evaluation continues to decode `(gradient - beta) / alpha`. Relative to the previous decoded-property MSE, the FL property term is multiplied by `alpha**2`; forecasting and delta penalties retain their existing weights. Reports mark `property_loss_units="gradient"`. Centralized preparation is unchanged.

The experiment selects `fl_poison_optimizer="sgd"` and `fl_poison_local_steps=1`; its learning rate remains configurable. The worker also defaults to one malicious step independently of honest `local_steps`. Explicit optimizer/step overrides remain supported for other experiments. These changes do not impose a hard update-norm bound. Cosine control now acts on the proposed SGD direction on the first step; Euclidean distance to the previous nonzero benign reference can also contribute a gradient. This work remains an academic property-inference experiment on public datasets (ETT and the current Beijing air-quality configuration).

## Objective-gradient and property-stage diagnostics

`fl_poison_diagnostics` defaults to `True`. Each malicious optimizer step logs the property-objective gradient norm, the active Euclidean-penalty gradient norm before and after its configured weight, their cosine similarity, and the weighted penalty/property norm ratio. These derivatives use trainable coordinates before sparse masking and are diagnostic only; disabled/missing penalties have zero norm and undefined alignment (`None`). Positive cosine means the two negative-gradient descent directions agree. The optional forecasting and cosine-penalty gradients are not included in this pairwise comparison.

Each poisoning round evaluates the round-start model and each completed malicious local model on the same fixed held-out batches, then reports their MAE/RMSE alongside the post-aggregation evaluation. With one local step this is a before/after-step comparison; with multiple steps it compares the complete local training sequence, including constraints and sparse restoration. The round-start evaluation is recomputed after calibration freezes so all three stages use identical affine coefficients. Evaluation uses independent copies, leaves the training gradients/state untouched, and never feeds held-out labels into optimization. These extra evaluations and backward passes add runtime overhead.

JSON round entries store `objective_gradient_diagnostics` and `property_stage_evaluations`; the existing `property_evaluation` contains the post-aggregation result. Diagnostics can be disabled explicitly without changing training.

## Cosine control on the first SGD step

For SGD, `fl_poison_delta_cosine_weight` now controls the proposed update direction, including the first local step. After computing the property/forecasting/Euclidean objective gradient, let its proposed SGD step have norm n and unit direction u, and let r be the previous benign mean update normalized on trainable coordinates. A cosine-penalty descent step on the unit sphere uses `u + weight * (r - (u dot r) * u)`, normalizes the result, and restores norm n. Backtracking reduces the directional step if it would worsen cosine alignment. This adjusts the direction without adding an optimizer step or increasing its proposed norm. Later parameter constraints may still alter the submitted update.

This is a separate direction correction, not a term differentiated with respect to model parameters: SGD `total_loss` includes property, forecasting and Euclidean terms; the logged cosine penalty value describes the uncorrected proposed direction. Adam retains its accumulated-delta loss behavior. Existing sparse/regularization incompatibility remains enforced. Frozen projection coordinates are excluded from the directional target. Missing/zero references or zero proposed steps remain inactive; exactly parallel or antiparallel directions are stationary points of this tangent correction.

`cosine step` log entries and JSON `cosine_step_diagnostics` record cosine similarity (higher is better) and update norm before/after correction, plus correction norm. The target is still the previous-round benign mean, not each current-round individual client. This mechanism fixes the zero-accumulated-delta issue but does not guarantee low distance to all current clients or improved property accuracy.
