#!/usr/bin/env python3
"""Compare elevated-load and coincident elevated-load fractions in saved tensors.

Requires numpy and torch; baseline additionally uses installed ts_inverse.datahandler.
Pass --root-path /path/to/ETT-small to enable 10 validation-batch draws.
Requires the same CSV and preprocessing used by the attack. Example:
  python ett_property_tables.py reconstruction.pt --thresholds 0 .5 1 1.5 2

Expected dictionary keys: original_data, reconstructed_data.
Accepts [B,T,C], [T,C], [num_batches,B,T,C], or lists of [B,T,C]
 tensors (including unequal batch sizes). Each window is processed separately.
All percentages are means of per-window fractions, p(X)=mean_i q(x_i).
No sample/channel matching, normalization, smoothing, or rescaling is performed.
Batch-level properties do not require corresponding sample order.
Thresholds are in saved tensor units, applied identically to both datasets.
Coincidence means at least k selected channels exceed the threshold at each
step. The particular elevated channels may change within a sustained run.
"""
import argparse
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np

ETT_CHANNELS = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']


def windows(value, name):
    import torch
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f'{name} is empty')
        return np.concatenate([windows(v, name) for v in value], axis=0)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f'{name} must contain tensors')
    a = value.detach().cpu().to(torch.float64).numpy()
    if a.ndim == 2:
        a = a[None]
    elif a.ndim == 4:
        a = a.reshape(-1, *a.shape[-2:])
    if a.ndim != 3 or any(s == 0 for s in a.shape):
        raise ValueError(f'{name}: expected nonempty [B,T,C], got {a.shape}')
    if not np.isfinite(a).all():
        raise ValueError(f'{name} contains NaN/Inf')
    return a


def run_fractions(mask, minimum):
    """[B,T] boolean mask -> [B] fraction in maximal runs of length >= minimum."""
    result = np.zeros(mask.shape[0], dtype=float)
    for i, row in enumerate(mask):
        edges = np.diff(np.r_[False, row, False].astype(np.int8))
        lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
        result[i] = lengths[lengths >= minimum].sum() / len(row)
    return result


def evaluate_property_observation(model, design, baseline, batch_number, original_dy_dx,
                                  batch_inputs, batch_targets, input_marks, target_marks, *, log=print):
    """Decode/check an observed MSE gradient; log accepts a print-like callback."""
    import torch
    import torch.nn.functional as F
    strategy = design.get("strategy", "constant_bias")
    coordinates = design.get("coordinates", [design.get("coordinate")])
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    name = design["weight_name"]
    if names != design["parameter_names"] or len(original_dy_dx) != len(names):
        raise ValueError("Recorded gradient ordering does not match poisoned-model parameters.")
    gradient = original_dy_dx[names.index(name)]
    weight = dict(model.named_parameters())[name]
    if gradient is None or gradient.shape != weight.shape or not torch.isfinite(gradient).all():
        raise ValueError(f"Missing, incompatible or non-finite recorded gradient for {name}.")
    K = 1 if design["features"] == "MS" else len(design["channels"])
    # The attack observation is only these recorded scalars. No client data,
    # recomputed gradient or ground-truth label enters this decoding step.
    scalars = np.array([gradient[k, j].item() for k, j in coordinates])
    if strategy == "constant_bias":
        individual = K * scalars / (2 * design["C"])
    else:
        individual = (scalars - design["beta"]) / design["alpha"]
    estimate = float(individual.mean())

    projection = dict(model.named_modules())[name.rsplit('.', 1)[0]]
    captured = []
    handle = projection.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            x = batch_inputs.to(device=weight.device, dtype=weight.dtype)
            y = batch_targets.to(device=weight.device, dtype=weight.dtype)
            horizon, history = design["pred_len"], design["label_len"]
            decoder = torch.cat([x[:, x.shape[1] - history:], x.new_zeros(len(x), horizon, x.shape[2])], dim=1)
            output = model(x, input_marks.to(weight.device), decoder,
                           target_marks.to(weight.device))
            output = output[0] if isinstance(output, (tuple, list)) else output
            if len(captured) != 1:
                raise ValueError("Expected one final projection invocation for client evaluation.")
            hidden = captured[0][:, -horizon:]
            raw = output[:, -horizon:]
            if not torch.allclose(raw, F.linear(captured[0], projection.weight, projection.bias)[:, -horizon:], rtol=1e-5, atol=1e-6):
                raise ValueError("Client forecast is not the raw final linear projection.")
            output = raw[..., -1:] if design["features"] == "MS" else raw
            if output.shape != y.shape:
                raise ValueError("Recorded targets do not match client forecast loss slicing.")
            values = x[..., design["property_channel"]]
            if design["threshold_units"] == "physical" and design["scale"]:
                c = design["property_channel"]
                values = values * design["scaler_scale"][c] + design["scaler_mean"][c]
            if not torch.isfinite(values).all():
                raise ValueError("Non-finite client property inputs.")
            phi = run_fractions((values > design["threshold"]).cpu().numpy(), design["duration"])
            truth = float(phi.mean())
            details = []
            for q, (k, j) in enumerate(coordinates):
                ell = 0 if design["features"] == "MS" else k
                h = hidden[..., j]
                raw_analytic = ((2.0 / K) * ((output[..., ell] - y[..., ell]) * h).mean(dim=1)).mean().item()
                if strategy == "constant_bias":
                    if torch.count_nonzero(projection.weight[k]).item() or projection.bias[k].item() != projection.bias.new_tensor(design["C"]).item():
                        raise ValueError("Client model does not retain the constant-bias measurement row.")
                    analytic = K * raw_analytic / (2 * design["C"])
                else:
                    analytic = (raw_analytic - design["beta"]) / design["alpha"]
                if not np.isclose(scalars[q], raw_analytic, rtol=1e-4, atol=1e-5) or not np.isclose(individual[q], analytic, rtol=1e-4, atol=1e-5):
                    raise ValueError(f"Recorded client gradient identity failed at [{k}, {j}] in batch {batch_number}; check model state, data and defenses.")
                detail = {"coordinate": [k, j], "gradient_scalar": float(scalars[q]),
                          "estimate": float(individual[q]), "raw_analytic_gradient": raw_analytic,
                          "analytic_measurement": analytic, "feature_average": h.mean().item(),
                          "raw_identity_error": abs(float(scalars[q]) - raw_analytic),
                          "identity_error": abs(float(individual[q]) - analytic),
                          "signed_error": float(individual[q]) - truth}
                if strategy == "constant_bias":
                    detail["target_correction"] = (y[..., ell] * h).mean().item() / design["C"]
                details.append(detail)
    finally:
        handle.remove()
        model.train(was_training)
    row = {"batch": batch_number, "batch_size": len(batch_inputs), "estimate": estimate,
           "true_property": truth, "per_window_true_property": phi.tolist(),
           "signed_error": estimate - truth, "absolute_error": abs(estimate - truth),
           "constant_error": abs(baseline - truth),
           "measurements": details,
           "identity_error": max(d["identity_error"] for d in details)}
    if len(coordinates) > 1:
        row.update({"coordinates": coordinates, "gradient_scalars": scalars.tolist(),
                    "individual_estimates": individual.tolist()})
    else:
        row["gradient_scalar"] = float(scalars[0])
    log(f"Client property batch {batch_number}: original={truth:.6f}, estimate={estimate:.6f}, "
                      f"absolute error={row['absolute_error']:.6f}, measurements={individual.tolist()}")
    return row


def save_client_property_inference_report(config, preparation, rows_by_batch, *, reconstruction_run_dir=None, log=print):
    """Write JSON/Markdown from explicit batch results; return (JSON path, report)."""
    design = preparation["design"]
    coordinates = design.get("coordinates", [design.get("coordinate")])
    rows = [rows_by_batch[k] for k in sorted(rows_by_batch)]
    report = {"evaluation": "recorded_client_gradients", "design": design, "config": config,
              "constant_property_baseline": preparation["constant_property_baseline"], "results": []}
    for size in sorted({row["batch_size"] for row in rows}):
        batch_rows = [row for row in rows if row["batch_size"] == size]
        errors = np.array([row["signed_error"] for row in batch_rows])
        result = {"batch_size": size, "batches": len(batch_rows), "rows": batch_rows,
                  "mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt(np.square(errors).mean())),
                  "bias": float(errors.mean()),
                  "constant_mae": float(np.mean([row["constant_error"] for row in batch_rows]))}
        if len(coordinates) > 1:
            errors_by_coordinate = np.array([[d["signed_error"] for d in row["measurements"]] for row in batch_rows])
            result["coordinate_summary"] = [
                {"coordinate": q, "mae": float(np.abs(errors_by_coordinate[:, i]).mean()),
                 "rmse": float(np.sqrt(np.square(errors_by_coordinate[:, i]).mean())),
                 "bias": float(errors_by_coordinate[:, i].mean())} for i, q in enumerate(coordinates)]
            result["coordinate_summary"].append({"coordinate": "ensemble", **{key: result[key] for key in ['mae', 'rmse', 'bias']}})
            matrix = [[None for _ in coordinates] for _ in coordinates]
            for i in range(len(coordinates)):
                for j in range(len(coordinates)):
                    if len(batch_rows) > 1 and np.ptp(errors_by_coordinate[:, i]) > 0 and np.ptp(errors_by_coordinate[:, j]) > 0:
                        value = float(np.corrcoef(errors_by_coordinate[:, i], errors_by_coordinate[:, j])[0, 1])
                        matrix[i][j] = value if np.isfinite(value) else None
            result["signed_error_correlation"] = {"coordinates": coordinates, "matrix": matrix}
        report["results"].append(result)
    if config.get("attack_mode") == "both":
        comparison = []
        for result in report["results"]:
            for method, key in [("direct_property_inference", "signed_error"),
                                ("gradient_inversion", "reconstruction_signed_error")]:
                errors = np.array([row[key] for row in result["rows"]])
                comparison.append({"batch_size": result["batch_size"], "method": method,
                                   "batches": len(errors), "mae": float(np.abs(errors).mean()),
                                   "rmse": float(np.sqrt(np.square(errors).mean())), "bias": float(errors.mean())})
        report["method_comparison"] = comparison
        report["reconstruction_run_dir"] = str(reconstruction_run_dir)
    root = Path(config.get("property_inference_output_dir") or Path(__file__).resolve().parents[2] / "evaluation_results")
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d_%H%M%S_%f%z")
    path = root / f"{config['dataset']}_client_property_{stamp}.json"
    path.write_text(json.dumps(report, indent=2, default=str) + '\n')
    lines = [f"# Client property inference: {config['dataset']} ({design.get('strategy', 'constant_bias')})", "",
             "Direct estimates use recorded client gradients only. Client inputs/targets provide ground truth and numerical identity checks; no client-data calibration is performed.", ""]
    if config.get("attack_station") is not None:
        lines += [f"Target client: {config['attack_client_id']}; station: {config['attack_station']}.", "",
                  "The property uses the channel order and shared training-fitted scaler in the measurement design.", ""]
    if config.get("attack_mode") == "both":
        lines += ["## Direct inference versus gradient inversion", "",
                  "Both methods use the same recorded client batches and poisoned model states. The inversion estimate is the exact configured property measured in the reconstructed inputs. Errors are fractions, not time-series reconstruction MSE.", "",
                  "| Batch | Batch size | Original property | Direct estimate | Reconstruction property | Direct absolute error | Inversion absolute error |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            lines.append(f"| {row['batch'] + 1} | {row['batch_size']} | {row['true_property']:.6f} | {row['estimate']:.6f} | {row['reconstruction_estimate']:.6f} | {row['absolute_error']:.6f} | {row['reconstruction_absolute_error']:.6f} |")
        lines += ["", "| Batch size | Method | Batches | Property MAE | Property RMSE | Signed bias |",
                  "|---:|:---|---:|---:|---:|---:|"]
        for result in report["method_comparison"]:
            lines.append(f"| {result['batch_size']} | {result['method']} | {result['batches']} | {result['mae']:.6f} | {result['rmse']:.6f} | {result['bias']:+.6f} |")
        lines.append("")
    tables = poison_feasibility_batch_tables(report)
    tables[0] = "## Recorded client batches: original property versus gradient estimate"
    tables = [line.replace('held-out batches', 'client batches') for line in tables]
    lines += tables
    lines += ["## Aggregate errors", "", "| Batch size | Batches | MAE | RMSE | Bias | Auxiliary constant MAE |",
              "|---:|---:|---:|---:|---:|---:|"]
    for result in report['results']:
        lines.append(f"| {result['batch_size']} | {result['batches']} | {result['mae']:.6f} | {result['rmse']:.6f} | {result['bias']:+.6f} | {result['constant_mae']:.6f} |")
    lines += ["", "## Measurement diagnostics", "", "| Batch | Coordinate | Raw gradient | Analytical gradient | Decoded estimate | Analytical estimate | Identity error |",
              "|---:|:---|---:|---:|---:|---:|---:|"]
    for row in rows:
        for d in row['measurements']:
            lines.append(f"| {row['batch'] + 1} | {d['coordinate']} | {d['gradient_scalar']:.8g} | {d['raw_analytic_gradient']:.8g} | {d['estimate']:.6f} | {d['analytic_measurement']:.6f} | {d['identity_error']:.3e} |")
    lines += ["", "## Preparation and run settings", "", "```json", json.dumps({"design": design, "config": config}, indent=2, default=str), "```", ""]
    path.with_suffix('.md').write_text('\n'.join(lines))
    log("Client property inference report:", path.with_suffix('.md'))
    return path, report


def poison_feasibility_batch_tables(report):
    """Render individual held-out observations before aggregate diagnostics."""
    multi = "coordinates" in report["design"]
    if report["design"].get("strategy", "constant_bias") == "fixed_projection":
        formula = "(gradient - beta) / alpha"
    else:
        formula = "K × gradient / (2 × C)"
    if multi:
        estimate_description = ("The estimate is the arithmetic mean of the individually decoded gradients: "
                                f"mean({formula}), in coordinate order {report['design']['coordinates']}.")
    else:
        estimate_description = f"The estimate uses only the selected gradient scalar: {formula}."
    lines = ["## Held-out batches: original property versus gradient estimate", "",
             "Batch size is the number of input windows in one client gradient. Each row below is one separately computed batch gradient.", "",
             "The original property is the mean of the exact per-window property values in that batch. "
             + estimate_description, "",
             "Property values and errors are fractions: 0.25 means 25%; an error of 0.03 means 3 percentage points. "
             "A positive signed error means overestimation. Batch numbers start at 1 within each batch size.", ""]
    for result in report["results"]:
        gradient_column = "Gradient scalars (coordinate order)" if multi else "Gradient scalar"
        lines += [f"### Batch size {result['batch_size']}: {len(result['rows'])} held-out batches", "",
                  f"| Batch | Original property | Gradient estimate | Estimate − original | Absolute error | {gradient_column} |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for row in result["rows"]:
            original, estimate = row["true_property"], row["estimate"]
            gradient_text = ("[" + ", ".join(f"{g:.8g}" for g in row["gradient_scalars"]) + "]"
                             if multi else f"{row['gradient_scalar']:.8g}")
            lines.append(f"| {row['batch'] + 1} | {original:.6f} | {estimate:.6f} "
                         f"| {estimate - original:+.6f} | {abs(estimate - original):.6f} "
                         f"| {gradient_text} |")
        lines.append("")
        if multi:
            lines += ["Individual coordinates and ensemble (errors in property fractions):", "",
                      "| Coordinate | MAE | RMSE | Signed bias |", "|:---|---:|---:|---:|"]
            for row in result["coordinate_summary"]:
                lines.append(f"| {row['coordinate']} | {row['mae']:.6f} | {row['rmse']:.6f} | {row['bias']:+.6f} |")
            correlation = result["signed_error_correlation"]
            labels = [str(q) for q in correlation["coordinates"]]
            lines += ["", "Pairwise signed estimation-error correlations (undefined when insufficient or constant):", "",
                      "| Coordinate | " + " | ".join(labels) + " |",
                      "|:---|" + "---:|" * len(labels)]
            for label, values in zip(labels, correlation["matrix"]):
                cells = ["undefined" if value is None else f"{value:.6f}" for value in values]
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
            lines += ["", "Averaging is not assumed to improve accuracy; compare the individual and ensemble errors above.", ""]
    return lines


def comparison(x, y, thresholds, duration, channels, k):
    result = []
    for threshold in thresholds:
        a = (x[:, :, channels] > threshold).sum(axis=-1) >= k
        b = (y[:, :, channels] > threshold).sum(axis=-1) >= k
        result.append((100 * run_fractions(a, duration).mean(),
                       100 * run_fractions(b, duration).mean()))
    return result


def table(title, rows, thresholds, error=False):
    lines = [title, '', '| Channel / condition | ' + ' | '.join(f'{t:g}' for t in thresholds) + ' |',
             '|---|' + '---:|' * len(thresholds)]
    for label, values in rows:
        cells = ([f'{abs(a-b):.2f}' for a, b in values] if error else
                 [f'{a:.2f} -> {b:.2f}' for a, b in values])
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def sample_validation_batches(args, shape):
    """Use project preprocessing, including the scaler fitted on training data."""
    from ts_inverse.datahandler import get_ett_dataset
    _, datasets, _ = get_ett_dataset(
        dataset=args.dataset, root_path=str(args.root_path),
        data_path=args.data_path, seq_len=shape[1],
        label_len=args.label_len, pred_len=args.pred_len,
        features=args.features, target=args.target, scale=args.scale,
        timeenc=0, freq='h' if args.dataset.startswith('ETTh') else 't',
    )
    # The ETT validation dataset includes seq_len training lookback rows.
    # Skip them so every baseline input lies wholly inside validation.
    candidates = [(d, i) for d in datasets
                  for i in range(shape[1], len(d), args.baseline_stride)]
    if len(candidates) < shape[0]:
        raise ValueError(f'Only {len(candidates)} eligible validation windows for '
                         f'a baseline batch of {shape[0]}. Reduce --baseline-stride.')
    rng = np.random.default_rng(args.baseline_seed)
    batches = []
    for _ in range(args.baseline_draws):
        chosen = rng.choice(len(candidates), size=shape[0], replace=False)
        batch = np.stack([np.asarray(candidates[j][0][candidates[j][1]][0],
                                    dtype=np.float64) for j in chosen])
        if batch.shape != shape or not np.isfinite(batch).all():
            raise ValueError(f'Validation input must be finite with shape {shape}; '
                             f'got {batch.shape}. Check loader feature selection.')
        batches.append(batch)
    return batches, len(candidates)


def baseline_results(x, y, batches, thresholds, duration, conditions):
    """Return unrounded property metrics, including gains (None for zero baseline error)."""
    rows = []
    for label, channels, k in conditions:
        paired = np.asarray(comparison(x, y, thresholds, duration, channels, k))
        original, reconstructed = paired[:, 0], paired[:, 1]
        random_values = np.asarray([
            [v[1] for v in comparison(x, b, thresholds, duration, channels, k)]
            for b in batches])
        # Average absolute errors, NOT absolute error of the average prediction.
        errors = np.abs(random_values - original[None, :])
        for j, threshold in enumerate(thresholds):
            attack_error = abs(original[j] - reconstructed[j])
            baseline_error = errors[:, j].mean()
            rows.append(dict(
                condition=label, threshold=threshold,
                original=original[j], reconstructed=reconstructed[j],
                random_mean=random_values[:, j].mean(),
                random_std=random_values[:, j].std(ddof=1),
                attack_error=attack_error, baseline_error=baseline_error,
                baseline_std=errors[:, j].std(ddof=1),
                error_reduction=(100 * (1 - attack_error / baseline_error)
                                 if baseline_error > 0 else None),
            ))
    return rows


def format_baseline_table(rows):
    lines = ['### Comparison with random validation batches', '',
             '| Channel / condition | Threshold | Original % | Recon % | Random % (mean ± SD) | Recon error (pp) | Random error (mean ± SD, pp) | Error reduction % |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        gain = f"{row['error_reduction']:.2f}" if row['error_reduction'] is not None else 'N/A'
        lines.append(
            f"| {row['condition']} | {row['threshold']:g} | {row['original']:.2f} | "
            f"{row['reconstructed']:.2f} | {row['random_mean']:.2f} ± {row['random_std']:.2f} | "
            f"{row['attack_error']:.2f} | {row['baseline_error']:.2f} ± {row['baseline_std']:.2f} | {gain} |"
        )
    return '\n'.join(lines)


def baseline_table(x, y, batches, thresholds, duration, conditions):
    return format_baseline_table(baseline_results(x, y, batches, thresholds, duration, conditions))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('filepath', type=Path)
    parser.add_argument('--thresholds', nargs='+', type=float, default=[0, .25, .5, .75, 1, 1.5, 2])
    parser.add_argument('--durations', nargs='+', type=int, default=[1, 3])
    parser.add_argument('--channel-names', nargs='+', default=ETT_CHANNELS)
    parser.add_argument('--coincident-channels', nargs='+', default=['HUFL', 'MUFL', 'LUFL'])
    parser.add_argument('--min-channels', type=int, default=2)
    parser.add_argument('--output', type=Path, help='Optional Markdown report path')
    parser.add_argument('--root-path', type=Path, help='ETT CSV directory; enables validation baseline')
    parser.add_argument('--dataset', choices=['ETTh1','ETTh2','ETTm1','ETTm2'], default='ETTh1')
    parser.add_argument('--data-path', help='CSV filename, default <dataset>.csv')
    parser.add_argument('--label-len', type=int, default=48)
    parser.add_argument('--pred-len', type=int, default=96)
    parser.add_argument('--features', choices=['M','MS','S'], default='M')
    parser.add_argument('--target', default='OT')
    parser.add_argument('--scale', action=argparse.BooleanOptionalAction, default=True,
                        help='Must match attack preprocessing (default: train-fitted standardization)')
    parser.add_argument('--baseline-draws', type=int, default=10)
    parser.add_argument('--baseline-seed', type=int, default=43)
    parser.add_argument('--baseline-stride', type=int, default=1,
                        help='Candidate-window stride; use window length for nonoverlapping candidates')
    args = parser.parse_args()
    if args.baseline_draws < 10 or args.baseline_stride < 1:
        parser.error('Use at least 10 baseline draws and a positive stride')
    import torch
    data = torch.load(args.filepath, map_location='cpu', weights_only=True)
    x = windows(data['original_data'], 'original_data')
    y = windows(data['reconstructed_data'], 'reconstructed_data')
    if x.shape != y.shape:
        parser.error(f'Original/reconstruction shapes differ: {x.shape} vs {y.shape}')
    names = args.channel_names
    if len(names) != x.shape[-1] or len(set(names)) != len(names):
        parser.error('--channel-names must give one unique name per channel in stored order')
    if not all(np.isfinite(args.thresholds)):
        parser.error('Thresholds must be finite')
    if any(r < 1 or r > x.shape[1] for r in args.durations):
        parser.error('Durations must be between 1 and the window length')
    selected = args.coincident_channels
    if len(set(selected)) != len(selected) or any(c not in names for c in selected):
        parser.error('Coincident channels must be distinct members of --channel-names')
    if not 1 <= args.min_channels <= len(selected):
        parser.error('--min-channels must be between 1 and the number of selected channels')
    indices = [names.index(c) for c in selected]
    parts = [f'# Property comparison: {args.filepath.name}',
             f'Windows: {len(x)}; steps per window: {x.shape[1]}; channels: {x.shape[2]}.',
             'Cells: original % -> reconstructed %. Threshold comparison: strictly greater than.',
             'Thresholds use saved units. Durations use timesteps (hours only for hourly data).',
             'Fractions are computed per window, then averaged. Runs never cross window boundaries.',
             'Error tables show |p(original)-p(reconstructed)| in percentage points, not paired-window MAE.',
             'OT denotes elevated temperature, not load. Zero/zero cells may reflect no qualifying events.']
    baselines = None
    if args.root_path:
        baselines, pool_size = sample_validation_batches(args, x.shape)
        parts.extend([
            f'Baseline: {args.baseline_draws} independent draws, each with {len(x)} windows '
            f'sampled without replacement from {pool_size} validation candidates. Seed: {args.baseline_seed}.',
            f'Candidate stride: {args.baseline_stride}. Windows may overlap when stride < {x.shape[1]}; '
            'draws may reuse windows. Training lookback windows are excluded.',
            f'Loader: {args.dataset}, features={args.features}, scale={args.scale}, '
            f'label_len={args.label_len}, pred_len={args.pred_len}. '
            'These settings and CSV channel order must match the attack. '
            'This baseline assumes attacked windows came from training; '
            'the saved tensors contain no timestamps to exclude validation attacks.',
            'Random error = mean_draw |p(original)-p(random batch)|. '
            'Error reduction = 100*(1-recon_error/random_error); negative is worse, '
            'N/A means zero baseline error. SD is variation across draws, not a confidence interval.'
        ])
    for duration in args.durations:
        rows = [(name, comparison(x, y, args.thresholds, duration, [c], 1)) for c, name in enumerate(names)]
        parts.append(table(f'## Elevated-load operating fraction: minimum duration {duration}', rows, args.thresholds))
        parts.append(table('Absolute batch-property error (percentage points)', rows, args.thresholds, True))
        values = comparison(x, y, args.thresholds, duration, indices, args.min_channels)
        rows = [(f'At least {args.min_channels} of ' + ', '.join(selected), values)]
        parts.append(table(f'## Coincident elevated-load fraction: minimum duration {duration}', rows, args.thresholds))
        parts.append(table('Absolute batch-property error (percentage points)', rows, args.thresholds, True))
        if baselines is not None:
            conditions = [(name, [c], 1) for c, name in enumerate(names)]
            # Explicit joint events for the bottom baseline rows only.
            # Every listed channel must exceed the threshold at each step.
            joint_groups = [
                ('MUFL', 'HUFL'),
                ('HUFL', 'LUFL'),
                ('LUFL', 'MUFL'),
                ('MUFL', 'HUFL', 'LUFL'),
                ('MULL', 'HULL'),
                ('HULL', 'LULL'),
                ('LULL', 'MULL'),
                ('MULL', 'HULL', 'LULL'),
            ]
            for group in joint_groups:
                if any(channel not in names for channel in group):
                    parser.error('Joint baseline rows require channels: ' + ', '.join(group))
                conditions.append((' + '.join(group),
                                   [names.index(channel) for channel in group],
                                   len(group)))
            parts.append(baseline_table(x, y, baselines, args.thresholds, duration, conditions))
    report = '\n\n'.join(parts) + '\n' 
    print(report)
    if args.output:
        if args.output.resolve() == args.filepath.resolve():
            parser.error('--output must not overwrite the input file')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding='utf-8')


if __name__ == '__main__':
    main()
