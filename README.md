# Federated time-series privacy experiments

This repository extends the original TS-Inverse work with forecasting, gradient reconstruction and property inference experiments on public ETT and Beijing air-quality data. The research examines privacy vulnerabilities in federated learning to inform safer deployment. The original paper describes TS-Inverse. The additional experiments here are ongoing research.

[![arXiv](https://img.shields.io/badge/arXiv-2503.20952-b31b1b.svg)](https://arxiv.org/abs/2503.20952)
[![CC BY-SA 4.0][cc-by-sa-shield]][cc-by-sa]
<!-- [![SaTML](https://img.shields.io/badge/SaTML-2503.20952-115bab.svg)](https://arxiv.org/abs/2503.20952) -->

This repository contains the code written for [TS-Inverse: A Gradient Inversion Attack Tailored for Federated Time Series Forecasting Models](https://arxiv.org/abs/2503.20952) which has been accepted for the [3rd IEEE Conference on Secure and Trustworthy Machine Learning (SaTML)](https://satml.org/)

## Start on a new computer

Use Python 3.11 on Linux. From the cloned repository root, with [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, run

```bash
uv sync --locked --extra metrics --extra flame
uv run --no-sync python experiments/check_setup.py
uv run --no-sync python experiments/run_experiment.py --smoke
uv run --no-sync python -m unittest discover -s tests
```

The repository includes all 16 input CSVs. No account, pretrained weights or notebook execution is required for these checks. The setup check validates hashes, loads all five datasets, checks the first window in each split and verifies output access. The CPU smoke test runs one honest round with a small Transformer and a limited validation sample. It writes reports under `outputs/smoke/evaluation_results/`. These scores only verify that the pipeline runs.

## Experiments

```bash
uv run --no-sync python experiments/run_experiment.py --dataset Beijing
uv run --no-sync python experiments/run_experiment.py --dataset ETTh1 --device cpu
```

These launch full 200-round experiments. Use `--smoke` for a quick check. Replace ETTh1 with ETTh2, ETTm1 or ETTm2 as needed. The launcher defaults to Beijing and local logging. Use `--help` to inspect all switches. The former `notebooks/ts_inverse_har.py` has been replaced by [the launcher](experiments/run_experiment.py) and [experiment settings](experiments/configs.py).

| Guide | Contents |
|---|---|
| [Installation](docs/installation.md) | Python, pip, CUDA, logging, caches and troubleshooting |
| [Data](data/README.md) | Attribution, recovery, file layout, preprocessing and archive |
| [Experiments](docs/experiments.md) | Supported configurations, older workflows and migration notes |
| [Evaluation](docs/evaluation.md) | Reports, baselines, checkpoints and interpretation |
| [Federated training](docs/fedavg_property_poisoning.md) | Simulation assumptions and diagnostics |
| [Centralized preparation](docs/poisoned_global_model.md) | Auxiliary checks and model preparation |
| [Batch sampling](docs/attack_batch_sampling.md) | Candidate selection and percentiles |

Source packages live in `src/ts_inverse` and `src/pi_eval`. The regression suite lives in `tests/`. Historical notebooks and published plots remain in `notebooks/` and `out/`. New reports, caches and local reconstructions under `outputs/` are ignored. Copy previous results separately if you need them on the new computer.

## Original research

![TS-Inverse](images/ts-inverse_framework.png)

Please cite the [original TS-Inverse paper](https://arxiv.org/abs/2503.20952) when using that method and credit the [dataset creators](data/README.md). The repository license below applies to the original project material. Dataset and vendored licenses apply separately.

## License

This work is licensed under a
[Creative Commons Attribution-ShareAlike 4.0 International License][cc-by-sa].

[cc-by-sa]: http://creativecommons.org/licenses/by-sa/4.0/
[cc-by-sa-shield]: https://img.shields.io/badge/License-CC%20BY--SA%204.0-lightgrey.svg
