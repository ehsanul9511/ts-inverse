# Installation and troubleshooting

The tested setup is Linux with Python 3.11. Use the root project and its lockfile. A nested historical notebook environment is unrelated. The first sync downloads PyTorch and the simulation stack and can require several GB. Some optional reconstruction metrics use Unix file locking. On Windows use a Linux environment such as WSL for those workflows.

## Locked installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the clone run

```bash
uv sync --python 3.11 --locked --extra flame --extra metrics
uv run --no-sync python experiments/check_setup.py
uv run --no-sync python experiments/run_experiment.py --dataset ETTh1 --smoke
uv run --no-sync python -m unittest discover -s tests
```

Alternatively activate the environment with `source .venv/bin/activate` and use plain `python`. After switching commits, repeat the locked sync. Do not copy a virtual environment between machines.

## Pip alternative

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[metrics,flame]'
python experiments/check_setup.py
```

Pip resolves compatible versions independently of uv.lock. The base installation supports the default experiments. Extras include `flame` for hdbscan, `metrics` for pycatch22, `models` for timm and `logging` for historical third-party logging backends. Some platforms require a compiler for extensions. W&B is installed by default but inactive without `--logger wandb`.

## Compute and storage

Use `--device cpu` to force CPU execution or `--device cuda` to require a CUDA GPU. Auto mode uses CUDA when available. Check `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`. For a CPU-only wheel or a different CUDA runtime, use the [PyTorch installer](https://pytorch.org/get-started/locally/) inside the pip environment before installing the project. Keep the torch version compatible with pyproject.toml. The locked Linux build also runs on CPU. GPU driver compatibility and full-run memory needs depend on the computer.

The launcher reads an optional repository-root `.env`. Leave it absent for local runs. For W&B, authenticate with `wandb login` or provide WANDB_API_KEY locally and set WANDB_ENTITY and WANDB_PROJECT as needed. CLI directory options override TS_DATA_DIR and TS_OUTPUT_DIR. Prefer absolute paths for shared storage. If the setup check reports a missing or changed CSV, see [data recovery](../data/README.md). A package import failure usually means the wrong Python interpreter is selected. Reinstall from the root and check `python -c "import ts_inverse, pi_eval.property_inference; print(ts_inverse.__file__)"`.
