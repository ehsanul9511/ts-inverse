"""Run one configured forecasting privacy experiment from a source checkout."""
import argparse
from copy import deepcopy
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def start_multi_process(g_config, a_config, d_config, m_config, pool_size):
    from ts_inverse.utils import grid_search_params
    from ts_inverse.workers import AttackTSInverseWorker

    if pool_size != 1:
        raise ValueError("Only sequential execution is supported.")
    search_args = []
    search_configs = list(grid_search_params(g_config))
    search_attack_configs = list(grid_search_params(a_config))
    search_dataset_settings = list(grid_search_params(d_config))
    search_model_settings = list(grid_search_params(m_config))
    for original_g_config in search_configs:
        for a_config in search_attack_configs:
            g_config = deepcopy(original_g_config)
            g_config.update(a_config)
            for m_config in search_model_settings:
                for d_config in search_dataset_settings:
                    fa_models_config = {
                        "features": [[0]],
                        "input_size": d_config["observation_days"],
                        "output_size": d_config["future_days"],
                    }
                    if d_config["dataset"] in {"Beijing", "BeijingMultiSiteAirQuality", "ETTh1", "ETTh2", "ETTm1", "ETTm2"}:
                        # Preserve dataset features="M"/"MS"/"S" in the final config.
                        fa_models_config.pop("features")
                    search_for_all_models_settings = list(grid_search_params(fa_models_config))
                    for fa_models_config in search_for_all_models_settings:
                        g_config['run_number'] = len(search_args)
                        args = (g_config, d_config, m_config, fa_models_config, None)
                        search_args.append(deepcopy(args))

    print(f"Starting {len(search_args)} processes")
    if pool_size == 1:
        for args in search_args:
            AttackTSInverseWorker(args[0]['run_number']).worker_process(*args)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["Beijing", "ETTh1", "ETTh2", "ETTm1", "ETTm2"], default="Beijing")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--logger", choices=["none", "wandb"], default="none")
    parser.add_argument("--data-dir", type=Path, default=os.getenv("TS_DATA_DIR") or ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=os.getenv("TS_OUTPUT_DIR") or ROOT / "outputs")
    parser.add_argument("--smoke", action="store_true", help="Run a small offline CPU check with one honest round")
    args = parser.parse_args()
    import torch
    from configs import settings

    device = args.device
    if args.smoke:
        device, args.logger = "cpu", "none"
        torch.set_num_threads(2)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable. Use --device cpu or install a compatible PyTorch build.")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    data = args.data_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if args.smoke:
        output = output / "smoke"
    output.mkdir(parents=True, exist_ok=True)
    os.environ["TS_OUTPUT_DIR"] = str(output)
    os.environ["TS_DATA_DIR"] = str(data)
    os.environ.setdefault("WANDB_DIR", str(output))
    g, attack, dataset, model = settings(args.dataset, data, output, device, args.logger)
    if not Path(dataset[0]["root_path"]).is_dir():
        parser.error(f"Missing {dataset[0]['root_path']}. See data/README.md.")
    if args.smoke:
        g.update(smoke_test=True, model_train_epochs=1, fl_poison_affine_calibration=False, number_of_batches=1,
                 batch_size=[2], model_train_batch_size=2, fl_poison_eval_batches=1,
                 attack_batch_sampling="random", verbose=False)
        attack[0].update(attack_number_of_batches=1)
        model[0].update(d_model=32, d_ff=32, e_layers=1)
    print(f"Dataset={args.dataset} device={device} output={output}")
    start_multi_process(g, attack, dataset, model, g["pool_size"])


if __name__ == "__main__":
    main()
