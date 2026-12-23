# Experiment guide

Run commands with the installed environment active. Use `python experiments/run_experiment.py --help` for launch options. An absolute path to the script also works from another directory.

| Example | Purpose |
|---|---|
| `python experiments/run_experiment.py --smoke` | Offline CPU integration check on Beijing |
| `python experiments/run_experiment.py --dataset ETTh1 --smoke` | Same check for ETT |
| `python experiments/run_experiment.py --dataset Beijing` | Twelve-station simulation |
| `python experiments/run_experiment.py --dataset ETTm1 --device cpu` | Shared-loader simulation on 15-minute ETT |

[configs.py](../experiments/configs.py) returns global, attack, dataset and Transformer settings. List-valued options are expanded by the existing grid helper. Keep a list inside another list when it is a single structured value. The launcher executes sequentially. The research preset uses seed 43, 96 historical steps, 48 decoder label steps, a 96-step horizon and 200 rounds. The FL configuration takes precedence over centralized preparation. The default aggregation is FedAvg. FLAME needs the flame extra.

The smoke option forces CPU and local logging, reduces the Transformer width to 32 and encoder depth to one, uses batches of two, runs one honest round, limits forecasting validation to 16 windows and evaluates one random batch. Calibration is off for this check. It verifies loading, forecasting, gradient collection, decoding and report writing. It does not measure the performance of the full experiment.

The [worker](../src/ts_inverse/workers/attack_ts_inverse_worker.py) also has gradient inversion and combined modes for ETT. Beijing is restricted to direct property inference with the vanilla Transformer. See [centralized preparation](poisoned_global_model.md), [FL methodology](fedavg_property_poisoning.md) and [sampling](attack_batch_sampling.md) for experimental settings. Record the commit, lockfile, settings, data hashes, device and seed with research results.

## Moving older work

Git transfers source, tests, documentation, current inputs and historical tracked plots. Copy desired previous results, model checkpoints or archived data separately. Local caches can be regenerated. The older London, Electricity and KDDCup CSV loader checks data_archive as a fallback. Use the original directory layout when restoring older notebooks. Some historical notebooks assume working directories, account names or external packages such as the IDEAL interfaces.

The archived worker, old VAE modules, data_processors, gender analysis scripts and historical TimeGAN workflows depend on older imports, paths, datasets or external artifacts. They are preserved for reference and outside the tested launcher. The installed packages are ts_inverse and pi_eval. Older out/ plots remain tracked to preserve publication material. New output files are ignored.
