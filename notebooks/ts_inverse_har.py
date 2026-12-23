import pandas as pd
import dotenv
dotenv.load_dotenv()

import torch
import psutil

from ts_inverse.models.iTransformer import Model as iTransformer
from ts_inverse.models.Transformer import Model as Transformer

import os
from pathlib import Path
username = os.getenv("USER")

# Change this to ETTh1/ETTh2/ETTm1/ETTm2 to reuse the same experiment controls.
dataset_name = "Beijing"
is_beijing = dataset_name in {"Beijing", "BeijingMultiSiteAirQuality"}
property_channel = "PM2.5" if is_beijing else "HUFL"

data_path_dict = {
    "ejk5818": "/scratch/ejk5818/ts-inverse/data/ETT-small/",
    "ddl5280": "/scratch/ddl5280/research/ts-inverse/data/ETT/",
}

# Check if CUDA is available
if torch.cuda.is_available():
    # Get the current device
    torch.set_float32_matmul_precision('high')
    device = 'cuda'
    print(f"Using CUDA device: {torch.cuda.get_device_name(torch.cuda.current_device())}")
else:
    device = 'cpu'
    print("CUDA is not available")

print("Physical cores:", psutil.cpu_count(logical=False))
print("Total cores:", psutil.cpu_count(logical=True))
cpu_freq = psutil.cpu_freq()
print(f"Current Frequency: {cpu_freq.current:.2f}Mhz")

# RAM Information
svmem = psutil.virtual_memory()
print(f"Total: {svmem.total / (1024 ** 3):.2f} GB")
print(f"Available: {svmem.available / (1024 ** 3):.2f} GB")
print(f"Used: {svmem.used / (1024 ** 3):.2f} GB")
print(f"Percentage: {svmem.percent}%")

print("Distributed PyTorch available:", torch.distributed.is_available())

from copy import deepcopy
from ts_inverse.models import FCN_Predictor, CNN_Predictor, GRU_Predictor, JitGRU_Predictor, CNNJitGRU_Predictor, TCN_Predictor, JitSeq2Seq_Predictor
from ts_inverse.utils import grid_search_params
from ts_inverse.workers import AttackTSInverseWorker


def start_multi_process(g_config, a_config, d_config, m_config, pool_size):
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


global_config = {
    'logger_service': 'wandb',
    # 'logger_service': 'none',
    'experiment_name': 'ts-inverse_batch1_without_target_reconst_12-6-2024',
    # 'seed': [10, 43, 28, 80, 71], # 28, 80, 71],
    'seed': [43], # 28, 80, 71],
    'batch_size': [1, 2, 4, 8, 16, 32, 64, 128][6:7],
    'device': device,
    'verbose': True,
    'pool_size': 1,
    'run_number': -1,
    'total_variation_alpha_inputs': 0.025, 
    'total_variation_beta_targets': 0,
    'after_effect': 'none',
    'warmup_number_of_batches': 0,
    'number_of_batches': 8,
    # Use "property_percentiles" to attack batches spanning the property scores.
    'attack_batch_sampling': 'property_percentiles',
    'attack_sampling_target_channel': property_channel,
    'attack_sampling_threshold': 0.5,
    'attack_sampling_duration': 1,
    'attack_sampling_candidate_batches': None,  # Score all available full batches.
    'update_model': False, # Update the model in generating gradients from training data
    'model_evaluation_during_attack': False, # Baselines do not consider this
    'load_lti_model': True,

    'dropout': 0,
    'optimize_dropout': False,
    'dropout_probability_regularizer': 0,
    'dummy_init_method': 'rand',

    "model_train_epochs": 200,
    "model_train_batch_size": 64,
    "model_train_learning_rate": 1e-3,

    # Train/check a weights-only gradient measurement on auxiliary data first.
    "poison_global_model": [True],
    "poison_target_channel": property_channel,  # Channel name or zero-based input index.
    "poison_auxiliary_split": "test",  # "test" or "val"; benign data stays intact.
    "poison_feasibility_only": False,  # Stop after held-out validation; no inversion.
    "update_model": False,
    "poison_feature_epochs": 10,
    "poison_train_epochs": 10,
    "poison_measurement_C": 10.0,
    "poison_hidden_coordinate": 0,
    "poison_holdout_fraction": 0.2,
    "poison_validation_batch_sizes": [[1, 8, 32]],  # Inner list is one grid-search setting.
    "poison_validation_batches": 8,  # Separate held-out gradients per batch size.
    "poison_property_units": "standardized",
    "poison_property_threshold": 0.5,
    "poison_property_duration": 1,

    "poison_strategy": "fixed_projection",
    "poison_gradient_coordinates": [[
        {"channel": property_channel, "hidden_coordinate": j}
        for j in [0, 8, 16, 24]
    ]],
    "poison_ensemble_loss_weight": 0.5,

    "reconstruction_output_dir": (
        "/scratch/ejk5818/ts-inverse/reconstructions/"
    ),

    "fl_aggregation": "fedavg",  # default: "fedavg"
    "flame_sigma": 0.0001,

    "fl_poisoning_enabled": True,
    "fl_poison_optimizer": "sgd",
    # Optional; default is 0.1:
    "fl_malicious_fraction": 0.4,
    "fl_poison_local_steps": 1,
    "fl_poison_start_round": 4,
    "fl_poison_learning_rate": 1e-2,
    "fl_poison_affine_calibration": True,

    "fl_poison_forecasting_loss_weight": 0.0,  # temporarily optimize only the property loss
    "fl_poison_update_fraction": None,  # no sparsity mask
    "fl_poison_benign_remainder": False,  # no copied benign coordinates
    "fl_poison_delta_cosine_weight": 0.5,  # experimental coefficients, not calibrated
    "fl_poison_delta_l2_weight": 0.0,  # Euclidean distance (not squared)
    "attack_client_id": None,  # Beijing: first honest station; or choose 0 through 11.
}

attack_config = [
    {
        'attack_method': 'TS-Inverse',
        "attack_mode": "poisoning_assisted_property_inference",
        # Opt-in, two-stage generative attack. The original direct-input
        # optimization remains unchanged when this flag is False.
        'timegan_gifd_enabled': True,
        'timegan_checkpoint_root': (
            '/scratch/ddl5280/research/ts-inverse/models/'
            'mobifall_timegan'
        ),
        'timegan_gifd_latent_steps': 2000,
        'timegan_gifd_feature_steps': 4000,
        'timegan_gifd_latent_learning_rate': 0.05,
        'timegan_gifd_feature_learning_rate': 0.01,
        'timegan_gifd_feature_l1_radius': 60.0,
        'timegan_gifd_optimizer': 'adam',
        'timegan_gifd_lr_decay': 'on_plateau_10',
        'timegan_gifd_sign_gradients': False,
        # invert attack
        'num_learn_epochs': 0,
        'learn_learning_rate': 1e-3, 
        'attack_batch_size': 32,
        'inversion_batch_size': 1, # global_config['batch_size'],
        'attack_hidden_size': [[768, 512]],
        'quantiles': [[0.1, 0.3, 0.7, 0.9]],
        'attack_loss': ['quantile'],
        'inversion_model': 'ImprovedGradToInputNN_Quantile', 
        'attack_targets': True,
        'learn_optimizer': 'adamW',
        'learn_lr_decay': ['on_plateau'],
        'aux_dataset': None,
        'one_shot_targets': False,

        ## Inversion regularization in optimization attack
        'inversion_regularization_term_inputs': [0.05], 
        'inversion_regularization_term_targets': [0],
        'inversion_regularization_loss': ['quantile'],

        'lower_res_term': [0],
        "lower_res_term_inputs": [0.0],
        # 'trend_term': [{
        #     'acc': 0.19,
        #     'gyro': 0.19,
        #     'gravity': 0.01,
        #     'rot_rate': 0.01,
        # }],
        'trend_term': [0],
        'trend_loss': ['l1_mean'],
        'trend_reduce_lr': [False],
        'periodicity_term': [0],
        'periodicity_loss': ['l1_mean'],
        "periodicity_period": [25],
        'periodicity_reduce_lr': [False],

        ## Optimization attack
        'gradient_loss': ['l1'], 
        'base_num_attack_steps': 500,
        # 'after_effect': 'clamp_2',
        "perturbation_space": ["dct"],
        "after_effect": "none",
        'optimization_learning_rate': 0.01, 
        'attack_opti_optimizer': ['adam'],
        'attack_opti_lr_decay': ['on_plateau_10'],
        'optimize_dropout': True,
        'clamp_dropout': 1,
        'clamp_dropout_min_max': [[0.0, 1.0]],
        'dropout_probability_regularizer': [1e-5], #1e-6, 1e-7, 1e-8],
        'dropout_mask_init_type': 'halves', #['bernoulli', 'halves', 'uniform', 'p', '1-p'], #['halves', 'bernoulli'],
        'grad_signs_for_inputs': False,
        'grad_signs_for_targets': False,
        'grad_signs_for_dropouts': True, #[False, True],

        'attack_number_of_batches': global_config['number_of_batches'],
        "eval_ts2vec": True,
        "eval_catch22": True,
        "defense_name": "none",
        # "defense_name": "dp",
        # "prune_rate": [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9][-4:],
        # "dp_epsilon": [0.001, 0.01, 0.1, 1.0][1:2],

    },
]

dataset_config = [
    {
        "dataset": dataset_name,
        "root_path": (str(Path(__file__).resolve().parents[1] / "data" / "BeijingMultiSiteAirQuality")
                      if is_beijing else data_path_dict.get(username)),
        "num_clients": 12 if is_beijing else 10,
        "seq_len": 96,
        "label_len": 48,
        "pred_len": 96,
        "features": "M",
        "target": "PM2.5" if is_beijing else "OT",
        "scale": True,
        "timeenc": 0,
        "freq": "h",
        "normalize": "standard",
        "observation_days": 96,
        "future_days": 96,
    },
]

model_config = [
    {
        # "_model": iTransformer,
        "_model": Transformer,
        # Beijing input/output channels and horizons are derived by the worker.
        "d_model": 256,
        "d_ff": 256,
        "n_heads": 8,
        "e_layers": 2,
        "d_layers": 1,
        "dropout": 0.1,
        "_attack_step_multiplier": 1,
    }
]
# For testing
print("Trend:",attack_config[0]['trend_term'])
print("Periodicity:",attack_config[0]['periodicity_term'])


if __name__ == "__main__":
    start_multi_process(global_config, attack_config, dataset_config, model_config, global_config['pool_size'])
