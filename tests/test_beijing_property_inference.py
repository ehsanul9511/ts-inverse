import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

from ts_inverse.datahandler import BEIJING_STATIONS, BEIJING_NUMERIC_COLS
from ts_inverse.models.Transformer import Model as Transformer
from ts_inverse.workers.attack_ts_inverse_worker import AttackTSInverseWorker
from pi_eval.property_inference import run_fractions


class BeijingPropertyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        dates = pd.date_range('2013-03-01', periods=240, freq='h')
        for i, station in enumerate(BEIJING_STATIONS):
            frame = pd.DataFrame(dict(year=dates.year, month=dates.month, day=dates.day, hour=dates.hour))
            for j, name in enumerate(BEIJING_NUMERIC_COLS):
                frame[name] = 50 + i*2 + j + 10*np.sin(np.arange(240)/5 + j)
            frame['wd'] = 'NW'
            frame['station'] = station
            frame.to_csv(self.root / f'PRSA_Data_{station}_20130301-20170228.csv', index=False)
        self.config = dict(seed=43, device='cpu', run_number=0, batch_size=3, model_train_batch_size=4,
            attack_mode='poisoning_assisted_property_inference', fl_poisoning_enabled=True,
            model_train_epochs=1, number_of_batches=2, attack_number_of_batches=2, verbose=False,
            poison_strategy='fixed_projection', poison_target_channel='PM2.5', poison_property_threshold=55.,
            poison_property_duration=2, poison_property_units='physical', fl_poison_eval_batches=1,
            fl_poison_batch_size=4, fl_poison_local_steps=2, fl_poison_forecasting_loss_weight=0.,
            property_inference_output_dir=str(self.root / 'reports'), update_model=False)
        self.dataset = dict(dataset='Beijing', root_path=str(self.root), seq_len=6, label_len=2,
                            pred_len=2, features='M', target='PM2.5', scale=True)
        self.model_config = dict(_model=Transformer, d_model=8, d_ff=16, n_heads=2, e_layers=1, d_layers=1, dropout=0.)
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.threads)

    def initialize(self, features='M'):
        worker = AttackTSInverseWorker(0)
        worker._update_config = Mock()
        with contextlib.redirect_stdout(io.StringIO()):
            model, loader, config = worker._init_attack_worker_process(self.config, dict(self.dataset, features=features), self.model_config, {}, None)
        return worker, model, loader, config

    def test_direct_station_fl_and_physical_properties(self):
        for features in ['M', 'MS', 'S']:
            with self.subTest(features=features), contextlib.redirect_stdout(io.StringIO()):
                worker, model, loader, config = self.initialize(features)
                self.assertEqual(config['num_clients'], 12)
                self.assertEqual([d.station for d in worker.client_datasets], BEIJING_STATIONS)
                self.assertEqual(model.enc_in, 1 if features == 'S' else 11)
                self.assertEqual(config['channel_names'][-1], 'PM2.5')
                first = worker.train_datasets[0]
                for part in worker.test_datasets + worker.val_datasets:
                    self.assertIs(part.scaler, first.scaler)
                pooled = np.concatenate([p.data_x for p in worker.train_datasets])
                np.testing.assert_allclose(pooled.mean(0), 0., atol=1e-12)
                np.testing.assert_allclose(pooled.std(0), 1., atol=1e-12)
                seen_stations = []
                original = worker.client_dataloaders
                class TrackingLoader:
                    def __init__(self, inner, station):
                        self.inner, self.station = inner, station
                    def __iter__(self):
                        for batch in self.inner:
                            seen_stations.append(self.station)
                            yield batch
                worker.client_dataloaders = [TrackingLoader(l, BEIJING_STATIONS[i]) for i, l in enumerate(original)]
                worker.init_attack(model, loader, config)
                worker.start_attack(model, config)
                self.assertEqual(seen_stations, BEIJING_STATIONS)
                report = worker.client_property_inference_results
                self.assertEqual(len(report['design']['station_sources']), 12)
                for row in report['results'][0]['rows']:
                    self.assertEqual(row['station'], config['attack_station'])
                    self.assertLess(row['identity_error'], 1e-5)
                    x = worker.all_batch_inputs[row['batch']].numpy()
                    c = config['channel_names'].index('PM2.5')
                    raw = x[..., c]*first.scaler.scale_[c]+first.scaler.mean_[c]
                    expected = run_fractions(raw > 55., 2).mean()
                    self.assertAlmostEqual(row['true_property'], expected)
                self.assertNotIn(config['attack_client_id'], worker.federated_training_results['malicious_client_ids'])
                reports = list((self.root/'reports').glob('*client_property*.md'))
                self.assertTrue(any(config['attack_station'] in p.read_text() for p in reports))

    def test_client_count_and_centralized_preparation(self):
        worker = AttackTSInverseWorker(0)
        with self.assertRaisesRegex(ValueError, 'exactly 12'):
            worker._load_beijing_stations(dict(self.dataset, num_clients=10))
        worker, model, loader, config = self.initialize()
        config.update(fl_poisoning_enabled=False, poison_global_model=True, poison_train_epochs=1,
                      poison_train_batch_size=16, poison_validation_batch_sizes=[2], poison_validation_batches=1,
                      poison_checkpoint_path=str(self.root/'model.pt'), poison_feasibility_output_dir=str(self.root))
        with contextlib.redirect_stdout(io.StringIO()):
            worker.init_attack(model, loader, config)
            worker.start_attack(model, config)
        self.assertLess(worker.client_property_inference_results['results'][0]['rows'][0]['identity_error'], 1e-5)


if __name__ == '__main__':
    unittest.main()
