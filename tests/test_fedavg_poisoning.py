import contextlib
import copy
import io
import json
from pathlib import Path
from unittest.mock import Mock, patch
import unittest
import numpy as np
import torch
from torch.utils.data import DataLoader
import test_poisoned_global_model as fixtures
from pi_eval import property_inference


class FedAvgTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.PoisonedGlobalModelTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.worker = self.fixture.worker
        self.dataset = self.fixture.dataset
        self.config = dict(dataset='ETTh1', device='cpu', seed=43, num_clients=2, local_steps=2,
                           local_lr=.01, fl_poison_diagnostics=False, property_inference_output_dir=str(self.fixture.root))
        self.batches = list(DataLoader(self.dataset, batch_size=3))[:2]

    def run_fl(self, model, config=None, rounds=1, poison=False, batches=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.worker.run_federated_training(model, batches or self.batches, self.batches,
                                                       config or self.config, rounds, poison)

    def loss(self, model, batch):
        x, y, xm, ym = batch
        decoder = torch.cat([y[:, :2], torch.zeros_like(y[:, -2:])], dim=1)
        return torch.nn.functional.mse_loss(model(x, xm, decoder, ym), y[:, -2:])

    def test_objective_gradient_norms_alignment_and_no_grad_mutation(self):
        parameter = torch.nn.Parameter(torch.tensor([3., 4.]))
        parameter.grad = torch.tensor([9., 9.])
        loss = parameter.square().sum()
        penalty = parameter.norm()
        result = self.worker._property_objective_gradient_diagnostics(loss, penalty, [parameter], .3)
        self.assertAlmostEqual(result['property_gradient_norm'], 10.)
        self.assertAlmostEqual(result['euclidean_gradient_norm'], 1., places=6)
        self.assertAlmostEqual(result['weighted_euclidean_gradient_norm'], .3, places=6)
        self.assertAlmostEqual(result['property_euclidean_gradient_cosine'], 1., places=6)
        self.assertAlmostEqual(result['weighted_euclidean_to_property_ratio'], .03, places=6)
        torch.testing.assert_close(parameter.grad, torch.tensor([9., 9.]))
        disabled = self.worker._property_objective_gradient_diagnostics(loss, None, [parameter], 0.)
        self.assertEqual(disabled['euclidean_gradient_norm'], 0.)
        self.assertIsNone(disabled['property_euclidean_gradient_cosine'])
        parameter.grad = None
        loss.backward()
        torch.testing.assert_close(parameter.grad, torch.tensor([6., 8.]))

    def test_diagnostics_stages_preserve_training_with_and_without_penalty(self):
        for weight in [0., .3]:
            with self.subTest(weight=weight):
                model = fixtures.TinyForecast()
                observed_model = copy.deepcopy(model)
                config = dict(self.config, fl_poison_affine_calibration=True, fl_poison_start_round=2,
                              fl_poison_delta_l2_weight=weight, fl_poison_learning_rate=1e-4,
                              fl_poison_eval_batches=1, fl_poison_batch_size=8)
                rng = torch.random.get_rng_state()
                reference = self.run_fl(model, dict(config), rounds=2, poison=True)
                reference_rng = torch.random.get_rng_state()
                torch.random.set_rng_state(rng)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    report = self.worker.run_federated_training(observed_model, self.batches, self.batches,
                                                               dict(config, fl_poison_diagnostics=True), 2, True)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), reference_rng))
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(observed_model.state_dict()[name], value, rtol=0, atol=0)
                r = report['rounds'][1]
                self.assertEqual(r['property_evaluation'], reference['rounds'][1]['property_evaluation'])
                self.assertNotIn('property_stage_evaluations', report['rounds'][0])
                stages = r['property_stage_evaluations']
                before = stages['before_local_training']
                after = stages['after_local_training'][0]
                self.assertEqual(before['affine'], r['property_evaluation']['affine'])
                self.assertEqual(after['affine'], before['affine'])
                self.assertEqual(after['stage'], 'after_local_training')
                self.assertEqual([x['true_property'] for x in after['rows']],
                                 [x['true_property'] for x in before['rows']])
                g = r['objective_gradient_diagnostics'][0]
                self.assertGreater(g['property_gradient_norm'], 0.)
                if weight:
                    self.assertGreater(g['weighted_euclidean_gradient_norm'], 0.)
                    self.assertIsNotNone(g['property_euclidean_gradient_cosine'])
                else:
                    self.assertEqual(g['weighted_euclidean_gradient_norm'], 0.)
                    self.assertIsNone(g['property_euclidean_gradient_cosine'])
                self.assertIn('objective gradients', output.getvalue())
                self.assertIn('property stages', output.getvalue())
                self.assertIn('aggregated=', output.getvalue())

    def test_gradient_unit_loss_and_single_sgd_step(self):
        for multi in [False, True]:
            with self.subTest(multi=multi):
                config = dict(self.config, poison_gradient_scale=.04, poison_gradient_offset=-.02,
                              fl_poison_learning_rate=.001, fl_poison_forecasting_loss_weight=0.)
                if multi:
                    config['poison_gradient_coordinates'] = [
                        {'channel': 'HUFL', 'hidden_coordinate': 0},
                        {'channel': 'MUFL', 'hidden_coordinate': 2}]
                observed = []
                measure = self.worker._property_measurement_batch
                step = torch.optim.SGD.step
                def check_measure(local, batch, setup, captured):
                    result = measure(local, batch, setup, captured)
                    phi, gradient = result[-2:]
                    self.assertEqual(setup['measurement_units'], 'gradient')
                    target = .04 * phi - .02
                    if multi:
                        expected = ((1 - setup['ensemble_weight']) * (gradient - target[:, None]).square().mean()
                                    + setup['ensemble_weight'] * (gradient.mean(1) - target).square().mean())
                    else:
                        expected = (gradient - target).square().mean()
                    parameters = [p for p in local.parameters() if p.requires_grad]
                    grads = torch.autograd.grad(expected, parameters, retain_graph=True)
                    observed.append((parameters, grads, expected.item()))
                    return result
                malicious_steps = []
                def check_step(opt, *args, **kwargs):
                    parameters = opt.param_groups[0]['params']
                    if observed and parameters[0] is observed[-1][0][0]:
                        before = [p.detach().clone() for p in parameters]
                        for p, expected_grad in zip(parameters, observed[-1][1]):
                            torch.testing.assert_close(p.grad, expected_grad)
                        result = step(opt, *args, **kwargs)
                        for p, old, expected_grad in zip(parameters, before, observed[-1][1]):
                            torch.testing.assert_close(p, old - .001 * expected_grad)
                        malicious_steps.append(1)
                        return result
                    return step(opt, *args, **kwargs)
                with patch.object(self.worker, '_property_measurement_batch', side_effect=check_measure), \
                     patch.object(torch.optim.SGD, 'step', check_step), \
                     patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('SGD expected')):
                    report = self.run_fl(fixtures.TinyForecast(), config, poison=True)
                self.assertEqual(len(observed), 1)
                self.assertEqual(len(malicious_steps), 1)
                self.assertEqual(report['design']['property_loss_units'], 'gradient')
                self.assertEqual(report['design']['fl_poison_local_steps'], 1)
                self.assertEqual(report['design']['fl_poison_optimizer'], 'sgd')
                self.assertAlmostEqual(report['rounds'][0]['malicious_poisoning_objective'], observed[0][2])
                for row in report['rounds'][0]['property_evaluation']['rows']:
                    expected = np.mean([(m['gradient_scalar'] + .02) / .04 for m in row['measurements']])
                    self.assertAlmostEqual(row['estimate'], expected)

    def test_affine_calibration_observes_benign_gradients_and_freezes(self):
        model = fixtures.TinyForecast()
        initial = copy.deepcopy(model)
        config = dict(self.config, fl_poison_affine_calibration=True, fl_poison_start_round=2,
                      fl_poison_learning_rate=1e-6,
                      poison_gradient_coordinates=[{'channel': 'HUFL', 'hidden_coordinate': 0},
                                                   {'channel': 'MUFL', 'hidden_coordinate': 2}])
        seen = []
        measure = self.worker._property_measurement_batch
        def check(local, batch, setup, captured):
            seen.append((setup['alpha'], setup['beta']))
            return measure(local, batch, setup, captured)
        with patch.object(self.worker, '_property_measurement_batch', side_effect=check):
            report = self.run_fl(model, config, rounds=3, poison=True)
        calibration = report['affine_calibration']
        self.assertEqual(calibration['status'], 'frozen')
        self.assertEqual(calibration['frozen_before_round'], 2)
        rows = calibration['observations']
        self.assertEqual(len(rows), 2)  # One observation per client, not per local step.
        for row, batch in zip(rows, self.batches):
            initial.zero_grad()
            self.loss(initial, batch).backward()
            gradient = initial.decoder.projection.weight.grad
            np.testing.assert_allclose(row['gradients'], [gradient[0, 0].item(), gradient[1, 2].item()])
        values = np.asarray([row['gradients'] for row in rows])
        low, high = np.percentile(values, [5, 95])
        design = report['design']
        self.assertAlmostEqual(design['alpha'], high - low)
        self.assertAlmostEqual(design['beta'], low)
        self.assertAlmostEqual(design['a'] * low + design['b'], 0.)
        self.assertAlmostEqual(design['a'] * high + design['b'], 1.)
        self.assertTrue(seen)
        self.assertTrue(all(pair == (design['alpha'], design['beta']) for pair in seen))
        self.assertEqual(report['rounds'][0]['property_evaluation']['affine']['alpha'], 1.)
        for r in report['rounds'][1:]:
            evaluation = r['property_evaluation']
            self.assertEqual(evaluation['affine']['alpha'], design['alpha'])
            for row in evaluation['rows']:
                expected = np.mean([(m['gradient_scalar'] - low) / (high - low) for m in row['measurements']])
                self.assertAlmostEqual(row['estimate'], expected)
        self.assertEqual(calibration['statistics']['pooled']['count'], 4)
        for q, stat in enumerate(calibration['statistics']['per_coordinate']):
            self.assertAlmostEqual(stat['mean'], values[:, q].mean())
            self.assertAlmostEqual(stat['std'], values[:, q].std())
        saved = json.loads(Path(config['fl_poison_report']).read_text())
        self.assertEqual(saved['affine_calibration'], calibration)
        self.assertEqual(self.worker.poison_feasibility_results['design']['alpha'], design['alpha'])

    def test_affine_calibration_validation_and_short_run(self):
        for invalid in [dict(fl_poison_start_round=1), dict(fl_poison_calibration_percentiles=[95, 5]),
                        dict(fl_poison_calibration_min_span=0)]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_poison_affine_calibration=True,
                            fl_poison_start_round=2) | invalid, poison=True)
        config = dict(self.config, fl_poison_affine_calibration=True, fl_poison_start_round=3,
                      poison_gradient_scale=-2., poison_gradient_offset=.3)
        report = self.run_fl(fixtures.TinyForecast(), config, rounds=1, poison=True)
        self.assertEqual(report['affine_calibration']['status'], 'collecting')
        self.assertEqual(report['affine_calibration']['statistics']['count'], 2)
        self.assertEqual(report['design']['alpha'], -2.)
        self.assertEqual(report['design']['b'], .15)
        # Identical client batches at the same model produce a degenerate range.
        with self.assertRaisesRegex(ValueError, 'range is too small'):
            self.run_fl(fixtures.TinyForecast(), dict(config, fl_poison_start_round=2),
                        rounds=2, poison=True, batches=[self.batches[0], self.batches[0]])
        with patch.object(self.worker, '_benign_gradient_statistics', return_value={'count': 1}):
            with self.assertRaisesRegex(ValueError, 'at least two'):
                self.run_fl(fixtures.TinyForecast(), dict(config, fl_poison_start_round=2),
                            rounds=2, poison=True)

    def test_fedavg_matches_independent_local_models_and_size_weights(self):
        for sizes in [[3], [3, 3], [3, 1]]:
            with self.subTest(sizes=sizes):
                model = fixtures.TinyForecast()
                start = copy.deepcopy(model.state_dict())
                batches = [tuple(t[:n] for t in self.batches[i]) for i, n in enumerate(sizes)]
                expected = []
                for batch in batches:
                    local = copy.deepcopy(model)
                    opt = torch.optim.SGD(local.parameters(), lr=.01)
                    for _ in range(2):
                        opt.zero_grad()
                        self.loss(local, batch).backward()
                        opt.step()
                    expected.append(copy.deepcopy(local.state_dict()))
                original_step = torch.optim.SGD.step
                def step(opt, *args, **kwargs):
                    for name, value in model.state_dict().items():
                        self.assertTrue(torch.equal(value, start[name]))  # No global writes during client work.
                    return original_step(opt, *args, **kwargs)
                with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('No server Adam')), \
                     patch.object(torch.optim.SGD, 'step', step):
                    result = self.run_fl(model, dict(self.config, num_clients=len(sizes)), batches=batches)
                self.assertEqual(result['rounds'][0]['client_weights'], [n / sum(sizes) for n in sizes])
                for name, value in model.state_dict().items():
                    reference = sum(state[name] * (n / sum(sizes)) for state, n in zip(expected, sizes))
                    torch.testing.assert_close(value, reference, rtol=0, atol=0)

    def test_fraction_defaults_zero_rounds_and_independent_rng(self):
        for fraction, expected in [(.1, 1), (.2, 2)]:
            model = fixtures.TinyForecast()
            before = copy.deepcopy(model.state_dict())
            rng = torch.random.get_rng_state().clone()
            result = self.run_fl(model, dict(self.config, num_clients=10, fl_malicious_fraction=fraction), rounds=0, poison=True)
            self.assertEqual(result['malicious_count'], expected)
            self.assertEqual(result['realized_malicious_fraction'], fraction)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertEqual(result['rounds'], [])
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]))
            self.assertEqual(result['design']['preparation_origin'], 'malicious_client_fedavg')

    def test_malicious_projection_is_local_and_evaluation_preserves_state(self):
        model = fixtures.TinyForecast()
        initial = copy.deepcopy(model.state_dict())
        flags = [p.requires_grad for p in model.parameters()]
        original_batch = self.worker._property_measurement_batch
        seen = []
        def measure(local, batch, setup, captured):
            self.assertIsNot(local, model)
            self.assertFalse(local.decoder.projection.weight.requires_grad)
            self.assertTrue(model.decoder.projection.weight.requires_grad)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, initial[name]))
            seen.append(local)
            return original_batch(local, batch, setup, captured)
        evaluate = property_inference.evaluate_property_observation
        def check_evaluation(local, *args, **kwargs):
            before = copy.deepcopy(local.state_dict())
            grads = [p.grad for p in local.parameters()]
            result = evaluate(local, *args, **kwargs)
            for name, value in local.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]))
            self.assertTrue(all(p.grad is g for p, g in zip(local.parameters(), grads)))
            return result
        config = dict(self.config, fl_poison_batch_size=8, fl_poison_local_steps=3,
                      poison_gradient_coordinates=[{'channel': 'HUFL', 'hidden_coordinate': 0},
                                                   {'channel': 'MUFL', 'hidden_coordinate': 2}])
        with patch.object(self.worker, '_property_measurement_batch', side_effect=measure), patch.object(property_inference, 'evaluate_property_observation', side_effect=check_evaluation):
            result = self.run_fl(model, config, poison=True)
        self.assertEqual(result['rounds'][0]['client_weights'], [.5, .5])
        self.assertEqual(len(seen), 3)
        self.assertFalse(seen[0].decoder.projection._forward_pre_hooks)
        self.assertEqual([p.requires_grad for p in seen[0].parameters()], flags)
        self.assertEqual([p.requires_grad for p in model.parameters()], flags)
        self.assertFalse(torch.equal(model.decoder.projection.weight, initial['decoder.projection.weight']))
        self.assertTrue(torch.equal(seen[0].decoder.projection.weight, initial['decoder.projection.weight']))
        for r in result['rounds'][0]['property_evaluation']['rows']:
            self.assertLess(r['identity_error'], 1e-5)
        self.assertEqual(len(result['rounds'][0]['property_evaluation']['coordinate_errors']), 2)

    def test_final_recording_and_direct_inference_fl_precedence(self):
        model = fixtures.TinyForecast()
        self.worker.g = torch.Generator().manual_seed(43)
        self.worker.val_dataloader = DataLoader(self.dataset, batch_size=4)
        config = dict(self.config, fl_poisoning_enabled=True, poison_global_model=True,
                      model_train_epochs=1, number_of_batches=2, update_model=False,
                      attack_mode='poisoning_assisted_property_inference')
        with patch.object(self.worker, 'load_or_train_poisoned_global_model', side_effect=AssertionError('No central poisoning')), contextlib.redirect_stdout(io.StringIO()):
            xs, ys, states, gradients, _ = self.worker.train_model_and_record(model, DataLoader(self.dataset, batch_size=3), config)
            row = self.worker.poisoning_assisted_property_inference(model, config, 0, gradients[0], xs[0], ys[0])
        self.assertAlmostEqual(row['estimate'], gradients[0][config['poison_gradient_parameter_index']][0, 0].item())
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, states[0][name]))
        self.assertEqual(len(self.worker.federated_training_results['rounds']), 1)

    def test_validation_and_missing_gradients(self):
        for change in [dict(fl_training_defense='dp'), dict(num_clients=1),
                       dict(fl_malicious_fraction=0), dict(poison_strategy='constant_bias')]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_fl(fixtures.TinyForecast(), dict(self.config, **change), poison=True)
        model = fixtures.TinyForecast()
        model.unused = torch.nn.Parameter(torch.ones(1))
        with self.assertRaisesRegex(RuntimeError, 'Missing or non-finite local gradient'):
            self.run_fl(model)
        self.worker._init_attack_worker_process = Mock(side_effect=AssertionError('Must reject before loading data'))
        with self.assertRaisesRegex(ValueError, 'poison_feasibility_only'):
            self.worker.worker_process(dict(fl_poisoning_enabled=True, poison_feasibility_only=True), {}, {}, {}, None)

    def test_mutable_buffers_rejected(self):
        class MutableForecast(fixtures.TinyForecast):
            def __init__(self):
                super().__init__()
                self.register_buffer('counter', torch.zeros((), dtype=torch.long))
            def forward(self, *args):
                self.counter.add_(1)
                return super().forward(*args)
        with self.assertRaisesRegex(ValueError, 'Unsupported mutable buffer'):
            self.run_fl(MutableForecast())

    def test_delayed_adam_poisoning_and_honest_warmup(self):
        model = fixtures.TinyForecast()
        clean = copy.deepcopy(model)
        self.run_fl(clean, rounds=1)
        config = dict(self.config, fl_poison_optimizer='adam', fl_poison_start_round=2,
                      fl_poison_local_steps=2, fl_poison_eval_batches=1)
        original_step = torch.optim.Adam.step
        calls = []
        observed = []
        original_evaluate = property_inference.evaluate_property_observation
        def evaluate(local, *args, **kwargs):
            if len(observed) == 1:  # Evaluation after the first (entirely honest) round.
                for name, value in local.state_dict().items():
                    torch.testing.assert_close(value, clean.state_dict()[name], rtol=0, atol=0)
            observed.append(True)
            return original_evaluate(local, *args, **kwargs)
        def step(optimizer, *args, **kwargs):
            calls.append(optimizer)
            return original_step(optimizer, *args, **kwargs)
        with patch.object(torch.optim.Adam, 'step', step), patch.object(property_inference, 'evaluate_property_observation', side_effect=evaluate):
            report = self.run_fl(model, config, rounds=3, poison=True)
        self.assertEqual([r['poisoning_active'] for r in report['rounds']], [False, True, True])
        self.assertIsNone(report['rounds'][0]['malicious_poisoning_objective'])
        self.assertEqual(len(calls), 4)
        self.assertIs(calls[0], calls[1])
        self.assertIsNot(calls[1], calls[2])  # New local Adam state for the next round.
        self.assertEqual(len(observed), 4)  # Holdout evaluation continues during warmup.

    def test_poison_schedule_validation_and_unreached_start(self):
        for values in [dict(fl_poison_optimizer='invalid'), dict(fl_poison_start_round=0),
                       dict(fl_poison_start_round=1.5), dict(fl_poison_start_round=True)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.run_fl(fixtures.TinyForecast(), dict(self.config, **values), poison=True)
        with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('No poisoning yet')):
            report = self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_poison_optimizer='adam',
                                 fl_poison_start_round=3), rounds=1, poison=True)
        self.assertFalse(report['rounds'][0]['poisoning_active'])

    def test_one_evaluator_observes_every_updated_global_and_saves_each_round(self):
        model = fixtures.TinyForecast()
        config = dict(self.config, fl_poison_eval_batches=1, fl_poison_batch_size=8)
        evaluate = property_inference.evaluate_property_observation
        observations = []

        def check_observation(local, *args, **kwargs):
            self.assertIsNot(local, model)
            self.assertFalse(local.training)
            for name, value in local.state_dict().items():
                self.assertTrue(torch.equal(value, model.state_dict()[name]))
            path = Path(config['fl_poison_report'])
            if observations:
                saved = json.loads(path.read_text())
                self.assertEqual(len(saved['rounds']), len(observations) - 1)
            # The same held-out inputs are used every round for comparison.
            inputs = args[4]
            if observations:
                self.assertTrue(torch.equal(inputs, observations[0]))
            observations.append(inputs.clone())
            return evaluate(local, *args, **kwargs)

        with patch.object(property_inference, 'evaluate_property_observation', side_effect=check_observation):
            report = self.run_fl(model, config, rounds=3, poison=True)
        self.assertEqual(len(observations), 4)  # Initial reference + every global update.
        evaluator = report['evaluator_client_id']
        self.assertIn(evaluator, report['malicious_client_ids'])
        self.assertEqual([r['property_evaluation']['round'] for r in report['rounds']], [1, 2, 3])
        self.assertTrue(all(r['property_evaluation']['evaluator_client_id'] == evaluator for r in report['rounds']))
        self.assertEqual(json.loads(Path(config['fl_poison_report']).read_text()), report)

    def test_flame_clustering_weights_fallback_and_noise(self):
        import types
        for labels, sigma in [([0, 0, -1], 0.), ([-1, -1, -1], 0.), ([0, 0, -1], .1)]:
            with self.subTest(labels=labels, sigma=sigma):
                model = fixtures.TinyForecast()
                start = copy.deepcopy(model.state_dict())
                batches = self.batches + [tuple(t[:1] for t in self.batches[0])]
                states = []
                for batch in batches:
                    local = copy.deepcopy(model)
                    opt = torch.optim.SGD(local.parameters(), lr=.01)
                    for _ in range(2):
                        opt.zero_grad()
                        self.loss(local, batch).backward()
                        opt.step()
                    states.append(copy.deepcopy(local.state_dict()))
                names = [n for n, p in model.named_parameters() if p.requires_grad]
                flat = np.stack([torch.cat([(state[n] - start[n]).reshape(-1).double()
                                           for n in names]).numpy() for state in states])
                norms = np.linalg.norm(flat, axis=1) + 1e-12
                median = np.median(norms)
                weights = np.where(np.array(labels) != -1, np.minimum(1., median / norms), 0.)
                weights = weights / weights.sum() if weights.sum() else np.ones(3) / 3
                clusterer = Mock()
                clusterer.fit_predict.return_value = np.array(labels)
                factory = Mock(return_value=clusterer)
                with patch.dict('sys.modules', {'hdbscan': types.SimpleNamespace(HDBSCAN=factory)}), \
                     patch.object(torch, 'randn_like', side_effect=lambda t: torch.ones_like(t)):
                    report = self.run_fl(model, dict(self.config, num_clients=3,
                                                    fl_aggregation='flame', flame_sigma=sigma), batches=batches)
                factory.assert_called_once_with(min_cluster_size=2, min_samples=1,
                                                allow_single_cluster=True, metric='precomputed')
                from sklearn.metrics.pairwise import cosine_distances
                np.testing.assert_allclose(clusterer.fit_predict.call_args.args[0], cosine_distances(flat))
                np.testing.assert_allclose(report['rounds'][0]['client_weights'], weights)
                for name, value in model.state_dict().items():
                    if name in names:
                        expected = start[name] + sum((s[name] - start[name]) * w for s, w in zip(states, weights))
                        expected += (sigma * median) ** 2
                        torch.testing.assert_close(value, expected)
                    else:
                        self.assertTrue(torch.equal(value, start[name]))
                self.assertEqual(report['aggregation'], 'flame')
                self.assertEqual(report['rounds'][0]['flame']['all_rejected_fallback'], all(x == -1 for x in labels))

    def test_flame_poisoning_evaluates_updated_global(self):
        import types
        clusterer = Mock()
        clusterer.fit_predict.return_value = np.array([0, 0])
        with patch.dict('sys.modules', {'hdbscan': types.SimpleNamespace(HDBSCAN=Mock(return_value=clusterer))}):
            config = dict(self.config, fl_aggregation='flame', flame_sigma=0.)
            report = self.run_fl(fixtures.TinyForecast(), config, poison=True)
        self.assertEqual(report['design']['preparation_origin'], 'malicious_client_flame')
        diagnostics = report['rounds'][0]['flame']
        expected = [{'client_id': c, 'weight': report['rounds'][0]['client_weights'][c]}
                    for c in report['malicious_client_ids']]
        self.assertEqual(diagnostics['malicious_update_weights'], expected)
        self.assertEqual(diagnostics['malicious_updates_aggregated'], len(expected))
        self.assertEqual(diagnostics['malicious_aggregation_weight'], sum(e['weight'] for e in expected))
        self.assertEqual(report['rounds'][0]['property_evaluation']['round'], 1)
        self.assertEqual(self.worker.poison_feasibility_results['preparation_origin'], 'malicious_client_flame')
        self.assertEqual(json.loads(Path(config['fl_poison_report']).read_text()), report)

    def test_flame_configuration_validation(self):
        import types
        with self.assertRaisesRegex(ValueError, 'fl_aggregation'):
            self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_aggregation='unknown'))
        with self.assertRaisesRegex(ValueError, 'flame_sigma'):
            self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_aggregation='flame', flame_sigma=-1))
        with patch.dict('sys.modules', {'hdbscan': None}):
            with self.assertRaisesRegex(ImportError, 'ts-inverse'):
                self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_aggregation='flame'))
        with patch.dict('sys.modules', {'hdbscan': types.SimpleNamespace()}):
            with self.assertRaisesRegex(ValueError, 'two clients'):
                self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_aggregation='flame', num_clients=1))


    def test_joint_loss_gradients_and_single_forward(self):
        import types
        for aggregation, coefficient in [('fedavg', 0.), ('fedavg', 1.), ('flame', 2.)]:
            with self.subTest(aggregation=aggregation, coefficient=coefficient):
                model = fixtures.TinyForecast()
                original = self.worker._property_measurement_batch
                observed = []
                expected_gradients = {}
                original_step = torch.optim.SGD.step
                def measure(local, batch, setup, captured):
                    before = len(local.calls)
                    result = original(local, batch, setup, captured)
                    outputs, targets, _, phi, s = result
                    self.assertEqual(len(local.calls), before + 1)
                    self.assertFalse(local.training)
                    self.assertFalse(local.decoder.projection.weight.requires_grad)
                    for x, y in zip(batch[0], batch[1]):
                        self.assertTrue(any(torch.equal(x, row[0]) and torch.equal(y, row[1])
                                            for row in setup['preparation']))
                    # Both factors remain connected; both losses reach upstream weights.
                    individual = torch.nn.functional.mse_loss(s, phi[:, None].expand_as(s))
                    ensemble = torch.nn.functional.mse_loss(s.mean(1), phi)
                    prop = (1-setup['ensemble_weight'])*individual + setup['ensemble_weight']*ensemble
                    forecast = torch.nn.functional.mse_loss(outputs, targets)
                    parameters = [p for p in local.parameters() if p.requires_grad]
                    gp = torch.autograd.grad(prop, parameters, retain_graph=True)
                    gf = torch.autograd.grad(forecast, parameters, retain_graph=True)
                    self.assertTrue(any(torch.count_nonzero(g) for g in gp))
                    self.assertTrue(any(torch.count_nonzero(g) for g in gf))
                    for p, a, b in zip(parameters, gp, gf):
                        expected_gradients[id(p)] = a + coefficient*b
                    observed.append((local, forecast.item(), prop.item()))
                    return result
                def step(optimizer, *args, **kwargs):
                    for group in optimizer.param_groups:
                        for p in group['params']:
                            if id(p) in expected_gradients:
                                torch.testing.assert_close(p.grad, expected_gradients.pop(id(p)), atol=1e-6, rtol=1e-5)
                    return original_step(optimizer, *args, **kwargs)
                clusterer = Mock()
                clusterer.fit_predict.return_value = np.array([0, 0])
                config = dict(self.config, fl_aggregation=aggregation, flame_sigma=0.,
                              fl_poison_forecasting_loss_weight=coefficient, fl_poison_local_steps=2,
                              poison_gradient_coordinates=[{'channel': 'HUFL', 'hidden_coordinate': 0},
                                                           {'channel': 'MUFL', 'hidden_coordinate': 2}])
                projection = copy.deepcopy(model.decoder.projection.state_dict())
                with patch.object(self.worker, '_property_measurement_batch', side_effect=measure), \
                     patch.object(torch.optim.SGD, 'step', step), \
                     patch.dict('sys.modules', {'hdbscan': types.SimpleNamespace(HDBSCAN=Mock(return_value=clusterer))}):
                    report = self.run_fl(model, config, poison=True)
                self.assertEqual(len(observed), 2)
                local = observed[0][0]
                self.assertEqual(len(local.calls), 2)
                self.assertFalse(local.decoder.projection._forward_pre_hooks)
                self.assertTrue(all(p.requires_grad for p in local.parameters()))
                self.assertEqual(expected_gradients, {})
                for name, value in local.decoder.projection.state_dict().items():
                    self.assertTrue(torch.equal(value, projection[name]))
                d = report['rounds'][0]['malicious_joint_objectives'][0]
                self.assertAlmostEqual(d['forecasting_mse'], np.mean([r[1] for r in observed]))
                self.assertAlmostEqual(d['property_loss'], np.mean([r[2] for r in observed]))
                self.assertAlmostEqual(d['total_loss'], d['property_loss'] + coefficient*d['forecasting_mse'], places=6)
                self.assertEqual(report['rounds'][0]['assigned_batch_sizes'], [3, 3])
                self.assertEqual(json.loads(Path(config['fl_poison_report']).read_text()), report)

    def test_joint_loss_validation_and_schedule(self):
        for value in [-1., float('nan'), float('inf'), 'invalid']:
            with self.assertRaisesRegex(ValueError, 'fl_poison_forecasting_loss_weight'):
                self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_poison_forecasting_loss_weight=value), poison=True)
        with self.assertRaisesRegex(ValueError, 'Update mixing was removed'):
            self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_poison_mix_enabled=True), poison=True)
        report = self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_poison_start_round=2,
                            fl_poison_optimizer='adam'), poison=True, rounds=2)
        self.assertEqual(report['rounds'][0]['malicious_joint_objectives'], [])
        self.assertEqual(len(report['rounds'][1]['malicious_joint_objectives']), 1)
        self.assertEqual(report['design']['fl_poison_forecasting_loss_weight'], 1.)
        self.assertNotIn('malicious_update_mixing', report['rounds'][1])


    def test_fixed_sparse_mask_across_clients_steps_and_rounds(self):
        model = fixtures.TinyForecast()
        original_measure = self.worker._property_measurement_batch
        original_step = torch.optim.Adam.step
        observations, expected_masks, starts = [], {}, {}
        def measure(local, batch, setup, captured):
            upstream = [(n, p) for n, p in local.named_parameters() if p.requires_grad]
            if id(local) not in starts:
                starts[id(local)] = copy.deepcopy(model.state_dict())
                observations.append(local)
            for name, p in upstream:
                if expected_masks:
                    self.assertTrue(torch.equal(p.detach()[~expected_masks[name]], starts[id(local)][name][~expected_masks[name]]))
            result = original_measure(local, batch, setup, captured)
            if not expected_masks:
                _, _, _, phi, s = result
                grads = torch.autograd.grad(torch.nn.functional.mse_loss(s, phi),
                                            [p for _, p in upstream], retain_graph=True)
                flat = torch.cat([g.abs().flatten() for g in grads])
                mask = torch.zeros_like(flat, dtype=torch.bool)
                mask[torch.topk(flat, max(1, int(.25*flat.numel())), sorted=False).indices] = True
                offset = 0
                for name, p in upstream:
                    expected_masks[name] = mask[offset:offset+p.numel()].view_as(p)
                    offset += p.numel()
            return result
        def step(opt, *args, **kwargs):
            local = observations[-1]
            for name, p in local.named_parameters():
                if name in expected_masks:
                    self.assertEqual(torch.count_nonzero(p.grad[~expected_masks[name]]).item(), 0)
            return original_step(opt, *args, **kwargs)
        config = dict(self.config, num_clients=4, fl_malicious_fraction=.5,
                      fl_poison_start_round=2, fl_poison_local_steps=3, fl_poison_optimizer='adam',
                      fl_poison_update_fraction=.25, fl_poison_forecasting_loss_weight=0.)
        with patch.object(self.worker, '_property_measurement_batch', side_effect=measure), \
             patch.object(torch.optim.Adam, 'step', step):
            report = self.run_fl(model, config, poison=True, rounds=3)
        self.assertEqual(len(observations), 4)  # Two clients, two active rounds.
        saved = torch.load(report['sparse_mask']['path'], weights_only=False)
        self.assertEqual(report['sparse_mask']['round'], 2)
        self.assertEqual(report['sparse_mask']['client_id'], min(report['malicious_client_ids']))
        for name, mask in expected_masks.items():
            self.assertEqual(saved['parameters'][name]['flat_indices'].tolist(), mask.flatten().nonzero().flatten().tolist())
        self.assertFalse(any('projection' in name for name in saved['parameters']))
        for local in observations:
            for name, p in local.named_parameters():
                if name in expected_masks:
                    self.assertTrue(torch.equal(p.detach()[~expected_masks[name]], starts[id(local)][name][~expected_masks[name]]))
            self.assertFalse(local.decoder.projection._forward_pre_hooks)
        for r in report['rounds'][1:]:
            for d in r['malicious_joint_objectives']:
                self.assertLessEqual(d['changed_parameters'], d['selected_parameters'])

    def test_sparse_fraction_validation_and_dense_equivalence(self):
        for value in [0, -1, 1.1, float('nan'), float('inf'), True, 'bad']:
            with self.assertRaisesRegex(ValueError, 'fl_poison_update_fraction'):
                self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_poison_update_fraction=value), poison=True)
        model = fixtures.TinyForecast()
        dense = copy.deepcopy(model)
        rng = torch.random.get_rng_state()
        self.run_fl(model, poison=True)
        torch.random.set_rng_state(rng)
        result = self.run_fl(dense, dict(self.config, fl_poison_update_fraction=1.), poison=True)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, dense.state_dict()[name]))
        self.assertEqual(result['sparse_mask']['realized_fraction'], 1.)
        delayed = self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_poison_update_fraction=.01,
                              fl_poison_start_round=3), poison=True, rounds=1)
        self.assertNotIn('sparse_mask', delayed)


    def test_previous_honest_mean_installed_before_sparse_preparation(self):
        import types
        import ts_inverse.workers.attack_ts_inverse_worker as module
        for aggregation, first_poison_round in [('fedavg', 1), ('flame', 2)]:
            with self.subTest(aggregation=aggregation, first_poison_round=first_poison_round):
                model = fixtures.TinyForecast()
                copies, round_starts, round_clients, measured = [], [], [], []
                original_load = torch.nn.Module.load_state_dict
                original_measure = self.worker._property_measurement_batch
                def clone(obj):
                    result = copy.deepcopy(obj)
                    if obj is model:
                        copies.append(result)
                    return result
                def load(obj, state, *args, **kwargs):
                    if obj is model:
                        round_starts.append(copy.deepcopy(model.state_dict()))
                        round_clients.append([copy.deepcopy(c.state_dict()) for c in copies[-4:]])
                    return original_load(obj, state, *args, **kwargs)
                def measure(local, *args):
                    measured.append((len(round_starts), copy.deepcopy(local.state_dict())))
                    return original_measure(local, *args)
                clusterer = Mock()
                clusterer.fit_predict.return_value = np.array([0, -1, 0, 0])
                config = dict(self.config, num_clients=4, fl_malicious_fraction=.5,
                              fl_poison_start_round=first_poison_round, fl_poison_local_steps=2,
                              fl_poison_optimizer='adam', fl_poison_update_fraction=.25,
                              fl_poison_forecasting_loss_weight=0., fl_poison_benign_remainder=True,
                              fl_aggregation=aggregation, flame_sigma=0.)
                batches = [self.batches[0], tuple(t[:1] for t in self.batches[1])]
                with patch.object(module, 'deepcopy', side_effect=clone), \
                     patch.object(torch.nn.Module, 'load_state_dict', load), \
                     patch.object(self.worker, '_property_measurement_batch', side_effect=measure), \
                     patch.dict('sys.modules', {'hdbscan': types.SimpleNamespace(HDBSCAN=Mock(return_value=clusterer))}):
                    report = self.run_fl(model, config, rounds=3, poison=True, batches=batches)
                payload = torch.load(report['sparse_mask']['path'], weights_only=False)
                masks = {}
                for name, value in payload['parameters'].items():
                    mask = torch.zeros(value['shape'], dtype=torch.bool)
                    mask.flatten()[value['flat_indices']] = True
                    masks[name] = mask
                honest = [c for c in range(4) if c not in report['malicious_client_ids']]
                def baseline(r, name):
                    if r == 0:
                        return round_starts[r][name]
                    delta = sum((round_clients[r-1][c][name] - round_starts[r-1][name])/len(honest) for c in honest)
                    return round_starts[r][name] + delta
                for r in range(first_poison_round-1, 3):
                    for client in report['malicious_client_ids']:
                        state = round_clients[r][client]
                        for name, value in state.items():
                            mask = masks.get(name, torch.zeros_like(value, dtype=torch.bool))
                            self.assertTrue(torch.equal(value[~mask], baseline(r, name)[~mask]))
                    rows = report['rounds'][r]['malicious_joint_objectives']
                    self.assertTrue(all(d['benign_remainder_source_round'] == (r if r else None) for d in rows))
                    self.assertTrue(all(d['changed_parameters'] <= d['selected_parameters'] for d in rows))
                # With warmup, one initial unmodified forward selects the mask;
                # all actual training forwards then see the installed remainder.
                for index, (r, state) in enumerate(measured):
                    if index == 0 and first_poison_round > 1:
                        for name, value in state.items():
                            self.assertTrue(torch.equal(value, round_starts[r][name]))
                        continue
                    for name, value in state.items():
                        mask = masks.get(name, torch.zeros_like(value, dtype=torch.bool))
                        self.assertTrue(torch.equal(value[~mask], baseline(r, name)[~mask]))
                for result in report['rounds']:
                    self.assertEqual(result['benign_remainder_cache']['client_ids'], honest)
                self.assertEqual(json.loads(Path(config['fl_poison_report']).read_text()), report)
                self.assertFalse(model.decoder.projection._forward_pre_hooks)

    def test_benign_remainder_requires_sparse_mask(self):
        with self.assertRaisesRegex(ValueError, 'requires fl_poison_update_fraction'):
            self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_poison_benign_remainder=True), poison=True)


    def test_sgd_cosine_correction_first_step_preserves_norm(self):
        for weight in [.5, 100.]:
            p = torch.nn.Parameter(torch.tensor([0., 0.], dtype=torch.float64))
            p.grad = torch.tensor([1., 0.], dtype=torch.float64)
            result = self.worker._align_sgd_step([p], [torch.tensor([0., 1.], dtype=torch.float64)], .01, weight)
            self.assertEqual(result['active'], 1.)
            self.assertGreater(result['cosine_after'], result['cosine_before'])
            self.assertAlmostEqual(result['update_norm_before'], result['update_norm_after'], places=12)
            torch.optim.SGD([p], lr=.01).step()
            self.assertAlmostEqual(p.norm().item(), .01)
            self.assertGreater(p[1].item(), 0.)
        before = p.grad.clone()
        result = self.worker._align_sgd_step([p], [torch.zeros_like(p)], .01, .5)
        self.assertEqual(result['active'], 0.)
        torch.testing.assert_close(p.grad, before)

    def test_single_step_cosine_changes_training_after_warmup(self):
        model = fixtures.TinyForecast()
        without = copy.deepcopy(model)
        config = dict(self.config, fl_poison_start_round=2, fl_poison_local_steps=1,
                      fl_poison_delta_l2_weight=0., fl_poison_delta_cosine_weight=.5)
        rng = torch.random.get_rng_state()
        report = self.run_fl(model, config, rounds=2, poison=True)
        torch.random.set_rng_state(rng)
        self.run_fl(without, dict(config, fl_poison_delta_cosine_weight=0.), rounds=2, poison=True)
        entries = report['rounds'][1]['cosine_step_diagnostics']
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry['active'], 1.)
        self.assertGreater(entry['cosine_after'], entry['cosine_before'])
        self.assertGreater(entry['directional_correction_norm'], 0.)
        self.assertAlmostEqual(entry['update_norm_before'], entry['update_norm_after'], places=7)
        self.assertEqual(report['rounds'][1]['malicious_joint_objectives'][0]['delta_cosine_active'], 1.)
        self.assertTrue(any(not torch.equal(p, dict(without.named_parameters())[name])
                            for name, p in model.named_parameters()))

    def test_delta_distance_values_and_gradients(self):
        import ast
        import inspect
        import textwrap
        source = ast.parse(textwrap.dedent(inspect.getsource(self.worker.run_federated_training)))
        helper = next(n for n in source.body[0].body if isinstance(n, ast.FunctionDef) and n.name == 'delta_distances')
        model = fixtures.TinyForecast().double()
        names = [n for n, _ in model.named_parameters()]
        namespace = dict(torch=torch, names=names)
        exec(compile(ast.Module(body=[helper], type_ignores=[]), '<delta_distances>', 'exec'), namespace)
        start = {n: p.detach().clone() for n, p in model.named_parameters()}
        reference = {n: torch.randn_like(p) * .01 for n, p in model.named_parameters()}
        cosine, l2, valid = namespace['delta_distances'](model, start, reference)
        self.assertFalse(valid)  # First local step: undefined cosine, finite L2 gradient.
        self.assertEqual(cosine.item(), 0.)
        grads = torch.autograd.grad(l2, list(model.parameters()))
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(torch.count_nonzero(g) for g in grads))
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p)*.03)
        cosine, l2, valid = namespace['delta_distances'](model, start, reference)
        delta = torch.cat([(p-start[n]).flatten() for n, p in model.named_parameters()])
        ref = torch.cat([reference[n].flatten() for n in names])
        expected_cos = 1-torch.nn.functional.cosine_similarity(delta, ref, dim=0)
        expected_l2 = torch.linalg.vector_norm(delta-ref)
        self.assertTrue(valid)
        torch.testing.assert_close(cosine, expected_cos)
        torch.testing.assert_close(l2, expected_l2)
        actual = torch.autograd.grad(.2*cosine+.7*l2, list(model.parameters()))
        expected = torch.autograd.grad(.2*expected_cos+.7*expected_l2, list(model.parameters()))
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        zero_reference = {n: torch.zeros_like(v) for n, v in reference.items()}
        self.assertFalse(namespace['delta_distances'](model, start, zero_reference)[2])

    def test_delta_regularization_previous_round_and_no_mask(self):
        import types
        import ts_inverse.workers.attack_ts_inverse_worker as module
        for aggregation in ['fedavg', 'flame']:
            model = fixtures.TinyForecast()
            config = dict(self.config, fl_poison_delta_cosine_weight=.2, fl_poison_delta_l2_weight=.3,
                          fl_poison_forecasting_loss_weight=0., fl_poison_local_steps=2,
                          fl_aggregation=aggregation, flame_sigma=0.)
            copies, starts, clients = [], [], []
            original_load = torch.nn.Module.load_state_dict
            def clone(obj):
                result = copy.deepcopy(obj)
                if obj is model:
                    copies.append(result)
                return result
            def load(obj, state, *args, **kwargs):
                if obj is model:
                    starts.append(copy.deepcopy(model.state_dict()))
                    clients.append([copy.deepcopy(c.state_dict()) for c in copies[-2:]])
                return original_load(obj, state, *args, **kwargs)
            clusterer = Mock()
            clusterer.fit_predict.return_value = np.array([0, 0])
            with patch.object(module, 'deepcopy', side_effect=clone), \
                 patch.object(torch.nn.Module, 'load_state_dict', load), \
                 patch.dict('sys.modules', {'hdbscan': types.SimpleNamespace(HDBSCAN=Mock(return_value=clusterer))}):
                report = self.run_fl(model, config, poison=True, rounds=3)
            honest = next(c for c in range(2) if c not in report['malicious_client_ids'])
            self.assertNotIn('sparse_mask', report)
            for r in range(3):
                d = report['rounds'][r]['malicious_joint_objectives'][0]
                self.assertEqual(d['delta_reference_round'], r if r else None)
                self.assertEqual(d['delta_cosine_active'], 1. if r else 0.)
                self.assertAlmostEqual(d['total_loss'], d['property_loss'] + .3*d['delta_l2_loss'], places=5)
                if r:
                    # Independently calculate both penalties on the first local step:
                    # delta is zero, target is exactly the preceding honest delta.
                    ref_norm = torch.linalg.vector_norm(torch.cat([
                        (clients[r-1][honest][n]-starts[r-1][n]).flatten() for n, _ in model.named_parameters()]))
                    self.assertGreaterEqual(d['delta_l2_loss']*2 + 1e-7, ref_norm.item())
                    self.assertGreater(d['delta_l2_loss'], 0.)
                for client in report['malicious_client_ids']:
                    self.assertTrue(torch.equal(clients[r][client]['decoder.projection.weight'], starts[r]['decoder.projection.weight']))
            self.assertEqual(json.loads(Path(config['fl_poison_report']).read_text()), report)

    def test_delta_regularization_validation(self):
        for key in ['fl_poison_delta_cosine_weight', 'fl_poison_delta_l2_weight']:
            for value in [-1., float('inf'), float('nan'), 'bad']:
                with self.assertRaisesRegex(ValueError, key):
                    self.run_fl(fixtures.TinyForecast(), dict(self.config, **{key: value}), poison=True)
        with self.assertRaisesRegex(ValueError, 'Delta regularization requires'):
            self.run_fl(fixtures.TinyForecast(), dict(self.config, fl_poison_delta_cosine_weight=1.,
                        fl_poison_update_fraction=.01), poison=True)


if __name__ == '__main__':
    unittest.main()
