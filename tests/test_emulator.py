#!/usr/bin/env python3
"""Check C inference, portable exports, likelihoods and offline GSM training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

import fkpt2
from fkpt2_emulator import export_model, generate_dataset, train_dataset

ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE = ROOT / "fkpt2-emulate"
CC = "cc"


def state(activation="relu", *, transform="arcsinh_std", gsm=False, pca=False):
    rng = np.random.default_rng(8453)
    networks = []
    ny = 6
    for ell in (0, 2):
        networks.append({"moment": ell, "activation": activation,
            "coefs": [rng.normal(0, .3, (3, 7)).tolist(), rng.normal(0, .2, (7, 3)).tolist()],
            "intercepts": [rng.normal(0, .1, 7).tolist(), rng.normal(0, .1, 3).tolist()],
            "betas": [rng.normal(1, .2, 7).tolist()], "gammas": [rng.normal(.1, .1, 7).tolist()]})
    result = {"model_family": "sklearn_by_moment", "param_columns": ["Omega_m", "h", "logAs"],
        "moments": [0, 2], "models": networks, "bounds": [[.2, .4], [.6, .8], [2.1, 4.0]],
        "omegam_range": [.2, .4], "h_range": [.6, .8], "logAs_range": [2.1, 4.0],
        "param_mean": [.30, .67, 3.04], "param_std": [.06, .03, .3],
        "target_mean": rng.normal(0, .3, ny).tolist(), "target_std": rng.uniform(.1, .5, ny).tolist(),
        "target_scale": rng.uniform(.001, .1, ny).tolist(), "target_transform": transform,
        "target_floor": .001, "target_shape": [2, 1, 3], "theta_arcmin": [1, 2, 3],
        "metadata": {"redshift": .5, "scientific_use": "synthetic test only"}}
    if gsm:
        result.update(observable="gsm", s=[20, 70, 130], ells=[0, 2])
    if pca:
        result.update(model_family="single_mlp", **{k: v for k, v in networks[0].items() if k != "moment"})
        result.update(use_pca_targets=True, coeff_mean=[.1, -.1, .4], coeff_std=[.2, .6, 1.2],
                      pca_components=rng.normal(0, .2, (3, 6)).tolist(), pca_mean=rng.normal(0, .1, 6).tolist())
    return result


def reference(raw, theta):
    # An independent implementation of 3ptWL's saved inference equations.
    x = (np.asarray(theta) - raw["param_mean"]) / raw["param_std"]
    if "input_whitening" in raw:
        x = x @ np.asarray(raw["input_whitening"])
    models = raw["models"] if raw["model_family"] == "sklearn_by_moment" else [raw]
    pieces = []
    for m in models:
        y = x.copy()
        for j, (w, b) in enumerate(zip(m["coefs"], m["intercepts"])):
            y = y @ np.asarray(w) + b
            if j < len(m["coefs"]) - 1:
                act = m["activation"]
                if act == "relu": y = np.maximum(y, 0)
                elif act == "tanh": y = np.tanh(y)
                elif act == "logistic": y = 1/(1+np.exp(-y))
                elif act == "gated":
                    beta, gamma = np.asarray(m["betas"][j]), np.asarray(m["gammas"][j])
                    y = (gamma + (1-gamma)/(1+np.exp(-beta*y)))*y
        pieces.append(y)
    y = np.concatenate(pieces, axis=-1)
    if raw.get("use_pca_targets"):
        y = (y*np.asarray(raw["coeff_std"])+raw["coeff_mean"]) @ np.asarray(raw["pca_components"]) + raw["pca_mean"]
    y = y * np.asarray(raw["target_std"]) + raw["target_mean"]
    if raw["target_transform"] == "arcsinh_std": return np.sinh(y)*raw["target_scale"]
    if raw["target_transform"] == "log10_positive": return np.maximum(10**y-raw["target_floor"], raw["target_floor"])
    return y


class EmulatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="fkpt2-emulator-test-")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "test.fkem"

    def load(self, raw):
        export_model(raw, self.path)
        return fkpt2.Emulator(self.path)

    def test_numpy_parity_all_activations_transforms_and_pca(self):
        rng = np.random.default_rng(123)
        points = rng.uniform([.2, .6, 2.1], [.4, .8, 4.0], (32, 3))
        points = np.vstack([points, [.2, .6, 2.1], [.4, .8, 4.0]])
        for activation in ("identity", "relu", "tanh", "logistic", "gated"):
            for transform in ("linear", "arcsinh_std", "log10_positive"):
                for pca in (False, True):
                    with self.subTest(activation=activation, transform=transform, pca=pca):
                        raw = state(activation, transform=transform, pca=pca)
                        model = self.load(raw)
                        np.testing.assert_allclose(model.predict(points), reference(raw, points), rtol=3e-14, atol=1e-15)
                        np.testing.assert_allclose(model.predict(dict(zip(model.parameter_names, points[0]))), reference(raw, points[0]), atol=1e-15)
                        self.assertEqual(model.metadata["redshift"], .5)
        # Also exercise upstream JSON's named range fields rather than bounds.
        raw = state()
        del raw["bounds"]
        np.testing.assert_allclose(self.load(raw).predict(points), reference(raw, points), atol=1e-15)

    def test_full_input_whitening_folds_into_c_weights(self):
        points=np.random.default_rng(618).uniform([.2,.6,2.1],[.4,.8,4.],(36,3))
        for pca in (False,True):
            raw=state('gated',pca=pca)
            raw['input_whitening']=[[1.,.3,-.1],[.2,1.4,.4],[-.1,.2,.8]]
            model=self.load(raw)
            np.testing.assert_allclose(model.predict(points),reference(raw,points),rtol=5e-14,atol=1e-15)
            self.assertTrue(model.metadata['input_preconditioning']['folded_into_first_layer'])
        for matrix in ([[1,0],[0,1]],np.zeros((3,3)),np.full((3,3),np.nan)):
            raw=state();raw['input_whitening']=np.asarray(matrix).tolist()
            with self.assertRaises(ValueError):self.load(raw)

    def test_cli_streaming_and_native_api(self):
        raw = state("gated")
        self.load(raw)
        points = [[.3, .7, 3.05], [.2, .6, 2.1], [.4, .8, 4.0]]
        proc = subprocess.run([str(EXECUTABLE), str(self.path)],
            input="\n".join(" ".join(map(str, p)) for p in points), text=True, capture_output=True, check=True)
        np.testing.assert_allclose(np.loadtxt(proc.stdout.splitlines()), reference(raw, points), atol=1e-15)
        probe = Path(self.temp.name)/"probe"
        subprocess.run([*shlex.split(CC), "-std=c17", "-I", str(ROOT/"include"),
            str(ROOT/"tests/fixtures/emulator/probe.c"), str(ROOT/"libfkpt2.a"),
            "-lm", "-pthread", "-o", str(probe)], check=True)
        proc = subprocess.run([str(probe), str(self.path)], check=True, text=True, capture_output=True)
        np.testing.assert_allclose(np.fromstring(proc.stdout, sep="\n"), reference(raw, [.3, .7, 3.05]), atol=1e-15)

    def test_likelihood_against_dense_covariance_and_data_selection(self):
        model = self.load(state())
        theta = [.3, .7, 3.1]
        y = model.predict(theta)
        idx = [5, 0, 3]
        cov = np.array([[2, .2, .1], [.2, 1, -.1], [.1, -.1, 3]]) * 1e-5
        data = y[idx] + [.001, -.003, .002]
        residual = data-y[idx]
        expected = -.5 * residual @ np.linalg.solve(cov, residual)
        like = model.likelihood(data, cov, indices=idx)
        self.assertAlmostEqual(like(theta), expected, places=12)
        self.assertEqual(like([.1, .7, 3.1]), -np.inf)
        self.assertEqual(like([np.nan, .7, 3.1]), -np.inf)
        normalized = model.likelihood(data, cov, indices=idx, normalize=True)
        self.assertAlmostEqual(normalized(theta), expected-.5*np.linalg.slogdet(2*np.pi*cov)[1], places=12)
        # Copied data/covariance keep a likelihood stable if inputs are reused.
        data[:] = 0
        cov[:] = 0
        self.assertAlmostEqual(like(theta), expected, places=12)
        for data, cov, indices in (([1], [[0]], [0]), ([1], [[1]], [.5]),
                                   ([1], [[1]], [100]), ([1], [[1]], None),
                                   ([1, 2], [[1, 1], [0, 1]], [0, 1])):
            with self.assertRaises(ValueError): model.likelihood(data, cov, indices=indices)

    def test_domain_errors_and_concurrent_predictions(self):
        model = self.load(state("logistic"))
        for theta in ([0, .7, 3], [.3, .7], [.3, np.nan, 3], [.3, np.inf, 3], {}, {"h": .7}):
            with self.assertRaises(ValueError): model.predict(theta)
        point = [.3, .7, 3]
        expected = model.predict(point)
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(model.predict, [point]*64))
        for result in results: np.testing.assert_array_equal(result, expected)
        self.assertEqual(model.predict(np.empty((0, 3))).shape, (0, 6))

    def test_gsm_layout_and_ap_projection(self):
        raw = state(gsm=True)
        # Constant multipoles give an independent isotropic-dilation check.
        raw["models"][0]["coefs"][-1] = np.zeros((7, 3)).tolist()
        raw["models"][1]["coefs"][-1] = np.zeros((7, 3)).tolist()
        raw["models"][0]["intercepts"][-1] = [1]*3
        raw["models"][1]["intercepts"][-1] = [.1]*3
        raw.update(target_transform="linear", target_mean=[0]*6, target_std=[1]*6)
        model = self.load(raw)
        np.testing.assert_array_equal(model.gsm([.3, .7, 3]), [[20, 1, .1], [70, 1, .1], [130, 1, .1]])
        got = model.gsm([.3, .7, 3], s=[40, 80], q_parallel=1.1, q_perp=1.1)
        np.testing.assert_allclose(got[:, 1:], [[1, .1], [1, .1]], atol=1e-14)
        got = model.gsm([.3, .7, 3], s=[40, 80], q_parallel=1.1, q_perp=.95)
        mu, weight = np.polynomial.legendre.leggauss(256)
        mup = 1.1*mu/np.sqrt(1.1**2*mu**2+.95**2*(1-mu**2))
        xi = 1+.1*(3*mup*mup-1)/2
        expected = [np.sum(xi*weight)/2, 5/2*np.sum(xi*weight*(3*mu*mu-1)/2)]
        np.testing.assert_allclose(got[:, 1:], [expected]*2, atol=1e-14)
        with self.assertRaises(ValueError): model.gsm([.3, .7, 3], q_parallel=1.2)
        with self.assertRaises(ValueError): self.load(state()).gsm([.3, .7, 3])

    def test_reject_bad_exports_and_corrupt_files(self):
        for change in ({"param_std": [0, 1, 1]}, {"target_std": [np.nan]*6},
                       {"bounds": [[1, 0]]*3}, {"target_transform": "unknown"}):
            raw = state()
            raw.update(change)
            with self.assertRaises(ValueError): export_model(raw, self.path)
        self.load(state())
        valid = self.path.read_bytes()
        variants = [valid[:i] for i in (0, 7, 8, 48, len(valid)//2, len(valid)-1)]
        variants += [valid+b"x", b"BADMAGIC"+valid[8:], valid[:8]+(2).to_bytes(4,"little")+valid[12:]]
        for raw in variants:
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError): fkpt2.Emulator(self.path)
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "Cannot open emulator"): fkpt2.Emulator(self.path)

    def test_training_and_independent_test_split(self):
        rng = np.random.default_rng(144)
        x = rng.uniform(-1, 1, (120, 2))
        y = np.column_stack([.02*x[:, 0] + .01*x[:, 1], .015*x[:, 0]-.01*x[:, 1]])
        dataset = Path(self.temp.name)/"training.npz"
        np.savez(dataset, X=x, y=y, param_columns=["a", "b"], bounds=[[-1,1]]*2,
            s=[40, 80], ells=[0], metadata=json.dumps({"scientific_use": "synthetic test only"}))
        raw = train_dataset(dataset, self.path, layers=(12,), epochs=200, patience=40,
                            batch_size=32, learning_rates=(.01, .003), whiten_inputs=True)
        model = fkpt2.Emulator(self.path)
        heldout = np.load(self.path.with_suffix(".test.npz"))
        predicted = model.predict(heldout["X"])
        np.testing.assert_allclose(predicted, heldout["prediction"], rtol=3e-14, atol=1e-16)
        self.assertLess(np.sqrt(np.mean((predicted-heldout["truth"])**2)), .001)
        split = raw["metadata"]["training"]
        ids = [set(split[k]) for k in ("train_indices", "validation_indices", "test_indices")]
        self.assertEqual(sum(map(len, ids)), len(x))
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        training=x[split['train_indices']]
        np.testing.assert_allclose(raw['param_mean'],training.mean(axis=0),atol=1e-15)
        normalized=(training-raw['param_mean'])/raw['param_std']
        white=normalized@np.asarray(raw['input_whitening'])
        np.testing.assert_allclose(np.cov(white,rowvar=False),np.eye(2),atol=1e-14)

    def test_generator_rejects_inconsistent_spectrum_policy(self):
        for config in ({"parameters": {"Om": [.2,.4]}, "spectrum": "missing"},
                       {"parameters": {"class.h": [.6,.8]}, "spectrum": "missing"},
                       {"parameters": {"clpt_b1": [0,1]}},
                       {"parameters": {"clpt_b1": [0,1]}, "spectrum": "missing", "class": {}}):
            with self.assertRaises(ValueError): generate_dataset(config, self.path.with_suffix(".npz"), samples=12)

    def test_explicit_training_design_is_preserved_and_resume_checks_it(self):
        config={'parameters':{'clpt_b1':[.5,.8]}, 'spectrum':str(ROOT/'tests/fkpt/Input/pkl_z05.dat'),
                's_range':[40,80], 'ns':2}
        points=np.linspace(.51,.79,12)[:,None];output=self.path.with_suffix('.npz')
        def target(task):
            v=task[1][0]
            return np.array([[40,v,2*v,3*v],[80,v+1,2*v+1,3*v+1]])
        with patch('fkpt2_emulator._parallel_training_target',target):
            generate_dataset(config,output,samples=12,sample_points=points)
            generate_dataset(config,output,samples=12,sample_points=points)
            with np.load(output,allow_pickle=False) as data:np.testing.assert_array_equal(data['X'],points)
            with self.assertRaisesRegex(ValueError,'different design'):
                generate_dataset(config,output,samples=12,sample_points=points+.001)
            with self.assertRaisesRegex(ValueError,'distinct'):
                generate_dataset(config,output,samples=12,sample_points=np.repeat(points[:1],12,axis=0))

    def test_generator_checkpoint_and_resume(self):
        config = {"parameters": {"clpt_b1": [.5,.8]},
                  "spectrum": str(ROOT/"tests/fkpt/Input/pkl_z05.dat"), "s_range": [40, 80], "ns": 2}
        output = self.path.with_suffix(".npz")
        calls = []

        def compute(k, p, *, parameters):
            if len(calls) == 5:
                raise RuntimeError("simulated solver failure")
            calls.append(parameters["clpt_b1"])
            v = parameters["clpt_b1"]
            return SimpleNamespace(gsm=np.array([[40, v, 2*v, 3*v], [80, v+1, 2*v+1, 3*v+1]]))

        with patch.object(fkpt2, "compute", side_effect=compute):
            with self.assertRaisesRegex(RuntimeError, "simulated solver failure"):
                generate_dataset(config, output, samples=12)
        with np.load(output, allow_pickle=False) as saved:
            self.assertEqual(len(saved["y"]), 5)
        calls.clear()

        def complete(k, p, *, parameters):
            v = parameters["clpt_b1"]
            calls.append(v)
            return SimpleNamespace(gsm=np.array([[40, v, 2*v, 3*v], [80, v+1, 2*v+1, 3*v+1]]))

        with patch.object(fkpt2, "compute", side_effect=complete):
            generate_dataset(config, output, samples=12)
        self.assertEqual(len(calls), 7)
        with np.load(output, allow_pickle=False) as saved:
            self.assertEqual(saved["y"].shape, (12, 6))
            np.testing.assert_array_equal(saved["X"][:, 0], saved["y"][:, 0])
        with self.assertRaisesRegex(ValueError, "different design/configuration"):
            generate_dataset(config, output, samples=12, seed=987)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path, default=EXECUTABLE)
    parser.add_argument("--cc", default="cc")
    args, rest = parser.parse_known_args()
    EXECUTABLE = args.executable.resolve()
    CC = args.cc
    unittest.main(argv=[__file__, *rest])
