"""Train GSM surrogates and export dense networks to the portable C runtime.

Inference lives in fkpt2.Emulator (C); this module is only an offline workflow.
Only NumPy is required for training/export. Cosmological data generation uses
native CLASS or classy. No pickle or executable model deserialization is used.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import tempfile
import time

import numpy as np


ACTIVATIONS = {"identity": 0, "relu": 1, "tanh": 2, "logistic": 3, "gated": 4}
TRANSFORMS = {"linear": 0, "arcsinh_std": 1, "log10_positive": 2}
MAX_WEIGHTS = 64_000_000


def _array(value, shape=None, *, positive=False):
    a = np.asarray(value, dtype=np.float64)
    if (shape is not None and a.shape != shape) or not np.all(np.isfinite(a)):
        raise ValueError(f"Expected finite array with shape {shape}, got {a.shape}")
    if positive and np.any(a <= 0):
        raise ValueError("Normalization scales must be positive")
    return a


def _networks(state):
    family = state.get("model_family", "single_mlp")
    if family == "sklearn_by_moment":
        models = state["models"]
        if [m["moment"] for m in models] != state["moments"]:
            raise ValueError("Model order must match moments order")
        if state.get("use_pca_targets", False):
            raise ValueError("PCA with separate multipole networks is unsupported")
    elif family == "single_mlp":
        models = [state]
    else:
        raise ValueError(f"Unsupported model family: {family}")
    whitening = state.get("input_whitening")
    if whitening is not None:
        dimension = len(state["param_columns"])
        whitening = _array(whitening, (dimension, dimension))
        if np.linalg.matrix_rank(whitening) != dimension:
            raise ValueError("Input whitening must be nonsingular")
    result = []
    for model in models:
        weights = [np.array(w, dtype=float, copy=True) for w in model["coefs"]]
        biases = [np.array(b, dtype=float, copy=True) for b in model["intercepts"]]
        if not weights or len(weights) != len(biases) or len(weights) > 128:
            raise ValueError("Expected one bias vector per layer (1..128 layers)")
        # Training uses ((theta - mean) / std) @ whitening. Folding this
        # affine rotation into W0 preserves the version-1 C runtime exactly.
        if whitening is not None:
            weights[0] = whitening @ weights[0]
        # Fold PCA reconstruction into the final affine layer; C inference then
        # exactly reproduces the upstream NumPy operation without a PCA runtime.
        if state.get("use_pca_targets", False):
            nc = biases[-1].size
            cs = _array(state["coeff_std"], (nc,), positive=True)
            cm = _array(state["coeff_mean"], (nc,))
            pc = _array(state["pca_components"])
            if pc.ndim != 2 or pc.shape[0] != nc:
                raise ValueError("Invalid PCA components")
            pm = _array(state["pca_mean"], (pc.shape[1],))
            weights[-1] = (weights[-1] * cs) @ pc
            biases[-1] = (biases[-1] * cs + cm) @ pc + pm
        activation = model.get("activation", state.get("activation", "relu"))
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation: {activation}")
        layers = []
        for j, (w, b) in enumerate(zip(weights, biases)):
            if w.ndim != 2 or not all(w.shape):
                raise ValueError("Each weight matrix must be nonempty and two-dimensional")
            w = _array(w)
            b = _array(b, (w.shape[1],))
            act = "identity" if j == len(weights) - 1 else activation
            layer = {"w": w, "b": b, "activation": act}
            if act == "gated":
                layer["beta"] = _array(model["betas"][j], b.shape)
                layer["gamma"] = _array(model["gammas"][j], b.shape)
            layers.append(layer)
        result.append(layers)
    return result


def export_model(state, filename):
    """Export a GSM training state or 3ptWL-mod saved JSON dictionary.

    WLCF states retain vector semantics; they are never relabelled as GSM.
    The binary stores input-major float64 matrices and all normalization data.
    """
    names = list(state["param_columns"])
    np_ = len(names)
    if not 1 <= np_ <= 1024 or len(set(names)) != np_:
        raise ValueError("Expected 1..1024 distinct parameter names")
    if any(not isinstance(n, str) or not n or "\0" in n or len(n.encode()) > 255 for n in names):
        raise ValueError("Invalid parameter name")
    if "bounds" in state:
        bounds = _array(state["bounds"], (np_, 2))
    else:
        keys = {"Omega_m": "omegam_range", "omegam": "omegam_range",
                "h": "h_range", "logAs": "logAs_range"}
        bounds = _array([state[keys[n]] for n in names], (np_, 2))
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Each parameter requires minimum < maximum")
    pm = _array(state["param_mean"], (np_,))
    ps = _array(state["param_std"], (np_,), positive=True)
    tm = _array(state["target_mean"])
    if tm.ndim != 1 or not 1 <= len(tm) <= 1_000_000:
        raise ValueError("Invalid target dimension")
    ny = len(tm)
    ts = _array(state["target_std"], (ny,), positive=True)
    transform = state.get("target_transform", "arcsinh_std")
    if transform not in TRANSFORMS:
        raise ValueError(f"Unsupported target transform: {transform}")
    scale = _array(state["target_scale"], (ny,), positive=True) if transform == "arcsinh_std" else np.ones(ny)
    floor = float(state.get("target_floor", 0))
    if not np.isfinite(floor) or floor < 0:
        raise ValueError("target_floor must be finite and nonnegative")
    kind = int(state.get("observable") == "gsm")
    s = _array(state["s"]) if kind else np.array([])
    ells = list(state["ells"]) if kind else []
    if kind and (s.ndim != 1 or not len(s) or np.any(s <= 0) or
                 np.any(np.diff(s) <= 0) or len(s) * len(ells) != ny or
                 not 1 <= len(ells) <= 64 or len(set(ells)) != len(ells) or
                 any(e not in (0, 2, 4, 6, 8) for e in ells)):
        raise ValueError("Invalid GSM separation grid or multipoles")
    nets = _networks(state)
    if not 1 <= len(nets) <= ny:
        raise ValueError("Invalid network count")
    total = 3 * ny + len(s)
    outputs = 0
    for net in nets:
        previous = np_
        for layer in net:
            w = layer["w"]
            if w.shape[0] != previous or max(w.shape) > 1_000_000:
                raise ValueError("Inconsistent layer dimensions")
            previous = w.shape[1]
            total += w.size + previous * (3 if layer["activation"] == "gated" else 1)
        outputs += previous
    if outputs != ny or total > MAX_WEIGHTS:
        raise ValueError("Output dimension mismatch or model exceeds 64 million coefficients")
    # Preserve scientific context and upstream output layout, excluding weights.
    metadata = dict(state.get("metadata", {}))
    for key in ("param_columns", "observable", "moments", "theta_arcmin", "target_shape",
                "target_representation", "upper_triangle_only", "theta_binning", "training_report"):
        if key in state:
            metadata[key] = state[key]
    metadata["format"] = "FKPT2NN/1"
    if state.get("input_whitening") is not None:
        metadata["input_preconditioning"] = {
            "kind": "full_affine_whitening", "folded_into_first_layer": True,
            "matrix": _array(state["input_whitening"], (np_, np_)).tolist()}
    raw = json.dumps(metadata, allow_nan=False, ensure_ascii=False).encode("utf-8")
    if len(raw) > 16_000_000 or b"\0" in raw:
        raise ValueError("Invalid or oversized metadata")
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=filename.name + ".", dir=filename.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            def uint(*v):
                f.write(struct.pack("<" + "I" * len(v), *v))

            def doubles(v):
                f.write(np.asarray(v, dtype="<f8").tobytes(order="C"))

            def string(v):
                uint(len(v))
                f.write(v)

            f.write(b"FKPT2NN\0")
            uint(1, kind, np_, ny, len(nets), len(s), len(ells), TRANSFORMS[transform])
            doubles([floor])
            string(raw)
            for i, name in enumerate(names):
                string(name.encode("utf-8"))
                doubles([*bounds[i], pm[i], ps[i]])
            for v in (tm, ts, scale, s):
                doubles(v)
            uint(*ells)
            offset = 0
            for net in nets:
                uint(offset, len(net))
                for layer in net:
                    uint(*layer["w"].shape, ACTIVATIONS[layer["activation"]])
                    doubles(layer["w"])
                    doubles(layer["b"])
                    if layer["activation"] == "gated":
                        doubles(layer["beta"])
                        doubles(layer["gamma"])
                offset += len(net[-1]["b"])
        os.replace(tmp, filename)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return filename


def _sigmoid(x):
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + z), z / (1 + z))


def _forward(x, weights, biases, betas, gammas, activation):
    cache = []
    for j, (w, b) in enumerate(zip(weights, biases)):
        z = x @ w + b
        if j == len(weights) - 1:
            return z, cache
        if activation == "gated":
            sig = _sigmoid(z * betas[j])
            y = (gammas[j] + (1 - gammas[j]) * sig) * z
        elif activation == "relu":
            sig = None
            y = np.maximum(z, 0)
        else:
            raise ValueError("Training supports gated or relu; export supports additional activations")
        cache.append((x, z, sig))
        x = y


def _fit_network(x, y, xv, yv, *, layers, activation, seed, epochs,
                 patience, batch_size, learning_rates):
    """NumPy Adam training, including learned beta/gamma in paper Eq. (4.1)."""
    rng = np.random.default_rng(seed)
    sizes = [x.shape[1], *layers, y.shape[1]]
    weights = [rng.normal(0, np.sqrt(2 / (a + b)), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    biases = [np.zeros(b) for b in sizes[1:]]
    betas = [np.ones(b) for b in layers]
    gammas = [np.zeros(b) for b in layers]
    params = weights + biases + (betas + gammas if activation == "gated" else [])
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    best = [p.copy() for p in params]
    best_loss = np.inf
    step = total_epochs = 0
    for stage, rate in enumerate(learning_rates):
        stale = 0
        batch = batch_size * 2**stage
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch):
                idx = order[start:start + batch]
                xb, yb = x[idx], y[idx]
                pred, cache = _forward(xb, weights, biases, betas, gammas, activation)
                delta = 2 * (pred - yb) / pred.size
                gw, gb = [None] * len(weights), [None] * len(biases)
                gbet, ggam = [None] * len(layers), [None] * len(layers)
                # Last layer input is the last hidden activation.
                if cache:
                    _, z, sig = cache[-1]
                    a = ((gammas[-1] + (1-gammas[-1])*sig)*z if activation == "gated" else np.maximum(z, 0))
                else:
                    a = xb
                gw[-1], gb[-1] = a.T @ delta, delta.sum(axis=0)
                delta = delta @ weights[-1].T
                for j in range(len(layers)-1, -1, -1):
                    a, z, sig = cache[j]
                    if activation == "gated":
                        slope = sig * (1 - sig)
                        gbet[j] = (delta * (1-gammas[j]) * z*z * slope).sum(axis=0)
                        ggam[j] = (delta * (1-sig) * z).sum(axis=0)
                        delta *= gammas[j] + (1-gammas[j])*(sig + z*betas[j]*slope)
                    else:
                        delta *= z > 0
                    gw[j], gb[j] = a.T @ delta, delta.sum(axis=0)
                    delta = delta @ weights[j].T
                grads = gw + gb + (gbet + ggam if activation == "gated" else [])
                step += 1
                for p, g, m, v in zip(params, grads, first, second):
                    m *= 0.9
                    m += 0.1 * g
                    v *= 0.999
                    v += 0.001 * g*g
                    p -= rate * (m / (1-0.9**step)) / (np.sqrt(v / (1-0.999**step)) + 1e-8)
            total_epochs += 1
            pred, _ = _forward(xv, weights, biases, betas, gammas, activation)
            loss = float(np.mean((pred - yv)**2))
            if not np.isfinite(loss):
                raise ValueError("Training diverged; reduce the learning rate")
            if loss < best_loss:
                best_loss = loss
                best = [p.copy() for p in params]
                stale = 0
            else:
                stale += 1
            if stale >= patience:
                break
        print(f"  lr={rate:g}, epochs={total_epochs}, best validation MSE={best_loss:.6g}", flush=True)
    for p, saved in zip(params, best):
        p[...] = saved
    return {"coefs": [p.tolist() for p in weights], "intercepts": [p.tolist() for p in biases],
            "betas": [p.tolist() for p in betas], "gammas": [p.tolist() for p in gammas],
            "activation": activation, "epochs": total_epochs, "validation_mse": best_loss}


def train_dataset(dataset, output, *, layers=(128, 128, 128, 128), activation="gated",
                  seed=12345, epochs=5000, patience=100, batch_size=64,
                  learning_rates=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6), whiten_inputs=False,
                  observable="gsm"):
    """Train separate networks per multipole at the dataset's redshift.

    The independent test split is never used for normalization or fitting.
    JSON state, binary model, and a held-out accuracy report are written.
    """
    if observable not in ("gsm", "vector"):
        raise ValueError("Training observable must be gsm or vector")
    output = Path(output)
    if output.suffix != ".fkem":
        raise ValueError("Training output must have the .fkem suffix")
    with np.load(dataset, allow_pickle=False) as d:
        x = _array(d["X"])
        y = _array(d["y"])
        names = d["param_columns"].tolist()
        bounds = _array(d["bounds"], (len(names), 2))
        s = _array(d["s"])
        ells = d["ells"].tolist()
        metadata = json.loads(str(d["metadata"]))
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 12 or
        x.shape[1] != len(names) or y.shape[1] != len(s)*len(ells) or
        np.any(bounds[:, 0] >= bounds[:, 1]) or
        np.any(x < bounds[:, 0]) or np.any(x > bounds[:, 1])):
        raise ValueError("Invalid training dataset; need >=12 finite samples within declared bounds")
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Duplicate parameter points would contaminate the independent data splits")
    if (activation not in ("gated", "relu") or not layers or any(n < 1 for n in layers) or
        epochs < 1 or patience < 1 or batch_size < 1 or not learning_rates or
        any(not np.isfinite(lr) or lr <= 0 for lr in learning_rates)):
        raise ValueError("Invalid training hyperparameters")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    n = max(1, len(x)//12)
    test, val, train = order[:n], order[n:2*n], order[2*n:]
    pm, ps = x[train].mean(axis=0), x[train].std(axis=0)
    if np.any(ps == 0):
        raise ValueError("Every input parameter must vary in the training split")
    scale = y[train].std(axis=0)
    scale[scale == 0] = 1
    yt = np.arcsinh(y / scale)
    tm, ts = yt[train].mean(axis=0), yt[train].std(axis=0)
    ts[ts == 0] = 1
    xn, yn = (x-pm)/ps, (yt-tm)/ts
    whitening = None
    if whiten_inputs:
        correlation = np.atleast_2d(np.cov(xn[train], rowvar=False))
        factor = np.linalg.cholesky(correlation)
        whitening = np.linalg.solve(factor, np.eye(len(names))).T
        xn = xn @ whitening
    models, report, predictions = [], [], []
    for i, ell in enumerate(ells):
        label = f"xi{ell}" if observable == "gsm" else f"observed multipole {ell}"
        print(f"Training {label} ({len(train)} train / {len(val)} validation / {len(test)} test)", flush=True)
        sl = slice(i*len(s), (i+1)*len(s))
        model = _fit_network(xn[train], yn[train, sl], xn[val], yn[val, sl],
            layers=layers, activation=activation, seed=seed+i, epochs=epochs,
            patience=patience, batch_size=batch_size, learning_rates=learning_rates)
        model["moment"] = ell
        models.append(model)
        pred, _ = _forward(xn[test], *[[np.asarray(v) for v in model[k]] for k in
                             ("coefs", "intercepts", "betas", "gammas")], activation)
        physical = np.sinh(pred * ts[sl] + tm[sl]) * scale[sl]
        if not np.all(np.isfinite(physical)):
            raise ValueError("Nonfinite held-out prediction; reduce the learning rate")
        residual = physical - y[test, sl]
        predictions.append(physical)
        report.append({"ell": ell, "test_rmse": float(np.sqrt(np.mean(residual**2))),
                       "test_max_absolute": float(np.max(np.abs(residual))),
                       "validation_mse": model["validation_mse"], "epochs": model["epochs"]})
    state = {"observable": observable, "model_family": "sklearn_by_moment", "param_columns": names,
        "bounds": bounds.tolist(), "param_mean": pm.tolist(), "param_std": ps.tolist(),
        "target_mean": tm.tolist(), "target_std": ts.tolist(), "target_scale": scale.tolist(),
        "target_transform": "arcsinh_std", "models": models, "moments": ells,
        "s": s.tolist(), "ells": ells, "metadata": metadata,
        "training_report": report}
    if whitening is not None:
        state["input_whitening"] = whitening.tolist()
    metadata["training"] = {"seed": seed, "layers": list(layers), "activation": activation,
        "epochs_per_stage": epochs, "patience": patience, "batch_size": batch_size,
        "learning_rates": list(learning_rates), "dataset": str(Path(dataset).resolve()),
        "train_indices": train.tolist(), "validation_indices": val.tolist(), "test_indices": test.tolist(),
        "input_whitening": "cholesky_correlation" if whiten_inputs else "diagonal_standardization"}
    if whitening is not None:
        metadata["training"]["whitened_training_covariance_max_error"] = float(
            np.max(np.abs(np.atleast_2d(np.cov(xn[train], rowvar=False))-np.eye(len(names)))))
    output.parent.mkdir(parents=True, exist_ok=True)
    export_model(state, output)
    output.with_suffix(".json").write_text(json.dumps(state, allow_nan=False), encoding="utf-8")
    np.savez_compressed(output.with_suffix(".test.npz"), X=x[test], truth=y[test],
                        prediction=np.concatenate(predictions, axis=1), s=s, ells=ells)
    print(json.dumps(report, indent=2), flush=True)
    return state


def compute_gsm_from_class(cosmology, redshift, settings):
    """Run fresh CLASS + GSM using the same route for training and direct fits.

    Native CLASS is preferred when compiled; otherwise use classy. The native
    call synchronizes Om and h from CLASS rather than reusing fixed backgrounds.
    Temporary files contain only input settings; spectra stay in memory.
    """
    import fkpt2
    if "class" not in fkpt2.available_addons():
        return fkpt2.compute_from_class(cosmology, redshift=redshift, parameters=settings)
    from fkpt2_class import class_power_parameters
    class_settings = class_power_parameters(cosmology, redshift=redshift)
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".ini") as ini:
        ini.write("[class]\n")
        for key, value in class_settings.items():
            if any(c in str(key) + str(value) for c in "\r\n"):
                raise ValueError("CLASS parameter names/values must be single-line")
            ini.write(f"{key} = {value}\n")
        ini.flush()
        return fkpt2.compute(paramfile=ini.name, parameters=settings)


def _parallel_training_target(task):
    """Spawn-safe native target evaluator; return only a plain numerical table."""
    import sys
    config, point, module_dir = task
    if not sys.path or sys.path[0] != module_dir: sys.path.insert(0, module_dir)
    import fkpt2
    separation = config.get('s_range', [22.5,127.5])
    settings = dict(config.get('fixed', {}), gsm=True, smin=separation[0],
                    smax=separation[1], Ns=config.get('ns',22))
    cosmology = dict(config.get('class', {}))
    for name, value in zip(config['parameters'], point):
        if name.startswith('class.'): cosmology[name[6:]] = float(value)
        else: settings[name] = float(value)
    if 'class' in config:
        result = compute_gsm_from_class(cosmology, settings.get('zout', .5), settings)
    else:
        spectrum = np.loadtxt(config['spectrum'], usecols=(0,1))
        result = fkpt2.compute(spectrum[:,0], spectrum[:,1], parameters=settings)
    return result.gsm


def _ordered_training_tables(pool, tasks, workers):
    """Bound queued work so an invalid target does not waste the entire design."""
    from collections import deque
    tasks = iter(tasks)
    pending = deque()
    for _ in range(2*workers):
        try: pending.append(pool.submit(_parallel_training_target, next(tasks)))
        except StopIteration: break
    try:
        while pending:
            yield pending.popleft().result()
            try: pending.append(pool.submit(_parallel_training_target, next(tasks)))
            except StopIteration: pass
    finally:
        for future in pending: future.cancel()


def generate_dataset(config, output, *, samples=60000, seed=12345, workers=1, sample_points=None):
    """Generate GSM targets on a Latin hypercube with explicit spectrum policy.

    config['parameters']: ordered name -> [min,max]. Names prefixed by 'class.'
    vary CLASS inputs; other names vary supported fkPT2 GSM parameters. Either
    config['class'] or config['spectrum'] supplies the linear spectrum. A fixed
    spectrum permits bias/EFT variation only. Every calculation must succeed.
    """
    import fkpt2
    import hashlib
    from contextlib import ExitStack
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    if not isinstance(workers, int) or workers < 1:
        raise ValueError('Training generation workers must be a positive integer')
    config = json.loads(json.dumps(config, allow_nan=False))
    output = Path(output)
    if output.suffix != ".npz":
        raise ValueError("Dataset output must have the .npz suffix")
    names = list(config["parameters"])
    bounds = _array(list(config["parameters"].values()), (len(names), 2))
    if (samples < 12 or not names or len(set(names)) != len(names) or
        np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError("Need >=12 samples and distinct parameters with nonempty bounds")
    if ("class" in config) == ("spectrum" in config):
        raise ValueError("Choose exactly one spectrum source: class or spectrum")
    allowed = {"clpt_b1", "clpt_b2", "clpt_bs2", "clpt_b01", "c1eft", "c2eft", "s2eft"}
    class_parameters = {"h", "omega_b", "omega_cdm", "Omega_b", "Omega_cdm", "A_s", "n_s",
                        "N_ur", "N_eff", "m_ncdm", "Omega_ncdm", "omega_ncdm", "alpha_s"}
    for name in names:
        if name not in allowed and not ("class" in config and name.startswith("class.") and name[6:] in class_parameters):
            raise ValueError(f"Unsupported varying parameter {name}; use class.NAME for cosmology")
    fixed = config.get("fixed", {})
    if any(k in fixed for k in ("fnamePS", "classIni", "paramfile", "z", "Ns", "gsm", "ns", "smin", "smax")):
        raise ValueError("Set spectrum, zout, ns and gsm through the generator configuration")
    z = float(fixed.get("zout", 0.5))
    ns = int(config.get("ns", 22))
    smin, smax = config.get("s_range", [22.5, 127.5])
    if ns < 1 or smin <= 0 or (ns > 1 and smax <= smin):
        raise ValueError("Invalid separation grid")
    ells = config.get("ells", [0, 2, 4])
    if not ells or len(set(ells)) != len(ells) or any(e not in (0, 2, 4) for e in ells):
        raise ValueError("fkPT2 GSM training supports distinct multipoles 0, 2, 4")
    rng = np.random.default_rng(seed)
    unit = np.column_stack([(rng.permutation(samples) + rng.random(samples))/samples for _ in names])
    x = bounds[:, 0] + unit * (bounds[:, 1]-bounds[:, 0])
    sampling = config.get('sampling')
    if sample_points is not None and sampling is not None:
        raise ValueError('Explicit sample points cannot be combined with a sampling configuration')
    if sampling is not None:
        if sampling.get('kind') != 'gaussian_unit': raise ValueError('Unknown targeted sampling design')
        coordinate_bounds = bounds.copy()
        logarithmic = sampling.get('log_indices', [])
        for j in logarithmic:
            if bounds[j,0] <= 0: raise ValueError('Log coordinates require positive bounds')
            coordinate_bounds[j] = np.log(bounds[j])
        widths = np.diff(coordinate_bounds, axis=1)[:,0]
        center = _array(sampling['center'], (len(names),))
        factor = np.linalg.cholesky(_array(sampling['covariance'], (len(names),len(names))))
        accepted = []
        for _ in range(max(10000, 1000*samples)):
            draw = center+factor @ rng.normal(size=len(names))
            if np.all(draw >= 0) and np.all(draw <= 1):
                theta = coordinate_bounds[:,0]+draw*widths
                theta[logarithmic] = np.exp(theta[logarithmic])
                accepted.append(theta)
                if len(accepted) == samples: break
        if len(accepted) != samples: raise ValueError('Targeted design rejection rate is too high')
        x = np.asarray(accepted)
    if sample_points is not None:
        x = _array(sample_points, (samples, len(names)))
        if (np.any(x < bounds[:, 0]) or np.any(x > bounds[:, 1]) or
            len(np.unique(x, axis=0)) != samples):
            raise ValueError('Explicit samples must be distinct and inside the parameter bounds')
    targets, grid = [], None
    spectrum = np.loadtxt(config["spectrum"], usecols=(0, 1)) if "spectrum" in config else None
    native_class = "class" in fkpt2.available_addons()
    metadata = {"generator": "fkPT2 GSM", "configuration": config, "seed": seed,
        "redshift": z, "model": fixed.get("model", "auto (from CLASS)" if spectrum is None else "LCDM"),
        "design": "latin_hypercube", "samples": samples,
        "output_order": "multipole-major", "units": "s in Mpc/h; xi dimensionless",
        "ap_in_training": False}
    if sampling is not None: metadata['design'] = 'bounded_gaussian_in_unit_coordinates'
    if sample_points is not None:
        metadata.update(design='explicit_parameter_points',
            design_sha256=hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest())
    metadata["solver_binary_sha256"] = hashlib.sha256(Path(fkpt2.__file__).read_bytes()).hexdigest()
    if "spectrum" in config:
        metadata["spectrum_sha256"] = hashlib.sha256(Path(config["spectrum"]).read_bytes()).hexdigest()
    else:
        metadata["class_backend"] = "native" if native_class else "classy"
        if not native_class:
            try:
                import classy
            except ImportError as exc:
                raise ImportError("Cosmological training needs a working classy module or a CLASSLIBON=1 build") from exc
            # Include the actual extension, rather than only its __init__.py.
            import importlib
            implementation = importlib.import_module(classy.Class.__module__)
            metadata["classy_binary_sha256"] = hashlib.sha256(Path(implementation.__file__).read_bytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        with np.load(output, allow_pickle=False) as old:
            if (json.loads(str(old["metadata"])) != metadata or
                not np.array_equal(old["X"], x) or not np.array_equal(old["bounds"], bounds) or
                old["param_columns"].tolist() != names or old["ells"].tolist() != ells or
                old["y"].ndim != 2 or old["y"].shape[1] != ns*len(ells) or len(old["y"]) > samples):
                raise ValueError("Existing dataset has a different design/configuration; use a new output path")
            targets = list(_array(old["y"]))
            grid = _array(old["s"], (ns,))
        print(f"Resuming {len(targets)}/{samples} completed GSM targets", flush=True)

    def checkpoint():
        fd, tmp = tempfile.mkstemp(prefix=output.name+".", dir=output.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez_compressed(f, X=x, y=np.asarray(targets), param_columns=names,
                    bounds=bounds, s=grid, ells=ells, metadata=json.dumps(metadata, allow_nan=False))
            os.replace(tmp, output)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    start = time.perf_counter()
    resumed = len(targets)
    interval = max(1, min(100, samples//100))
    with ExitStack() as stack:
        tables = None
        if workers > 1 and resumed < samples:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers,
                mp_context=multiprocessing.get_context('spawn')))
            module_dir = str(Path(fkpt2.__file__).parent)
            tables = _ordered_training_tables(pool, ((config, point, module_dir) for point in x[resumed:]), workers)
        for i in range(resumed, samples):
            point = x[i]
            try:
                if tables is not None:
                    table = next(tables)
                else:
                    table = _parallel_training_target((config, point, str(Path(fkpt2.__file__).parent)))
            except BaseException:
                if len(targets) > resumed: checkpoint()
                raise
            if (table is None or table.shape != (ns, 4) or not np.all(np.isfinite(table)) or
                not np.allclose(table[:, 0], np.linspace(smin, smax, ns) if ns > 1 else [smin], rtol=1e-14, atol=0)):
                raise ValueError(f"Missing or nonfinite GSM target at sample {i}: {dict(zip(names, point))}")
            if grid is None:
                grid = table[:, 0].copy()
            elif not np.array_equal(grid, table[:, 0]):
                raise ValueError("GSM separation grid changed during generation")
            targets.append(table[:, [1 + e//2 for e in ells]].T.ravel())
            if (i+1) % interval == 0 or i+1 == samples:
                checkpoint()
                print(f"GSM sample {i+1}/{samples}, elapsed {time.perf_counter()-start:.1f}s", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export", help="convert a GSM or 3ptWL-mod JSON model to C format")
    p.add_argument("state", type=Path)
    p.add_argument("output", type=Path)
    p = sub.add_parser("generate", help="generate GSM training targets")
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--samples", type=int, default=60000)
    p.add_argument("--seed", type=int, default=12345)
    p = sub.add_parser("train", help="train separate networks per GSM multipole")
    p.add_argument("dataset", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[128]*4)
    p.add_argument("--activation", choices=["gated", "relu"], default="gated")
    p.add_argument("--epochs", type=int, default=5000)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rates", type=float, nargs="+", default=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--whiten-inputs", action="store_true", help="Whiten correlated inputs using only training rows")
    args = parser.parse_args()
    if args.command == "export":
        export_model(json.loads(args.state.read_text()), args.output)
    elif args.command == "generate":
        generate_dataset(json.loads(args.config.read_text()), args.output, samples=args.samples, seed=args.seed)
    else:
        train_dataset(args.dataset, args.output, layers=tuple(args.layers), activation=args.activation,
            epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
            learning_rates=tuple(args.learning_rates), seed=args.seed, whiten_inputs=args.whiten_inputs)


if __name__ == "__main__":
    main()
