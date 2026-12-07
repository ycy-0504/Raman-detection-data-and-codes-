from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd


W = Path(__file__).resolve().parent
OLD = W.parent / "real_data_baseline_2026-09-16"
D = W / "processed"
D.mkdir(exist_ok=True)
PROTOCOL_FILE = os.environ.get("RAMAN_CNN_PROTOCOL", "cnn_protocol_v5.json")
P = json.loads((W / PROTOCOL_FILE).read_text(encoding="utf8"))
OUTPUT_TAG = P.get("output_tag", "cnn_v3")
BASE = json.loads((W / "protocol.json").read_text(encoding="utf8"))
SEED = P["training"]["random_seed"]
MC = P["evaluation"]["test_monte_carlo_repetitions"]

T = pd.read_csv(OLD / "processed/master_egg_table_safe.csv")
Z = np.load(OLD / "processed/spectral_fusion_feature_matrices.npz")
X = Z["mean_fusion"].astype(np.float32)
axis = Z["axis"].astype(float)
y = T.sex.to_numpy(np.float32)
c = T.concentration.to_numpy(float)
b = T.batch.to_numpy(int)
N, d = X.shape

RZ = np.load(D / "measured_repeats.npz")
R = RZ["residuals"].astype(np.float32)
RE = RZ["egg_index"].astype(int)
old_pred = np.load(D / "paired_oof_predictions.npz")
SC = [name for name in old_pred["scenarios"].tolist() if name != "wrong_fingerprint"] + P["evaluation"]["decoy_scenarios"]
batches = np.unique(b)
SEL = pd.read_csv(D / "nested_selection.csv")


def peaks(shift=0.0, width=1.0, weights=None, eta=1.0):
    centers = np.array([720.0, 1005.0, 1165.0, 1450.0, 1605.0]) + shift
    widths = np.array([12.0, 10.0, 14.0, 16.0, 12.0]) * width
    amps = np.array([0.7, 1.0, 0.6, 0.9, 0.8]) * (
        np.ones(5) if weights is None else weights
    )
    u = (axis[:, None] - centers) / widths
    mat = (eta / (1 + u * u) + (1 - eta) * np.exp(-np.log(2) * u * u)) * amps
    mat -= mat.mean(0)
    return mat


H = peaks()
h0 = H.sum(1)
H /= np.sqrt(np.mean(h0 * h0))
h = H.sum(1).astype(np.float32)


def template(shift=0.0, width=1.0, weights=None, eta=1.0):
    v = peaks(shift, width, weights, eta).sum(1)
    return (v / np.sqrt(np.mean(v * v))).astype(np.float32)


hs = ((template(2) - template(-2)) / 4).astype(np.float32)
hw = ((template(width=1.05) - template(width=0.95)) / 0.1).astype(np.float32)
TARGET_CENTERS = np.array([720.0, 1005.0, 1165.0, 1450.0, 1605.0])
TARGET_WIDTHS = np.array([12.0, 10.0, 14.0, 16.0, 12.0])
TARGET_AMPS = np.array([0.7, 1.0, 0.6, 0.9, 0.8])


def template_from_components(centers, widths, amps):
    u = (axis[:, None] - np.asarray(centers)[None, :]) / np.asarray(widths)[None, :]
    mat = np.asarray(amps)[None, :] / (1 + u * u)
    mat -= mat.mean(0)
    value = mat.sum(1)
    return (value / np.sqrt(np.mean(value * value))).astype(np.float32)


def build_candidate_bank():
    cfg = P["decoy_design"]
    rng = np.random.default_rng(cfg["candidate_seed"])
    exclusion = cfg["target_window_exclusion_cm-1"]
    grid = np.arange(430.0, 1781.0, 10.0)
    allowed = grid[np.all(np.abs(grid[:, None] - TARGET_CENTERS[None, :]) > exclusion, axis=1)]
    templates = []
    centers_out = []
    attempts = 0
    while len(templates) < cfg["candidate_count"] and attempts < cfg["candidate_count"] * 200:
        attempts += 1
        centers = np.sort(rng.choice(allowed, size=5, replace=False))
        if np.min(np.diff(centers)) < cfg["minimum_peak_separation_cm-1"]:
            continue
        widths = rng.permutation(TARGET_WIDTHS)
        amps = rng.permutation(TARGET_AMPS)
        templates.append(template_from_components(centers, widths, amps))
        centers_out.append(centers)
    if len(templates) != cfg["candidate_count"]:
        raise RuntimeError(f"candidate bank incomplete: {len(templates)}")
    return np.asarray(templates, np.float32), np.asarray(centers_out, np.float32)


CANDIDATE_TEMPLATES, CANDIDATE_CENTERS = build_candidate_bank()


def ba(yy, pred):
    yy = np.asarray(yy).astype(int)
    pred = np.asarray(pred).astype(int)
    return 0.5 * (np.mean(pred[yy == 0] == 0) + np.mean(pred[yy == 1] == 1))


def auc(yy, score):
    yy = np.asarray(yy).astype(int)
    pos = score[yy == 1]
    neg = score[yy == 0]
    return float(np.mean((pos[:, None] > neg) + 0.5 * (pos[:, None] == neg)))


def threshold(yy, score):
    u = np.unique(score)
    tt = np.r_[u[0] - 1e-8, (u[:-1] + u[1:]) / 2, u[-1] + 1e-8]
    pred_male = score[:, None] < tt
    val = 0.5 * (pred_male[yy == 1].mean(0) + (~pred_male[yy == 0]).mean(0))
    ids = np.flatnonzero(np.isclose(val, val.max()))
    return float(tt[ids[len(ids) // 2]])


def fit_context(idx):
    idx = np.asarray(idx)
    mu = X[idx].mean(0)
    A = X[idx] - mu
    _, sval, V = np.linalg.svd(A.astype(float), full_matrices=False)
    eig = sval * sval / max(len(idx) - 1, 1)
    select = np.isin(RE, idx)
    pool = R[select]
    owners = RE[select]
    ww = np.array([1 / np.sum(owners == owner) for owner in owners], float)
    ww /= ww.sum()
    repeat_var = (pool.astype(float) ** 2 * ww[:, None]).sum(0)
    background_var = A.astype(float).var(0, ddof=1)
    scale_axis = np.sqrt(background_var + repeat_var / 3)
    scale_axis = np.maximum(scale_axis, np.quantile(scale_axis, 0.10))
    sigma = float(np.sqrt(repeat_var.mean()))
    med = float(np.median(c[idx]))
    scale = max(float(1.4826 * np.median(np.abs(c[idx] - med))), 1e-9)
    ridgebase = max(float(np.median(background_var + repeat_var / 3)), 1e-7)
    return {
        "idx": idx,
        "mu": mu.astype(np.float32),
        "V": V.astype(np.float32),
        "eig": eig.astype(np.float32),
        "pool": pool,
        "weights": ww,
        "sigma": sigma,
        "med": med,
        "scale": scale,
        "scale_axis": scale_axis.astype(np.float32),
        "ridgebase": ridgebase,
    }


def inverse(ctx, mat, ridge):
    lam = ridge * ctx["ridgebase"]
    V = ctx["V"]
    ev = ctx["eig"]
    return mat / lam - V.T @ ((ev / (lam * (lam + ev)))[:, None] * (V @ mat))


def covariance_correlation(ctx, templates, ridge):
    templates = np.asarray(templates, np.float32)
    inv = inverse(ctx, templates.T, ridge)
    gram = templates @ inv
    scale = np.sqrt(np.maximum(np.diag(gram), 1e-12))
    return gram / (scale[:, None] * scale[None, :])


def select_decoys(ctx, ridge):
    invh = inverse(ctx, h[:, None], ridge)[:, 0]
    inv_candidates = inverse(ctx, CANDIDATE_TEMPLATES.T, ridge)
    denom_h = np.sqrt(max(float(h @ invh), 1e-12))
    denom_d = np.sqrt(np.maximum(np.sum(CANDIDATE_TEMPLATES.T * inv_candidates, axis=0), 1e-12))
    target_corr = (h @ inv_candidates) / (denom_h * denom_d)
    selected = []
    remaining = list(np.argsort(np.abs(target_corr)))
    while len(selected) < P["decoy_design"]["selected_per_outer_fold"]:
        candidates = remaining[:80]
        best = None
        best_score = np.inf
        for candidate in candidates:
            if selected:
                bank = np.vstack([CANDIDATE_TEMPLATES[selected], CANDIDATE_TEMPLATES[candidate]])
                corr = covariance_correlation(ctx, bank, ridge)[-1, :-1]
                diversity = float(np.max(np.abs(corr)))
            else:
                diversity = 0.0
            score = abs(float(target_corr[candidate])) + 0.25 * diversity
            if score < best_score:
                best_score = score
                best = candidate
        selected.append(best)
        remaining.remove(best)
    templates = CANDIDATE_TEMPLATES[selected]
    centers = CANDIDATE_CENTERS[selected]
    full = np.vstack([h, templates])
    corr = covariance_correlation(ctx, full, ridge)
    return templates.astype(np.float32), centers.astype(np.float32), corr.astype(np.float32), np.asarray(selected, int)


def specificity_filter(ctx, ridge, calibration_decoys):
    constraints = np.column_stack([h, hs, hw, calibration_decoys.T]).astype(np.float32)
    invg = inverse(ctx, constraints, ridge)
    gram = constraints.T @ invg
    rhs = np.zeros(constraints.shape[1])
    rhs[0] = 1.0
    coef = np.linalg.pinv(gram, rcond=1e-8) @ rhs
    weight = invg @ coef
    weight /= h @ weight
    return weight.astype(np.float32)


def make_scene(ctx, idx, scenario, reps, rng, decoy_templates=None):
    idx = np.asarray(idx)
    zz = np.clip((c[idx] - ctx["med"]) / ctx["scale"], -2.5, 2.5)
    k = len(idx)
    q = 0.20
    if scenario.startswith("nominal_"):
        q = int(scenario[-3:]) / 100
    if scenario in ["real_unmodified", "zero_signal_stress"]:
        q = 0.0
    trueh = np.broadcast_to(h, (reps, k, d)).copy()
    if scenario == "shift_minus10":
        trueh[:] = template(-10)
    if scenario == "shift_plus10":
        trueh[:] = template(10)
    if scenario == "width_075":
        trueh[:] = template(width=0.75)
    if scenario == "width_125":
        trueh[:] = template(width=1.25)
    if scenario.startswith("decoy_calibration_"):
        if decoy_templates is None:
            raise ValueError("decoy templates required")
        trueh[:] = decoy_templates[int(scenario.rsplit("_", 1)[1]) - 1]
    if scenario.startswith("decoy_heldout_"):
        if decoy_templates is None:
            raise ValueError("decoy templates required")
        offset = P["decoy_design"]["calibration_decoys"]
        trueh[:] = decoy_templates[offset + int(scenario.rsplit("_", 1)[1]) - 1]
    if scenario in ["relative_peak_cv020", "mixed_mismatch"]:
        for m in range(reps):
            for j in range(k):
                weights = np.exp(rng.normal(-0.5 * 0.2**2, 0.2, 5))
                shift = rng.uniform(-10, 10) if scenario == "mixed_mismatch" else 0
                width = rng.uniform(0.8, 1.2) if scenario == "mixed_mismatch" else 1
                eta = rng.uniform(0.3, 1.0) if scenario == "mixed_mismatch" else 1
                trueh[m, j] = template(shift, width, weights, eta)
    amp = np.broadcast_to(zz, (reps, k)).copy()
    if scenario == "shuffled_concentration":
        for m in range(reps):
            for batch_id in np.unique(b[idx]):
                jj = np.flatnonzero(b[idx] == batch_id)
                amp[m, jj] = rng.permutation(amp[m, jj])
    if scenario == "real_unmodified":
        noise = np.zeros((reps, k, d), np.float32)
    else:
        pick = rng.choice(len(ctx["pool"]), size=(reps, k), p=ctx["weights"])
        noise = ctx["pool"][pick] / np.sqrt(3)
    xx = X[idx][None, :, :] + q * ctx["sigma"] * amp[:, :, None] * trueh + noise
    return xx.astype(np.float32), amp.astype(np.float32)


centers = np.array([720.0, 1005.0, 1165.0, 1450.0, 1605.0])
rel = np.linspace(-45, 45, P["architecture"]["points_per_channel"])
axis_span = np.ptp(axis)
full_targets = [
    np.linspace(
        axis.min() + j * (axis_span / 5),
        axis.min() + (j + 1) * (axis_span / 5),
        P["architecture"]["points_per_channel"],
    )
    for j in range(5)
]
pk = 1 / (1 + (rel / 12) ** 2)
pk -= pk.mean()
pk /= np.sqrt(np.mean(pk * pk))


def interp_rows(arr, target):
    flat = arr.reshape(-1, d)
    out = np.empty((len(flat), len(target)), np.float32)
    for i, row in enumerate(flat):
        out[i] = np.interp(target, axis, row)
    return out.reshape(arr.shape[:-1] + (len(target),))


MODEL_SPECS = P["models"]


def encode(ctx, xx, model):
    if MODEL_SPECS[model]["input"] == "full":
        global_scale = max(float(np.sqrt(np.mean(ctx["scale_axis"] ** 2))), 1e-6)
        normalized = (xx - ctx["mu"]) / global_scale
        channels = [interp_rows(normalized, target) for target in full_targets]
    else:
        normalized = (xx - ctx["mu"]) / ctx["scale_axis"]
        channels = [interp_rows(normalized, center + rel) for center in centers]
    return np.clip(np.stack(channels, axis=-2), -8, 8).reshape((-1, 5, len(rel))).astype(np.float32)


def detector_score(ctx, xx, weight, cut):
    raw = ((xx - ctx["mu"]) @ weight) / ctx["sigma"] / 0.20
    return (cut - raw).reshape(-1).astype(np.float32)


def physical_inputs(xenc, score, model):
    peak = np.mean(xenc * pk[None, None, :], axis=2)
    kind = MODEL_SPECS[model]["physics"]
    if kind == "none":
        return np.zeros((len(xenc), 0), np.float32)
    if kind == "projections":
        return peak.astype(np.float32)
    if kind == "detector":
        return score[:, None].astype(np.float32)
    if kind == "full":
        return np.column_stack([peak, score]).astype(np.float32)
    raise ValueError(kind)


def fit_phys_norm(raw):
    if raw.shape[1] == 0:
        return np.zeros(0, np.float32), np.ones(0, np.float32)
    mu = raw.mean(0)
    sd = np.maximum(raw.std(0), 1e-5)
    mu[-1] = 0.0
    return mu.astype(np.float32), sd.astype(np.float32)


def sigmoid(x):
    x = np.clip(x, -30, 30)
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def init_params(rng, model):
    channels = P["architecture"]["channels"]
    filters = P["architecture"]["conv_filters"]
    kernel = P["architecture"]["kernel_size"]
    spec = MODEL_SPECS[model]
    hidden_units = spec["hidden_units"]
    physics_features = {"none": 0, "projections": 5, "detector": 1, "full": 6}[spec["physics"]]
    out = {
        "Wconv": (rng.normal(size=(filters, channels, kernel)) * np.sqrt(2 / (channels * kernel))).astype(np.float32),
        "bconv": np.zeros(filters, np.float32),
        "Wh": (rng.normal(size=(filters + physics_features, hidden_units)) * np.sqrt(2 / (filters + physics_features))).astype(np.float32),
        "bh": np.zeros(hidden_units, np.float32),
        "Wc": (rng.normal(size=hidden_units) / np.sqrt(hidden_units)).astype(np.float32),
        "bc": np.zeros(1, np.float32),
    }
    if spec["auxiliary"]:
        out["Wa"] = (rng.normal(size=hidden_units) / np.sqrt(hidden_units)).astype(np.float32)
        out["ba"] = np.zeros(1, np.float32)
    if spec["residual_skip"]:
        out["gamma"] = np.ones(1, np.float32)
    return out


def parameter_count(params):
    return int(sum(value.size for value in params.values()))


def forward(params, x, phys):
    kernel = params["Wconv"].shape[2]
    xp = np.pad(x, ((0, 0), (0, 0), (kernel // 2, kernel // 2)))
    windows = np.lib.stride_tricks.sliding_window_view(xp, kernel, axis=2)
    z = np.einsum("bclk,fck->bfl", windows, params["Wconv"], optimize=True) + params["bconv"][None, :, None]
    activation = np.maximum(z, 0)
    pooled = activation.mean(2)
    features = np.concatenate([pooled, phys], axis=1)
    u = features @ params["Wh"] + params["bh"]
    hidden = np.maximum(u, 0)
    neural = hidden @ params["Wc"] + params["bc"][0]
    logit = neural + params["gamma"][0] * phys[:, -1] if "gamma" in params else neural
    amp = hidden @ params["Wa"] + params["ba"][0] if "Wa" in params else np.zeros(len(x), np.float32)
    return logit, amp, neural, (windows, z, pooled, features, u, hidden)


def loss_grad(params, x, phys, yy, zz, sample_w, aux_mask, aux_weight):
    logit, amp, _, cache = forward(params, x, phys)
    windows, z, pooled, features, u, hidden = cache
    denom = max(float(sample_w.sum()), 1e-8)
    prob = sigmoid(logit)
    eps = 1e-7
    loss = float(-np.sum(sample_w * (yy * np.log(prob + eps) + (1 - yy) * np.log(1 - prob + eps))) / denom)
    dlogit = sample_w * (prob - yy) / denom
    grads = {
        "Wc": hidden.T @ dlogit,
        "bc": np.array([dlogit.sum()], dtype=params["bc"].dtype),
    }
    dh = dlogit[:, None] * params["Wc"][None, :]
    if "Wa" in params:
        aden = max(float(aux_mask.sum()), 1e-8)
        diff = amp - zz
        loss += float(aux_weight * np.sum(aux_mask * diff * diff) / aden)
        damp = 2 * aux_weight * aux_mask * diff / aden
        grads["Wa"] = hidden.T @ damp
        grads["ba"] = np.array([damp.sum()], dtype=params["ba"].dtype)
        dh += damp[:, None] * params["Wa"][None, :]
    if "gamma" in params:
        grads["gamma"] = np.array([np.sum(dlogit * phys[:, -1])], dtype=params["gamma"].dtype)
    du = dh * (u > 0)
    grads["Wh"] = features.T @ du
    grads["bh"] = du.sum(0)
    df = du @ params["Wh"].T
    dg = df[:, : pooled.shape[1]]
    da = dg[:, :, None] / z.shape[2]
    dz = da * (z > 0)
    grads["Wconv"] = np.einsum("bfl,bclk->fck", dz, windows, optimize=True)
    grads["bconv"] = dz.sum((0, 2))
    weight_decay = P["training"]["weight_decay"]
    regularized = ["Wconv", "Wh", "Wc"] + (["Wa"] if "Wa" in params else [])
    for key in regularized:
        loss += 0.5 * weight_decay * float(np.sum(params[key] * params[key]))
        grads[key] += weight_decay * params[key]
    return loss, grads


def adam_update(params, grads, state, step):
    learning_rate = P["training"]["learning_rate"]
    for key in params:
        state["m"][key] = 0.9 * state["m"][key] + 0.1 * grads[key]
        state["v"][key] = 0.999 * state["v"][key] + 0.001 * (grads[key] * grads[key])
        params[key] -= learning_rate * (state["m"][key] / (1 - 0.9**step)) / (
            np.sqrt(state["v"][key] / (1 - 0.999**step)) + 1e-8
        )


def train_once(x, phys, yy, zz, sample_w, aux_mask, seed, model):
    rng = np.random.default_rng(seed)
    params = init_params(rng, model)
    state = {
        "m": {key: np.zeros_like(value) for key, value in params.items()},
        "v": {key: np.zeros_like(value) for key, value in params.items()},
    }
    batch_size = P["training"]["batch_size"]
    step = 0
    for _ in range(P["training"]["fixed_epochs"]):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            ids = order[start : start + batch_size]
            aux_weight = P["training"]["auxiliary_loss_weight"] if MODEL_SPECS[model]["auxiliary"] else 0.0
            _, grads = loss_grad(
                params,
                x[ids],
                phys[ids],
                yy[ids],
                zz[ids],
                sample_w[ids],
                aux_mask[ids],
                aux_weight,
            )
            step += 1
            adam_update(params, grads, state, step)
    return params


def gradient_check():
    rng = np.random.default_rng(3)
    params = {key: value.astype(np.float64) for key, value in init_params(rng, "physics_residual_cnn").items()}
    xx = rng.normal(size=(4, 5, 31))
    phys = rng.normal(size=(4, 6))
    yy = np.array([0.0, 1.0, 0.5, 1.0])
    zz = rng.normal(size=4)
    sample_w = np.ones(4)
    aux_mask = np.array([1.0, 1.0, 0.0, 1.0])
    _, analytic = loss_grad(params, xx, phys, yy, zz, sample_w, aux_mask, P["training"]["auxiliary_loss_weight"])
    errors = []
    for key, index in [("Wconv", (0, 0, 0)), ("Wh", (0, 0)), ("Wc", (0,)), ("Wa", (0,)), ("gamma", (0,))]:
        old = float(params[key][index])
        epsilon = 1e-4
        params[key][index] = old + epsilon
        plus, _ = loss_grad(params, xx, phys, yy, zz, sample_w, aux_mask, P["training"]["auxiliary_loss_weight"])
        params[key][index] = old - epsilon
        minus, _ = loss_grad(params, xx, phys, yy, zz, sample_w, aux_mask, P["training"]["auxiliary_loss_weight"])
        params[key][index] = old
        numeric = (plus - minus) / (2 * epsilon)
        value = float(analytic[key][index])
        errors.append(abs(numeric - value) / max(1e-6, abs(numeric) + abs(value)))
    assert max(errors) < 2e-3, errors
    return errors


def fit_detector_cut(ctx, idx, weight, seed, decoy_templates):
    rng = np.random.default_rng(seed)
    values = []
    labels = []
    for scenario, repeats in [("nominal_020", 4), ("mixed_mismatch", 4)]:
        xx, _ = make_scene(ctx, idx, scenario, repeats, rng, decoy_templates)
        raw = ((xx - ctx["mu"]) @ weight / ctx["sigma"] / 0.20).reshape(-1)
        values.append(raw)
        labels.append(np.tile(y[idx], repeats))
    return threshold(np.concatenate(labels), np.concatenate(values))


def training_set(ctx, idx, weight, cut, seed, model, decoy_templates):
    rng = np.random.default_rng(seed)
    parts = []
    for item in P["training"]["augmentation_mix"]:
        scene = item["scenario"]
        repeats = item["repeats"]
        neutral = item["neutral"]
        xx, zz = make_scene(ctx, idx, scene, repeats, rng, decoy_templates)
        xenc = encode(ctx, xx, model)
        score = detector_score(ctx, xx, weight, cut)
        physics = physical_inputs(xenc, score, model)
        labels = (
            np.full(len(xenc), P["training"]["neutral_control_soft_target"], np.float32)
            if neutral
            else np.tile(y[idx], repeats).astype(np.float32)
        )
        sample_w = np.full(
            len(xenc),
            P["training"]["neutral_control_weight"] if neutral else 1.0,
            np.float32,
        )
        aux_mask = np.zeros(len(xenc), np.float32) if neutral else np.ones(len(xenc), np.float32)
        parts.append((xenc, physics, labels, zz.reshape(-1), sample_w, aux_mask))
    for decoy_index in range(P["decoy_design"]["calibration_decoys"]):
        scene = f"decoy_calibration_{decoy_index + 1}"
        xx, zz = make_scene(ctx, idx, scene, 1, rng, decoy_templates)
        xenc = encode(ctx, xx, model)
        score = detector_score(ctx, xx, weight, cut)
        physics = physical_inputs(xenc, score, model)
        labels = np.full(len(xenc), P["training"]["neutral_control_soft_target"], np.float32)
        sample_w = np.full(len(xenc), P["training"]["neutral_control_weight"], np.float32)
        aux_mask = np.zeros(len(xenc), np.float32)
        parts.append((xenc, physics, labels, zz.reshape(-1), sample_w, aux_mask))
    return tuple(np.concatenate([part[column] for part in parts]) for column in range(6))


print("gradient_check", gradient_check(), flush=True)
MODELS = list(MODEL_SPECS)
prototype_counts = {model: parameter_count(init_params(np.random.default_rng(1), model)) for model in MODELS}
for model in MODELS:
    assert prototype_counts[model] == MODEL_SPECS[model]["parameters"], (model, prototype_counts[model])
print("parameter_counts", prototype_counts, flush=True)

scores = np.zeros((len(MODELS), len(SC), MC, N), np.float32)
neural_scores = np.zeros_like(scores)
amp_scores = np.zeros_like(scores)
filter_scores = np.zeros((len(SC), MC, N), np.float32)
z_oof = np.zeros(N, np.float32)
audits = []
saved = {}
filter_weights = []
selected_centers = []
selected_candidate_indices = []
cross_response_matrices = []
filter_template_responses = []
dprime_rows = []
t0 = time.time()

for outer, held in enumerate(batches):
    train_idx = np.where(b != held)[0]
    test_idx = np.where(b == held)[0]
    ctx = fit_context(train_idx)
    z_oof[test_idx] = np.clip((c[test_idx] - ctx["med"]) / ctx["scale"], -2.5, 2.5)
    ridge = float(SEL[(SEL.held_batch == held) & (SEL.model == "shape_constrained")].ridge.iloc[0])
    decoy_templates, decoy_centers, cross_response, candidate_indices = select_decoys(ctx, ridge)
    calibration_decoys = decoy_templates[: P["decoy_design"]["calibration_decoys"]]
    weight = specificity_filter(ctx, ridge, calibration_decoys)
    cut = fit_detector_cut(ctx, train_idx, weight, SEED + outer * 1000 + 71, decoy_templates)
    filter_weights.append(weight)
    selected_centers.append(decoy_centers)
    selected_candidate_indices.append(candidate_indices)
    cross_response_matrices.append(cross_response)
    filter_template_responses.append(np.vstack([h, decoy_templates]) @ weight)
    invh = inverse(ctx, h[:, None], ridge)[:, 0]
    detectability_scale = ctx["sigma"] * np.sqrt(max(float(h @ invh), 1e-12))
    for contrast in [0.10, 0.15, 0.20, 0.25]:
        dprime_rows.append({"held_batch": int(held), "contrast_q": contrast, "theoretical_dprime_per_standardized_concentration": contrast * detectability_scale})

    for model_index, model in enumerate(MODELS):
        train = training_set(ctx, train_idx, weight, cut, SEED + outer * 1000, model, decoy_templates)
        x_train, raw_phys_train, y_train, z_train, sample_weight, aux_mask = train
        phys_mu, phys_sd = fit_phys_norm(raw_phys_train)
        phys_train = (raw_phys_train - phys_mu) / phys_sd
        fitted = []
        for seed_index in range(P["training"]["training_seeds_per_outer_fold"]):
            params = train_once(
                x_train,
                phys_train,
                y_train,
                z_train,
                sample_weight,
                aux_mask,
                SEED + outer * 1000 + seed_index,
                model,
            )
            fitted.append(params)
            for key, value in params.items():
                saved[f"fold_{held}_{model}_seed_{seed_index}_{key}"] = value

        for scenario_index, scenario in enumerate(SC):
            xx, _ = make_scene(
                ctx,
                test_idx,
                scenario,
                MC,
                np.random.default_rng(BASE["random_seed"] + 50000 + outer * 100 + scenario_index),
                decoy_templates,
            )
            x_encoded = encode(ctx, xx, model)
            score = detector_score(ctx, xx, weight, cut)
            if model_index == 0:
                filter_scores[scenario_index][:, test_idx] = score.reshape(MC, len(test_idx))
            raw_phys = physical_inputs(x_encoded, score, model)
            physics = (raw_phys - phys_mu) / phys_sd
            output = []
            neural = []
            amplitudes = []
            for params in fitted:
                logits, amplitude, residual, _ = forward(params, x_encoded, physics)
                output.append(logits)
                neural.append(residual)
                amplitudes.append(amplitude)
            scores[model_index, scenario_index][:, test_idx] = np.mean(output, axis=0).reshape(MC, len(test_idx))
            neural_scores[model_index, scenario_index][:, test_idx] = np.mean(neural, axis=0).reshape(MC, len(test_idx))
            amp_scores[model_index, scenario_index][:, test_idx] = np.mean(amplitudes, axis=0).reshape(MC, len(test_idx))

        gamma = [params["gamma"][0] for params in fitted if "gamma" in params]
        audits.append(
            {
                "held_batch": int(held),
                "model": model,
                "trainable_parameters": prototype_counts[model],
                "n_train_real_eggs": len(train_idx),
                "n_test_real_eggs": len(test_idx),
                "augmented_training_rows": len(x_train),
                "semi_synthetic_test_rows_per_scenario": len(test_idx) * MC,
                "real_only_test_rows": len(test_idx),
                "training_seeds": len(fitted),
                "fixed_epochs": P["training"]["fixed_epochs"],
                "specificity_filter_ridge": ridge,
                "specificity_filter_cut": cut,
                "mean_gamma": float(np.mean(gamma)) if gamma else np.nan,
            }
        )
    print(f"{OUTPUT_TAG} fold {held}/8 elapsed {time.time() - t0:.1f}s", flush=True)

np.savez_compressed(
    D / f"{OUTPUT_TAG}_oof_predictions.npz",
    scores=scores,
    neural_scores=neural_scores,
    amp_scores=amp_scores,
    filter_scores=filter_scores,
    z_oof=z_oof,
    y=y.astype(int),
    batch=b,
    egg_key=T.egg_key.to_numpy(str),
    scenarios=np.asarray(SC),
    models=np.asarray(MODELS),
)
np.savez_compressed(D / f"{OUTPUT_TAG}_fold_weights.npz", **saved)
np.savez_compressed(D / f"{OUTPUT_TAG}_specificity_filter_weights.npz", weights=np.stack(filter_weights), axis=axis)
template_labels = ["nominal"] + [f"calibration_decoy_{i}" for i in range(1, 5)] + [f"heldout_decoy_{i}" for i in range(1, 3)]
np.savez_compressed(
    D / f"{OUTPUT_TAG}_decoy_design.npz",
    centers=np.stack(selected_centers),
    candidate_indices=np.stack(selected_candidate_indices),
    covariance_cross_response=np.stack(cross_response_matrices),
    filter_template_response=np.stack(filter_template_responses),
    labels=np.asarray(template_labels),
)
mean_cross = np.mean(np.stack(cross_response_matrices), axis=0)
pd.DataFrame(mean_cross, index=template_labels, columns=template_labels).to_csv(D / f"{OUTPUT_TAG}_cross_response_matrix.csv")
pd.DataFrame(np.stack(filter_template_responses), columns=template_labels, index=batches).to_csv(D / f"{OUTPUT_TAG}_filter_template_response.csv", index_label="held_batch")
pd.DataFrame(audits).to_csv(D / f"{OUTPUT_TAG}_training_audit.csv", index=False)
pd.DataFrame(dprime_rows).to_csv(D / f"{OUTPUT_TAG}_theoretical_detectability.csv", index=False)

metric_rows = []
batch_rows = []
all_names = ["decoy_orthogonal_detector"] + MODELS
all_scores = np.concatenate([filter_scores[None, :, :, :], scores], axis=0)
for model_index, model in enumerate(all_names):
    for scenario_index, scenario in enumerate(SC):
        scenario_scores = all_scores[model_index, scenario_index]
        bas = np.array([ba(y, values >= 0) for values in scenario_scores])
        aucs = np.array([auc(y, values) for values in scenario_scores])
        metric_rows.append(
            {
                "model": model,
                "scenario": scenario,
                "balanced_accuracy": float(bas.mean()),
                "auc": float(aucs.mean()),
                "mc_sd": float(bas.std()),
                "n_eggs": N,
                "mc_replicates": MC,
            }
        )
        for held in batches:
            mask = b == held
            batch_rows.append(
                {
                    "model": model,
                    "scenario": scenario,
                    "held_batch": int(held),
                    "balanced_accuracy": float(np.mean([ba(y[mask], values[mask] >= 0) for values in scenario_scores])),
                }
            )

decoy_groups = {
    "calibration_decoy_mean": [SC.index(f"decoy_calibration_{i}") for i in range(1, 5)],
    "heldout_decoy_mean": [SC.index(f"decoy_heldout_{i}") for i in range(1, 3)],
}
for model_index, model in enumerate(all_names):
    for group_name, scenario_indices in decoy_groups.items():
        ba_matrix = np.asarray([[ba(y, all_scores[model_index, si, draw] >= 0) for draw in range(MC)] for si in scenario_indices])
        auc_matrix = np.asarray([[auc(y, all_scores[model_index, si, draw]) for draw in range(MC)] for si in scenario_indices])
        mean_ba_draw = ba_matrix.mean(0)
        metric_rows.append({"model": model, "scenario": group_name, "balanced_accuracy": float(mean_ba_draw.mean()), "auc": float(auc_matrix.mean()), "mc_sd": float(mean_ba_draw.std()), "n_eggs": N, "mc_replicates": MC})
        for held in batches:
            mask = b == held
            values = [ba(y[mask], all_scores[model_index, si, draw, mask] >= 0) for si in scenario_indices for draw in range(MC)]
            batch_rows.append({"model": model, "scenario": group_name, "held_batch": int(held), "balanced_accuracy": float(np.mean(values))})

metrics = pd.DataFrame(metric_rows)
metrics.to_csv(D / f"{OUTPUT_TAG}_scenario_metrics.csv", index=False)
pd.DataFrame(batch_rows).to_csv(D / f"{OUTPUT_TAG}_batch_metrics.csv", index=False)

primary_index = SC.index("nominal_020")
correct = ((all_scores[:, primary_index] >= 0) == y[None, None, :]).mean(1)
rng = np.random.default_rng(SEED + 90000)
bootstrap = []
for _ in range(5000):
    sampled_batches = rng.choice(batches, len(batches), replace=True)
    ids = np.concatenate([np.where(b == value)[0] for value in sampled_batches])
    yy = y[ids].astype(int)
    bootstrap.append(0.5 * (correct[:, ids][:, yy == 0].mean(1) + correct[:, ids][:, yy == 1].mean(1)))
bootstrap = np.asarray(bootstrap)
hybrid_index = all_names.index("physics_residual_cnn")
interval_rows = []
for model_index, model in enumerate(all_names):
    delta = bootstrap[:, hybrid_index] - bootstrap[:, model_index]
    interval_rows.append(
        {
            "model": model,
            "ba_low": float(np.quantile(bootstrap[:, model_index], 0.025)),
            "ba_high": float(np.quantile(bootstrap[:, model_index], 0.975)),
            "hybrid_minus_model_low": float(np.quantile(delta, 0.025)),
            "hybrid_minus_model_high": float(np.quantile(delta, 0.975)),
        }
    )
pd.DataFrame(interval_rows).to_csv(D / f"{OUTPUT_TAG}_batch_bootstrap_intervals.csv", index=False)

threshold_rows = []
contrast_values = np.array([0.10, 0.15, 0.20, 0.25])
for model in all_names:
    accuracy_values = np.array([
        metrics[(metrics.model == model) & (metrics.scenario == f"nominal_{int(value * 100):03d}")].balanced_accuracy.iloc[0]
        for value in contrast_values
    ])
    monotone = np.maximum.accumulate(accuracy_values)
    for target_accuracy in [0.80, 0.90]:
        q_value = float(np.interp(target_accuracy, monotone, contrast_values)) if monotone[0] <= target_accuracy <= monotone[-1] else np.nan
        threshold_rows.append({"model": model, "target_balanced_accuracy": target_accuracy, "estimated_contrast_q": q_value})
pd.DataFrame(threshold_rows).to_csv(D / f"{OUTPUT_TAG}_contrast_thresholds.csv", index=False)

auxiliary_rows = []
for model in [name for name in MODELS if MODEL_SPECS[name]["auxiliary"]]:
    model_index = MODELS.index(model)
    prediction = amp_scores[model_index, primary_index].mean(0)
    design = np.column_stack([np.ones(N), z_oof])
    coefficient = np.linalg.lstsq(design, prediction, rcond=None)[0]
    fitted_response = design @ coefficient
    residual_sum = float(np.sum((prediction - fitted_response) ** 2))
    total_sum = float(np.sum((prediction - prediction.mean()) ** 2))
    auxiliary_rows.append({
        "model": model,
        "pearson_r": float(np.corrcoef(prediction, z_oof)[0, 1]),
        "rmse": float(np.sqrt(np.mean((prediction - z_oof) ** 2))),
        "calibration_intercept": float(coefficient[0]),
        "calibration_slope": float(coefficient[1]),
        "r_squared": float(1 - residual_sum / total_sum),
    })
pd.DataFrame(auxiliary_rows).to_csv(D / f"{OUTPUT_TAG}_auxiliary_response_metrics.csv", index=False)

dprime_frame = pd.DataFrame(dprime_rows)
detector_batches = pd.DataFrame(batch_rows)
empirical_rows = []
for _, row in dprime_frame.iterrows():
    scenario = f"nominal_{int(round(row.contrast_q * 100)):03d}"
    value = detector_batches[(detector_batches.model == "decoy_orthogonal_detector") & (detector_batches.scenario == scenario) & (detector_batches.held_batch == row.held_batch)].balanced_accuracy.iloc[0]
    empirical_rows.append(value)
dprime_frame["empirical_balanced_accuracy"] = empirical_rows
dprime_frame.to_csv(D / f"{OUTPUT_TAG}_detectability_vs_accuracy.csv", index=False)
dprime_correlation = float(np.corrcoef(dprime_frame.theoretical_dprime_per_standardized_concentration, dprime_frame.empirical_balanced_accuracy)[0, 1])

manifest = {
    "protocol_file": PROTOCOL_FILE,
    "protocol_sha256": hashlib.sha256((W / PROTOCOL_FILE).read_bytes()).hexdigest(),
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "numpy": np.__version__,
    "backend": "pure NumPy parameter-matched specificity-regularized physics-residual 1D CNN",
    "gradient_check": "passed",
    "parameter_counts": prototype_counts,
    "n_eggs": N,
    "outer_folds": 8,
    "dprime_accuracy_correlation": dprime_correlation,
    "claim_limit": P["claim_limit"],
}
(D / f"{OUTPUT_TAG}_run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")

selected = metrics[metrics.scenario.isin(["nominal_010", "nominal_020", "mixed_mismatch", "real_unmodified", "zero_signal_stress", "shuffled_concentration", "calibration_decoy_mean", "heldout_decoy_mean"])]
print(selected.to_string(index=False), flush=True)
print(pd.DataFrame(interval_rows).to_string(index=False), flush=True)
print("COMPLETED", time.time() - t0, flush=True)
