"""Train LLRR models and run synthetic recovery or image clustering experiments."""
import argparse
import json
import math
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from scipy.sparse import issparse
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix
import torch
from torch.nn import functional as F

from model import Unrolled, lrr_trace, svt, theorem_trace


def batches(samples, size, generator=None):
    order = torch.randperm(samples, generator=generator) if generator is not None else torch.arange(samples)
    return order.split(size)


def fit(a, y, x, method, args, *, reconstruction=False, depth=None):
    network = Unrolled(a, depth or args.depth, method, nu=args.nu)
    optimizer = torch.optim.Adam(network.parameters(), lr=args.lr)
    rng = torch.Generator().manual_seed(args.seed + 20)
    losses = []
    for _ in range(args.epochs):
        total = 0.
        for idx in batches(len(y), args.batch, rng):
            optimizer.zero_grad(set_to_none=True)
            observed = y[idx].to(a.device)
            truth = None if reconstruction else x[idx].to(a.device)
            states = network(observed)
            if reconstruction:
                output = states[-1]
                nuclear = torch.linalg.svdvals(output).sum(-1).mean()
                loss = 0.5 * (a @ output - observed).square().sum((-2, -1)).mean() + args.lam * nuclear
            else:
                measured = states if args.deep_supervision else states[-1:]
                loss = torch.stack([F.mse_loss(output, truth) for output in measured]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{method}: nonfinite training loss; reduce --lr")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=10, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        losses.append(total / len(y))
    return network.eval(), losses


@torch.no_grad()
def recovery_curve(predict, y, x, batch_size, device):
    numerator = denominator = None
    for idx in batches(len(y), batch_size):
        truth = x[idx].to(device)
        values = predict(y[idx].to(device))
        error = np.asarray([float((item - truth).double().square().sum()) for item in values])
        numerator = error if numerator is None else numerator + error
        value = float(truth.double().square().sum())
        denominator = value if denominator is None else denominator + value
    return np.log10(np.maximum(numerator / denominator, np.finfo(float).tiny)).tolist()


def plot_curves(path, curves, ylabel, xlabel="Layer / iteration", zero_origin=False):
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for name, values in curves.items():
        start = 0 if zero_origin else 1
        axis.plot(np.arange(start, start + len(values)), values, label=name)
    axis.set(xlabel=xlabel, ylabel=ylabel)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding="utf-8")


def simulate(args, device, dtype):
    if args.demo:
        args.m, args.p, args.columns, args.rank = 16, 6, 10, 2
        args.train_samples, args.test_samples, args.batch = 24, 12, 6
        args.depth, args.iterations, args.epochs = 4, 12, 2
    if not 1 <= args.rank <= min(args.p, args.columns) or args.m < args.p:
        raise ValueError("require rank <= min(p, columns) and m >= p")
    rng = torch.Generator().manual_seed(args.seed)
    a_cpu = torch.randn(args.m, args.p, generator=rng, dtype=dtype) / math.sqrt(args.m)
    a = a_cpu.to(device)

    def cases(count):
        left = torch.randn(count, args.p, args.rank, generator=rng, dtype=dtype)
        right = torch.randn(count, args.columns, args.rank, generator=rng, dtype=dtype)
        x = left @ right.mT / math.sqrt(args.rank)
        noise = torch.randn(count, args.m, args.columns, generator=rng, dtype=dtype)
        return x, a_cpu @ x, noise

    train_x, train_clean, train_noise = cases(args.train_samples)
    test_x, test_clean, test_noise = cases(args.test_samples)
    torch.save({"dictionary": a_cpu, "test_truth": test_x, "test_standard_noise": test_noise},
               args.out / "test_inputs.pt")
    results = {}
    for variance in args.variance:
        observed = train_clean + math.sqrt(variance) * train_noise
        test_y = test_clean + math.sqrt(variance) * test_noise
        vari = args.out / f"variance_{variance:g}"
        vari.mkdir(exist_ok=True)
        curves, diagnostics = {}, {}
        for method in args.methods:
            net, losses = fit(a, observed, train_x, method, args)
            curves[method] = recovery_curve(net, test_y, test_x, args.batch, device)
            diagnostics[method] = {**net.diagnostics(), "training_loss": losses}
            torch.save(net.state_dict(), vari / f"{method}.pt")
        baseline = {}
        for lam in args.lrr_lambda:
            baseline[f"LRR lambda={lam:g}"] = recovery_curve(
                lambda y: lrr_trace(a, y, lam, args.iterations), test_y, test_x, args.batch, device)
        comparison = {**baseline, **{k: v for k, v in curves.items() if k in ("pwc", "pwc-constrained")}}
        plot_curves(vari / "fig3_nmse.png", curves, "log10(NMSE ratio)")
        plot_curves(vari / "fig4_lrr_comparison.png", comparison, "log10(NMSE ratio)")
        if variance == 0 and "llrr" in diagnostics:
            for name in ("threshold", "coupling_residual"):
                plot_curves(vari / f"fig2_{name}.png", {"LLRR": diagnostics["llrr"][name]},
                            name.replace("_", " "), zero_origin=True)
        results[str(variance)] = {"log10_nmse": curves, "lrr_log10_nmse": baseline, "diagnostics": diagnostics}
        print(f"Finished variance {variance:g}", flush=True)

    # A separate numerical check of the bound uses the finite test set to
    # determine a uniform B_op and epsilon. Training does not use these bounds.
    if args.theorem:
        operator_bound = float(torch.linalg.matrix_norm(test_x, ord=2).max())
        variance = max(args.variance)
        nuclear_bound = float(torch.linalg.svdvals(test_noise).sum(-1).max() * math.sqrt(variance))
        observed = test_clean + math.sqrt(variance) * test_noise
        nu = min(args.nu, 0.5 / ((args.rank + 1) * math.sqrt(args.p)))
        maxima = np.zeros(args.depth)
        for idx in batches(len(test_x), args.batch):
            x, y = test_x[idx].to(device), observed[idx].to(device)
            states, bounds, theta = theorem_trace(a, y, args.rank, operator_bound, nuclear_bound, args.depth, nu)
            maxima = np.maximum(maxima, [float((state - x).norm(dim=(-2, -1)).max()) for state in states])
        plot_curves(args.out / "theorem3_bound.png", {"test max error": maxima, "analytic bound": bounds},
                    "Frobenius norm")
        results["theorem3"] = {"nu": nu, "variance": variance, "Bop": operator_bound, "epsilon": nuclear_bound,
                               "max_error": maxima.tolist(), "upper_bound": bounds, "threshold": theta,
                               "all_within_bound": bool(np.all(maxima <= np.asarray(bounds) + 1e-9))}
    write_json(args.out / "results.json", {"arguments": vars(args), "results": results})


def load_features(path, x_key, y_key, layout):
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as handle:
            data, labels = handle[x_key], handle[y_key]
    elif suffix == ".mat" and h5py.is_hdf5(path):
        with h5py.File(path) as handle:
            data, labels = handle[x_key][...].T, handle[y_key][...].T
    elif suffix == ".mat":
        archive = loadmat(path, variable_names=(x_key, y_key))
        data, labels = archive[x_key], archive[y_key]
    else:
        raise ValueError("cluster data must be a .npz or .mat file")
    if issparse(data):
        data = data.toarray()
    labels = np.asarray(labels).reshape(-1)
    if layout == "features-first":
        if data.ndim != 2:
            raise ValueError("features-first expects a 2D feature matrix")
        data = data.T
    if len(data) != len(labels) or not np.isfinite(data).all() or data.ndim < 2:
        raise ValueError("sample/label counts must agree and features must be finite")
    return np.asarray(data, dtype=np.float32).reshape(len(data), -1), labels


def cluster_metrics(labels, predictions):
    counts = contingency_matrix(labels, predictions)
    rows, cols = linear_sum_assignment(counts, maximize=True)
    return {"ACC": float(counts[rows, cols].sum() / len(labels)),
            "NMI": float(normalized_mutual_info_score(labels, predictions, average_method="arithmetic")),
            "PUR": float(counts.max(axis=0).sum() / len(labels))}


@torch.no_grad()
def cluster_features(network, y, a, method, args):
    all_codes = []
    residual_sq = 0.
    for observed in y.split(args.columns, dim=-1):
        tile = observed.to(a.device)
        if method == "lrr":
            estimate = lrr_trace(a, tile, args.lam, args.iterations, tolerance=1e-6)[-1]
        else:
            estimate = network(tile)[-1]
        residual_sq += float((tile - a @ estimate).double().square().sum())
        all_codes.append(estimate.mT.cpu())
    return torch.cat(all_codes).numpy(), math.sqrt(residual_sq)


def cluster(args, device, dtype):
    rng = np.random.default_rng(args.seed)
    if args.demo:
        centers = rng.uniform(0, 1, size=(3, 12))
        labels = np.repeat(np.arange(3), 30)
        data = centers[labels] + rng.normal(0, .03, (90, 12))
        args.dictionary_size, args.columns, args.depth, args.epochs = 6, 15, 3, 2
    else:
        if args.input is None:
            raise ValueError("cluster requires --input or --demo")
        data, labels = load_features(args.input, args.x_key, args.y_key, args.layout)
    if not 1 <= args.dictionary_size <= len(data) or not 2 <= len(np.unique(labels)) <= len(data):
        raise ValueError("dictionary size or label set is invalid")
    if args.scaling == "unit":
        low, high = data.min(), data.max()
        data = (data - low) / max(high - low, 1e-12)
    elif args.scaling == "l2":
        data = data / np.maximum(np.linalg.norm(data, axis=1, keepdims=True), 1e-12)
    data = data + rng.normal(0, math.sqrt(args.cluster_variance), data.shape)
    dictionary_indices = rng.choice(len(data), args.dictionary_size, replace=False)
    order = rng.permutation(len(data))
    clean_blocks = torch.as_tensor(np.asarray(data[order].T), dtype=dtype)
    a = torch.as_tensor(data[dictionary_indices].T, dtype=dtype, device=device)
    scale = float(torch.linalg.matrix_norm(a, ord=2)) if args.dictionary_scale == "spectral" else 1.0
    if scale == 0 or torch.count_nonzero(a) == 0:
        raise ValueError("the selected dictionary contains only zeros")
    a = a / scale
    clean_blocks = clean_blocks / scale
    # Each network application sees a whole feature matrix. Pad only the tail
    # when stacking training blocks, and remove that padding before evaluation.
    training = torch.stack([F.pad(block, (0, args.columns - block.shape[-1]))
                            for block in clean_blocks.split(args.columns, dim=-1)])
    targets = None
    if args.cluster_training == "pseudo":
        targets = svt(torch.linalg.pinv(a.cpu()) @ training, args.lam)
    output = {}
    for method in ["lrr", *args.methods]:
        network = None
        if method != "lrr":
            network, losses = fit(a, training, targets, method, args,
                                  reconstruction=args.cluster_training == "reconstruction")
            torch.save(network.state_dict(), args.out / f"{method}.pt")
        codes, residual = cluster_features(network, clean_blocks, a, method, args)
        codes = codes[np.argsort(order)]
        predicted = KMeans(n_clusters=len(np.unique(labels)), n_init=20, random_state=args.seed).fit_predict(codes)
        item = {**cluster_metrics(labels, predicted), "reconstruction_F": residual * scale}
        if network is not None:
            item.update(training_loss=losses, diagnostics=network.diagnostics())
        output[method] = item
        np.savez_compressed(args.out / f"{method}_features.npz", X=codes, y=labels, predictions=predicted)
        if args.tsne and method == ("pwc" if "pwc" in args.methods else args.methods[0]):
            subset = rng.choice(len(codes), min(len(codes), args.tsne_max), replace=False)
            gt = labels[subset]
            coordinates = TSNE(perplexity=min(30, len(subset) - 1), init="random",
                               random_state=args.seed).fit_transform(codes[subset])
            np.savez_compressed(args.out / "fig6_tsne.npz", coordinates=coordinates, y=gt)
            fig, axis = plt.subplots()
            for label in np.unique(gt):
                points = coordinates[gt == label]
                axis.scatter(points[:, 0], points[:, 1], s=6, label=str(label))
            if len(np.unique(gt)) <= 20:
                axis.legend(fontsize=6)
            fig.tight_layout()
            fig.savefig(args.out / "fig6_tsne.png", dpi=160)
            plt.close(fig)
    for name, path in args.baseline:
        if name in output:
            raise ValueError(f"duplicate or reserved baseline name: {name}")
        codes = np.load(path, allow_pickle=False)
        if codes.ndim != 2 or len(codes) != len(labels) or not np.isfinite(codes).all():
            raise ValueError(f"{name} requires a finite 2D NPY feature matrix in original sample order")
        predictions = KMeans(n_clusters=len(np.unique(labels)), n_init=20, random_state=args.seed).fit_predict(codes)
        output[name] = cluster_metrics(labels, predictions)
    if args.depth_sweep:
        errors = {}
        for depth in range(1, args.depth_sweep + 1):
            model, _ = fit(a, training, targets, "pwc", args, depth=depth,
                           reconstruction=args.cluster_training == "reconstruction")
            _, error = cluster_features(model, clean_blocks, a, "pwc", args)
            errors[depth] = error * scale
        output["depth_sweep"] = errors
        plot_curves(args.out / "fig7_depth.png", {"LLRR-PWC": list(errors.values())}, "||Y - A X||_F")
    np.savez_compressed(args.out / "dictionary.npz", A=a.cpu().numpy(), data_scale=scale, indices=dictionary_indices, order=order)
    write_json(args.out / "results.json", {"arguments": vars(args), "dictionary_scale": scale, "results": output})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["simulate", "cluster"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--methods", nargs="+", default=["llrr", "pwc", "llrr-fixed", "lista"],
                        choices=["llrr", "pwc", "pwc-constrained", "llrr-fixed", "lista"])
    parser.add_argument("--deep-supervision", action="store_true")
    parser.add_argument("--theorem", action="store_true")
    parser.add_argument("--tsne", action="store_true")
    parser.add_argument("--variance", nargs="+", type=float, default=[0., .1, .2])
    parser.add_argument("--lrr-lambda", nargs="+", type=float, default=[.001, .01, .05, .1])
    parser.add_argument("--cluster-variance", type=float, default=0.)
    parser.add_argument("--lam", type=float, default=.05)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--nu", type=float, default=.01)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--baseline", action="append", nargs=2, default=[], metavar=("NAME", "NPY"))
    parser.add_argument("--x-key", default="X")
    parser.add_argument("--y-key", default="y")
    parser.add_argument("--layout", choices=["samples-first", "features-first"], default="samples-first")
    parser.add_argument("--scaling", choices=["unit", "l2", "none"], default="unit")
    parser.add_argument("--dictionary-scale", choices=["spectral", "raw"], default="spectral")
    parser.add_argument("--cluster-training", choices=["pseudo", "reconstruction"], default="pseudo")
    for name, default in {"m": 384, "p": 40, "columns": 40, "rank": 8, "depth": 10, "epochs": 10,
                          "batch": 40, "train-samples": 8000, "test-samples": 1000, "iterations": 50,
                          "dictionary-size": 40, "depth-sweep": 0, "tsne-max": 2000,
                          "threads": 2, "seed": 11}.items():
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    if min(args.m, args.p, args.columns, args.rank, args.depth, args.epochs, args.batch, args.train_samples,
           args.test_samples, args.iterations, args.threads) <= 0:
        parser.error("dimensions, batch, iterations and epochs must be positive")
    if min(args.variance + args.lrr_lambda + [args.cluster_variance, args.lam]) < 0 or not 0 < args.nu < 1:
        parser.error("variances and regularization must be nonnegative, nu in (0,1)")
    if args.lr <= 0 or args.depth_sweep < 0 or args.tsne_max < 2:
        parser.error("invalid learning rate, depth sweep or t-SNE sample cap")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    run = simulate if args.experiment == "simulate" else cluster
    run(args, torch.device(args.device), getattr(torch, args.dtype))
    print(f"Results saved to {args.out}")


if __name__ == "__main__":
    main()
