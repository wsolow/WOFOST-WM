"""Profit and forecast-RMSE landscapes over STFM parameter space, from one rl/stfm/run_stfm_noise.py run.

    python3 -m plot.decision_boundary.param_landscape --run _stfm_runs/noise/idaho_lag0/nitro_mod1/20261126_172824 \
        --method pca
    python3 -m plot.decision_boundary.param_landscape --run <run> --method tsne --perplexity 30

The unit-space parameter vectors of every evaluated set (coordinates that never vary are dropped) are embedded
in 2D with PCA or t-SNE (scikit-learn). Each figure is a filled contour of the metric over that embedding (darker =
higher), with the sets as markers by generation method and the default and oracle parameters as black markers.
The surface is ``--surface gaussian`` (default: a Gaussian-process regression of the metric on the 2D coordinates,
with a white-noise term so it smooths over episode noise instead of passing through every set, drawn on a grid
and blank outside the sets' hull or far from every set) or ``--surface triangle`` (linear interpolation on the
Delaunay triangulation of the sets, exact at every set). t-SNE keeps
neighbourhoods, not distances: read clusters from it and gradients from PCA.

Output: plot/figures/decision_boundary/<lag>/<domain>/<policy>_<method>_{profit,rmse}.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "_stfm_runs" / "noise"
FIGURES = ROOT / "plot" / "figures" / "decision_boundary"
TEXT, REF = "#1f1f1f", "#8c8c8c"
CMAP = "Purples"  # one hue, light -> dark = low -> high
# Generation method -> (label, color, marker); categorical slots 1-3 (validated all-pairs), shapes as a 2nd cue.
METHODS = {
    "interp": ("Default → oracle line", "#257de0", "o"),
    "random": ("Random (global + local)", "#f47230", "^"),
    "noise_walk": ("Noise walk (from oracle + default)", "#00b894", "s"),
}
# (label, marker, size): sizes chosen so the star and diamond look the same size (a star fills less of its box)
REFERENCES = {"default": ("Default (trained)", "*", 120), "oracle": ("Oracle (true)", "D", 55)}


def embed(X: np.ndarray, method: str, perplexity: float, seed: int) -> tuple[np.ndarray, list[str]]:
    """(P, 2) embedding of the parameter vectors and the two axis labels."""
    if method == "pca":
        from sklearn.decomposition import PCA

        pca = PCA(n_components=2, random_state=seed)
        Y = pca.fit_transform(X)
        return Y, [f"PC{i + 1} ({r:.0%} var.)" for i, r in enumerate(pca.explained_variance_ratio_)]
    from sklearn.manifold import TSNE

    perplexity = min(perplexity, (len(X) - 1) / 3)  # sklearn needs perplexity < n_samples
    Y = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(X)
    return Y, ["t-SNE 1", "t-SNE 2"]


def unique_points(Y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Duplicate embedded points (default = interp alpha 0, oracle = alpha 1) break the triangulation: average them."""
    key = np.round(Y, 9)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    Yu = np.array([Y[inv == k].mean(axis=0) for k in range(inv.max() + 1)])
    zu = np.array([z[inv == k].mean() for k in range(inv.max() + 1)])
    return Yu, zu


def gaussian_surface(Y, z, grid: int = 200, mask_factor: float = 2.0, seed: int = 0):
    """Gaussian-process mean of ``z`` on a ``grid`` x ``grid`` lattice over the embedding's bounding box.

    Coordinates are standardized and the kernel is constant * anisotropic RBF + white noise, all fitted by
    marginal likelihood, so the smoothness scale and the noise level come from the data. Cells outside the sets'
    convex hull, or farther from the nearest set than ``mask_factor`` times the 95th percentile of the
    nearest-neighbour spacing, are NaN (left blank)."""
    from scipy.spatial import Delaunay, cKDTree
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    mu, sd = Y.mean(axis=0), Y.std(axis=0)
    Ys = (Y - mu) / sd
    kernel = ConstantKernel(1.0) * RBF(length_scale=[0.3, 0.3], length_scale_bounds=(1e-2, 1e1)) + WhiteKernel(
        0.1, noise_level_bounds=(1e-5, 1e1)
    )
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed).fit(Ys, z)
    print(f"[INFO] GP kernel: {gp.kernel_}")

    gx = np.linspace(Y[:, 0].min(), Y[:, 0].max(), grid)
    gy = np.linspace(Y[:, 1].min(), Y[:, 1].max(), grid)
    GX, GY = np.meshgrid(gx, gy)
    G = np.column_stack([GX.ravel(), GY.ravel()])
    Gs = (G - mu) / sd
    Z = gp.predict(Gs)

    tree = cKDTree(Ys)
    nn = tree.query(Ys, k=2)[0][:, 1]
    far = tree.query(Gs)[0] > mask_factor * np.quantile(nn, 0.95)
    outside = Delaunay(Ys).find_simplex(Gs) < 0
    Z[far | outside] = np.nan
    return GX, GY, Z.reshape(GX.shape)


def landscape(ax, Y, z, methods, axis_labels, refs_only: bool = False, surface: str = "gaussian", seed: int = 0):
    """Filled contour of ``z`` over the embedding (``surface``: ``gaussian`` smoothed GP surface or ``triangle``
    linear interpolation on the Delaunay triangulation), with the sets on top. ``refs_only`` draws only the default
    and oracle markers; the contour still uses every set."""
    Yu, zu = unique_points(Y, z)
    lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
    norm = plt.Normalize(lo, hi)
    levels = np.linspace(lo, hi, 13)
    if surface == "triangle":
        tri = mtri.Triangulation(Yu[:, 0], Yu[:, 1])
        ax.tricontourf(tri, zu, levels=levels, cmap=CMAP, norm=norm, zorder=1)
        ax.tricontour(tri, zu, levels=levels, colors="white", linewidths=0.4, alpha=0.7, zorder=2)
    else:
        GX, GY, Z = gaussian_surface(Yu, zu, seed=seed)
        Z = np.clip(Z, lo, hi)  # the GP mean can overshoot the observed range slightly
        ax.contourf(GX, GY, Z, levels=levels, cmap=CMAP, norm=norm, zorder=1)
        ax.contour(GX, GY, Z, levels=levels, colors="white", linewidths=0.4, alpha=0.7, zorder=2)

    for m, (label, color, marker) in METHODS.items():
        sel = methods == m
        if sel.any() and not refs_only:
            ax.scatter(
                Y[sel, 0],
                Y[sel, 1],
                facecolors="none",  # outline only, so the contour colour underneath stays visible
                edgecolors=color,
                marker=marker,
                s=26,
                linewidths=1.0,
                label=label,
                zorder=5,
            )
    for m, (label, marker, size) in REFERENCES.items():
        sel = methods == m
        if sel.any():
            i = np.flatnonzero(sel)[0]
            ax.scatter(
                Y[i, 0],
                Y[i, 1],
                facecolors="none",
                edgecolors=TEXT,
                marker=marker,
                s=size,
                linewidths=1.6,
                label=label,
                zorder=10,
            )

    # Pad the limits so markers on the hull edge are not clipped (contourf pins the axes to the data otherwise)
    pad = 0.04 * (Y.max(axis=0) - Y.min(axis=0))
    ax.set_xlim(Y[:, 0].min() - pad[0], Y[:, 0].max() + pad[0])
    ax.set_ylim(Y[:, 1].min() - pad[1], Y[:, 1].max() + pad[1])
    ax.set_xlabel(axis_labels[0], color=TEXT)
    ax.set_ylabel(axis_labels[1], color=TEXT)
    ax.tick_params(colors=REF, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(REF)
    return norm


def figure_path(run: Path, method: str, metric: str) -> Path:
    try:
        rel = run.resolve().relative_to(RUNS.resolve())  # <lag>/<domain>/<policy>
        sub, name = rel.parent, rel.name
    except ValueError:
        sub, name = Path("other"), run.name
    return FIGURES / sub / f"{name}_{method}_{metric}.png"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="Run directory with results.npz (rl/stfm/run_stfm_noise.py)")
    parser.add_argument("--method", choices=["pca", "tsne"], default="pca", help="Dimensionality reduction")
    parser.add_argument("--perplexity", type=float, default=30.0, help="t-SNE perplexity")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--var", default="NAVAIL", help="Forecast output variable for the RMSE figure")
    parser.add_argument("--out", help="Output directory (default: plot/figures/decision_boundary/<lag>/<domain>)")
    parser.add_argument(
        "--refs_only",
        action="store_true",
        help="Mark only the default and oracle (contour unchanged); writes *_refs.png next to the full figures",
    )
    parser.add_argument(
        "--surface",
        choices=["gaussian", "triangle"],
        default="gaussian",
        help="Contour surface: smoothed Gaussian-process fit on a grid, or linear interpolation on triangles",
    )
    args = parser.parse_args()

    run = Path(args.run)
    d = np.load(run / "results.npz")
    theta, methods = d["theta"], d["method"].astype(str)
    keep = theta.std(axis=0) > 1e-12
    X = theta[:, keep]
    print(f"[INFO] {len(X)} parameter sets, {keep.sum()} varying coordinates of {theta.shape[1]}; {args.method}")
    Y, axis_labels = embed(X, args.method, args.perplexity, args.seed)

    title = " / ".join(run.resolve().parts[-3:])
    metrics = {
        "profit": ("profit", "Mean seasonal profit"),
        "rmse": (f"forecast_rmse_{args.var}", f"{args.var} forecast RMSE (normalized)"),
    }
    for slug, (key, zlabel) in metrics.items():
        z = d[key]
        fig, ax = plt.subplots(figsize=(8.5, 6.5))
        norm = landscape(ax, Y, z, methods, axis_labels, refs_only=args.refs_only, surface=args.surface, seed=args.seed)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=ax, pad=0.02)
        cb.set_label(zlabel, color=TEXT)
        cb.ax.tick_params(colors=REF, labelsize=8)
        ax.set_title(
            f"{zlabel} over STFM parameters ({args.method.upper() if args.method == 'pca' else 't-SNE'})\n" f"{title}",
            color=TEXT,
            fontsize=11,
        )
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.1),
            ncol=len(labels),
            frameon=False,
            fontsize=8,
            handletextpad=0.3,
            columnspacing=1.2,
        )
        stem = f"{slug}_refs" if args.refs_only else slug
        path = (
            Path(args.out) / f"{run.name}_{args.method}_{stem}.png" if args.out else figure_path(run, args.method, stem)
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] Wrote {path}")


if __name__ == "__main__":
    main()
