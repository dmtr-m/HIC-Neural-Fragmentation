"""Plot real-data spatial or momentum MST reward diagnostics.

Run from the project root with:
    .venv/bin/python experiments/plot_mst_rewards.py
    .venv/bin/python experiments/plot_mst_rewards.py --momentum
Add --isotope-filter to either command for MST -> isotope filter -> reward.

Uses the illustrative coefficients from tests/test_reward_wrapper.py, not a
calibrated nuclear interaction. Outputs plots, event scores, and a report.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/hic-mst-rewards-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/hic-mst-rewards-cache")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset.collate import collate_events  # noqa: E402
from dataset.dataset import EventsDataset  # noqa: E402
from model.baselines import (  # noqa: E402
    MomentumMST,
    SpatialMST,
    StableIsotopeFilter,
    evaluate_baseline,
)
from rewards.coulomb import CoulombEnergyReward  # noqa: E402
from rewards.kinetic_energy import KineticEnergyReward  # noqa: E402
from rewards.skyrme2 import Skyrme2EnergyReward  # noqa: E402
from rewards.skyrme3 import Skyrme3EnergyReward  # noqa: E402
from rewards.weizsaecker import WeizsaeckerEnergyReward  # noqa: E402
from rewards.wrapper import RewardWrapper  # noqa: E402
from rewards.yukawa import YukawaEnergyReward  # noqa: E402

DATA = ROOT / "data/urqmd_parquet/xecs_hse.parquet"
OUTPUT = ROOT / "experiments/results/mst_rewards_fb_3_3p5"
MOMENTUM_OUTPUT = ROOT / "experiments/results/momentum_mst_rewards_fb_3_3p5"
ISOTOPE_TABLE = ROOT / "data/stable_isotopes.csv"
FILTER_CHECKS = {
    "particles_and_charge_preserved": True,
    "no_cross_parent_merges": True,
    "maximal_table_core_per_parent": True,
    "all_other_nucleons_are_singletons": True,
}
B_MIN, B_MAX = 3.0, 3.5
CUTOFF, MASS, WEIGHT = 4.0, 0.938, 0.4
MOMENTUM_CUTOFF = 0.2
POSITIVE_FRACTION_POLICY = (
    "For reward sign statistics, events with fragment_count == particle_count "
    "are analytically zero; all other events use R > 0. Raw scores and other "
    "statistics are unchanged. No energy tolerance or clipping is applied."
)
P = ["fParticles." + name for name in ("fPx", "fPy", "fPz")]
X = ["fParticles." + name for name in ("fX", "fY", "fZ")]
PDG, STATUS, TIME = ["fParticles." + name for name in ("fPdg", "fStatus", "fT")]
INDICES = dict(momentum_indices=(0, 1, 2), position_indices=(3, 4, 5), mass_index=6)
PARAMETERS = {
    "coulomb": {"e_squared": 0.00144},
    "yukawa": {"v0": -0.02, "gamma_y": 1.4},
    "skyrme2": {"t1": -1.0, "alpha": 0.25},
    "skyrme3": {"t_gamma": 2.0, "alpha": 0.25, "gamma": 1.46},
    "weizsaecker": {
        "a_v": 0.016,
        "a_s": 0.018,
        "a_c": 0.00072,
        "a_a": 0.0235,
        "a_p": 0.011,
    },
}


def load_dataset():
    frame = (
        pl.scan_parquet(DATA)
        .filter((pl.col("fB") >= B_MIN) & (pl.col("fB") < B_MAX))
        .select("fEventNr", "fB", "fNpa", *P, *X, PDG, STATUS, TIME)
        .collect()
    )
    times = frame[TIME].explode().drop_nulls()
    if times.min() != times.max():
        raise ValueError("This diagnostic expects the common-time source snapshot")
    frame = frame.with_columns(
        pl.Series("model_mass", [[MASS] * len(row) for row in frame[P[0]]])
    )
    dataset = EventsDataset(
        frame,
        particle_columns=[*P, *X, "model_mass"],
        pdg_features=["charge"],
        event_columns=["fEventNr", "fB", "fNpa"],
        particle_wise_limits={PDG: {2212, 2112}, STATUS: {0}, P[2]: (0, None)},
        preload=True,
    )
    return dataset, {"min": times.min(), "max": times.max()}


def double_precision_batch(items):
    batch = collate_events(items)
    # The dataset encodes features in float32; use float64 arithmetic for scoring.
    batch["particles"] = batch["particles"].double()
    return batch


def summary(values, *, zero_energy_events=None):
    """Summarize raw values, excluding analytically zero events from positive counts.

    For reward arrays, pass particle_count == fragment_count: on-shell free
    nucleons have zero internal kinetic, interaction and reference energies.
    Their small boost/subtraction residuals must not count as physical positives.
    Non-singleton energies retain their sign regardless of magnitude. Omit the
    mask when summarizing quantities such as particle or fragment counts.
    """
    positive = values > 0
    if zero_energy_events is not None:
        zero_energy_events = np.asarray(zero_energy_events, dtype=bool)
        if zero_energy_events.shape != values.shape:
            raise ValueError("zero_energy_events must match values.shape")
        positive &= ~zero_energy_events
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "min": float(values.min()),
        "p05": float(np.quantile(values, 0.05)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(values.max()),
        "positive_fraction": float(positive.mean()),
    }


def git_provenance():
    """Read provenance of the code executing now, rather than a reference report."""
    return {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "branch": subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=ROOT, text=True
        ).strip(),
        "git_worktree_has_uncommitted_changes": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ROOT, text=True
            ).strip()
        ),
    }


def histogram(ax, values, title, color, bins=None):
    if bins is None:
        bins = int(np.clip(len(np.histogram_bin_edges(values, bins="fd")) - 1, 20, 70))
    ax.hist(
        values, bins=bins, color=color, alpha=0.85, edgecolor="white", linewidth=0.4
    )
    ax.axvline(values.mean(), color="#273444", linestyle="--", linewidth=1.3)
    ax.set_title(title, loc="left", fontsize=12, pad=32)
    ax.set_xlabel("Reward contribution [GeV / event]")
    ax.set_ylabel("Events")
    ax.text(
        0.0,
        1.035,
        f"Mean {values.mean():+.4f}  ·  median {np.median(values):+.4f}  ·  SD {values.std(ddof=1):.4f}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)


def plot_distributions(
    scores,
    n_events,
    *,
    momentum=False,
    cutoff=CUTOFF,
    output=OUTPUT,
    isotope_filter=False,
):
    plt.rcParams.update(
        {"font.size": 10, "axes.titleweight": "medium", "savefig.facecolor": "white"}
    )
    physical, total = scores["physical"], scores["total"]
    edges = np.histogram_bin_edges(np.concatenate((physical, total)), bins=40)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1), sharey=True)
    histogram(axes[0], physical, "Physical reward: −(T + V)", "#D98332", edges)
    histogram(axes[1], total, "Combined reward: −(T + V) + 0.4 B", "#3978AF", edges)
    for ax in axes:
        ax.set_xlabel("Event reward [GeV]")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    axes[1].set_ylabel("")
    fig.suptitle(
        f"{'Momentum' if momentum else 'Spatial'} MST"
        + (" + isotope filter" if isotope_filter else "")
        + ("" if isotope_filter else " · reward distributions")
        + f" · {B_MIN:g} ≤ fB < {B_MAX:g} fm",
        fontsize=16,
        y=0.97,
    )
    fig.text(
        0.5,
        0.88,
        f"{n_events:,} raw UrQMD events · "
        + (
            f"pair-COM |Δp*| ≤ {cutoff:g} GeV/c · frozen snapshot for rewards"
            if momentum
            else f"pair-rest-frame cutoff {cutoff:g} fm · frozen snapshot"
        ),
        ha="center",
    )
    fig.text(
        0.5,
        0.035,
        "Diagnostic test coefficients · status-0 p/n, pz ≥ 0 · m = 0.938 GeV · dashed lines: means · full ranges shown",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.18, top=0.72, wspace=0.14)
    fig.savefig(output / "reward_distributions.png", dpi=180)
    fig.savefig(output / "reward_distributions.svg")
    plt.close(fig)

    panels = [
        ("kinetic", "Kinetic: −T", "#53728E"),
        ("coulomb", "Coulomb: −U_C", "#B6784F"),
        ("yukawa", "Yukawa: −U_Y", "#4D927D"),
        ("skyrme2", "Skyrme two-body: −U₂", "#8C79AD"),
        ("skyrme3", "Skyrme density-power: −U₃", "#AB6881"),
        ("weizsaecker", "Binding preference: +0.4 B(A,Z)", "#C29737"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8))
    for ax, (name, title, color) in zip(axes.flat, panels):
        histogram(ax, scores[name], title, color)
    fig.suptitle(
        f"Signed reward contributions · {'Momentum' if momentum else 'Spatial'} MST + isotope filter"
        if isotope_filter
        else "Signed contributions to the combined "
        + ("momentum MST reward" if momentum else "MST reward"),
        fontsize=16,
        y=0.98,
    )
    fig.text(
        0.5,
        0.925,
        f"{n_events:,} events · {B_MIN:g} ≤ fB < {B_MAX:g} fm · "
        + (f"|Δp*| ≤ {cutoff:g} GeV/c · " if momentum else "")
        + "diagnostic test coefficients",
        ha="center",
    )
    fig.text(
        0.5,
        0.025,
        "Each panel uses its own horizontal scale; the six contributions sum to the combined event reward.",
        ha="center",
        fontsize=10,
    )
    fig.subplots_adjust(
        left=0.07, right=0.98, bottom=0.12, top=0.82, hspace=0.5, wspace=0.32
    )
    fig.savefig(output / "reward_contributions.png", dpi=180)
    fig.savefig(output / "reward_contributions.svg")
    plt.close(fig)


def make_reward_wrapper(*, regularization_coefficient=WEIGHT):
    """The explicitly selected diagnostic coefficients, shared by plot scripts."""
    return RewardWrapper(
        **INDICES,
        charge_index=7,
        energy_terms={
            "kinetic": KineticEnergyReward(),
            "coulomb": CoulombEnergyReward(**PARAMETERS["coulomb"]),
            "yukawa": YukawaEnergyReward(**PARAMETERS["yukawa"]),
            "skyrme2": Skyrme2EnergyReward(**PARAMETERS["skyrme2"]),
            "skyrme3": Skyrme3EnergyReward(**PARAMETERS["skyrme3"]),
        },
        weizsaecker=WeizsaeckerEnergyReward(**PARAMETERS["weizsaecker"]),
        regularization_coefficient=regularization_coefficient,
    )


class FilteredMST(torch.nn.Module):
    """Experiment-only composition of existing modules, with per-event audits."""

    def __init__(self, baseline, postprocessor):
        super().__init__()
        self.baseline = baseline
        self.postprocessor = postprocessor
        self.allowed = set(postprocessor.isotopes)
        self.max_a_cache = {}
        self.history = {
            name: []
            for name in (
                "parent_fragment_count",
                "free_nucleon_count",
                "stable_nucleus_count",
                "retained_nucleon_count",
            )
        }

    @torch.no_grad()
    def forward(self, events, mask=None):
        parents = self.baseline(events, mask)
        labels = self.postprocessor(events, parents, mask)
        active = parents >= 0 if mask is None else mask & (parents >= 0)
        if not torch.equal(labels >= 0, active):
            raise AssertionError("Isotope filtering changed active particle membership")
        p, c, q, active = (
            tensor.detach().cpu().numpy()
            for tensor in (
                parents,
                labels,
                events[..., self.postprocessor.charge_index],
                active,
            )
        )
        diagnostics = {name: [] for name in self.history}
        for row in range(len(events)):
            before = active[row]
            if q[row, before].sum() != q[row, c[row] >= 0].sum():
                raise AssertionError("Isotope filtering changed total charge")
            parent_ids = np.unique(p[row, before])
            groups, sizes = np.unique(c[row, before], return_counts=True)
            core_by_parent = {}
            for group, size in zip(groups, sizes):
                members = before & (c[row] == group)
                origins = np.unique(p[row, members])
                if len(origins) != 1:
                    raise AssertionError("Filtered fragment crossed parent boundaries")
                if size > 1:
                    parent = int(origins[0])
                    z = int(q[row, members].sum())
                    if (
                        int(size) - z,
                        z,
                    ) not in self.allowed or parent in core_by_parent:
                        raise AssertionError(
                            "Expected at most one table-listed core per parent"
                        )
                    core_by_parent[parent] = int(size)
            for parent in parent_ids:
                members = before & (p[row] == parent)
                z = int(q[row, members].sum())
                n = int(members.sum()) - z
                if (n, z) not in self.max_a_cache:
                    self.max_a_cache[n, z] = max(
                        (ni + zi for ni, zi in self.allowed if ni <= n and zi <= z),
                        default=1,
                    )
                if core_by_parent.get(int(parent), 1) != self.max_a_cache[n, z]:
                    raise AssertionError(
                        "Filtered core does not have maximal feasible A"
                    )
            diagnostics["parent_fragment_count"].append(len(parent_ids))
            diagnostics["free_nucleon_count"].append(int((sizes == 1).sum()))
            diagnostics["stable_nucleus_count"].append(int((sizes > 1).sum()))
            diagnostics["retained_nucleon_count"].append(int(sizes[sizes > 1].sum()))
        for name, values in diagnostics.items():
            self.history[name].append(np.asarray(values, dtype=np.int64))
        return labels

    def diagnostics(self):
        return {name: np.concatenate(values) for name, values in self.history.items()}


def filter_configuration(postprocessor):
    return {
        "table": str(ISOTOPE_TABLE),
        "table_sha256": hashlib.sha256(ISOTOPE_TABLE.read_bytes()).hexdigest(),
        "allowed_compositions": len(postprocessor.isotopes),
        "selection": "Largest feasible A; species-aware nearest retention",
        "center": "Fixed original-parent geometric center in its frozen COM snapshot",
        "leftovers": "Each removed nucleon remains an individual singleton",
        "isotope_ties": "Smallest retained sum of squared radii, then lower Z and N",
        "radius_ties": "Input particle order",
        "binding_energy_acceptance": False,
    }


def filtered_output(output):
    return output.with_name(output.name + "_filtered")


def make_baseline(cutoff, *, momentum=False, isotope_filter=False):
    if momentum:
        baseline = MomentumMST(
            momentum_threshold=cutoff,
            momentum_indices=INDICES["momentum_indices"],
            mass_index=INDICES["mass_index"],
        )
    else:
        baseline = SpatialMST(distance_threshold=cutoff, **INDICES)
    if isotope_filter:
        baseline = FilteredMST(
            baseline, StableIsotopeFilter(ISOTOPE_TABLE, **INDICES, charge_index=7)
        )
    return baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--momentum", action="store_true", help="Use the momentum-only pair-COM MST"
    )
    parser.add_argument(
        "--isotope-filter",
        action="store_true",
        help="Retain one allowed isotope per MST parent; release singleton nucleons",
    )
    args = parser.parse_args()
    cutoff = MOMENTUM_CUTOFF if args.momentum else CUTOFF
    output = MOMENTUM_OUTPUT if args.momentum else OUTPUT
    if args.isotope_filter:
        output = filtered_output(output)
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    dataset, times = load_dataset()
    print(f"Selected {len(dataset):,} events; evaluating MST and rewards", flush=True)
    loader = DataLoader(
        dataset, batch_size=16, shuffle=False, collate_fn=double_precision_batch
    )
    baseline = make_baseline(
        cutoff, momentum=args.momentum, isotope_filter=args.isotope_filter
    )
    wrapper = make_reward_wrapper()
    history = {name: [] for name in (*wrapper.energy_terms, "weizsaecker")}

    def recorder(name, weight):
        def capture(module, inputs, output):
            history[name].append((-weight * output.sum(dim=1)).detach().cpu())

        return capture

    # Observe existing term outputs without another boost or changes to the wrapper.
    handles = [
        term.register_forward_hook(recorder(name, 1.0))
        for name, term in wrapper.energy_terms.items()
    ]
    handles.append(
        wrapper.weizsaecker.register_forward_hook(recorder("weizsaecker", WEIGHT))
    )
    try:
        result = evaluate_baseline(loader, baseline, wrapper)
    finally:
        for handle in handles:
            handle.remove()

    scores = {name: torch.cat(values).numpy() for name, values in history.items()}
    scores["physical"] = sum(scores[name] for name in wrapper.energy_terms)
    scores["total"] = result.rewards.numpy()
    zero_energy_events = (
        result.fragment_counts.numpy() == result.particle_counts.numpy()
    )
    if not all(np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Nonfinite rewards found; inspect before plotting")
    np.testing.assert_allclose(
        scores["physical"] + scores["weizsaecker"],
        scores["total"],
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        result.events[:, 2].numpy(), result.particle_counts.numpy()
    )
    rows = pl.DataFrame(
        {
            "fEventNr": result.events[:, 0].long().numpy(),
            "fB": result.events[:, 1].numpy(),
            "particle_count": result.particle_counts.numpy(),
            "fragment_count": result.fragment_counts.numpy(),
            **(baseline.diagnostics() if args.isotope_filter else {}),
            **{name + "_reward_gev": values for name, values in scores.items()},
        }
    )
    if args.momentum or args.isotope_filter:
        spatial_rows = pl.read_csv(OUTPUT / "event_rewards.csv")
        for name in ("fEventNr", "fB", "particle_count"):
            actual = rows[name].to_numpy()
            # CSV reads infer float64 for metadata originally encoded as float32.
            np.testing.assert_array_equal(
                actual, spatial_rows[name].to_numpy().astype(actual.dtype)
            )
    rows.write_csv(output / "event_rewards.csv")
    report = {
        "data": str(DATA.relative_to(ROOT)),
        **git_provenance(),
        "event_selection": {
            "fB_min_inclusive": B_MIN,
            "fB_max_exclusive": B_MAX,
            "event_count": len(dataset),
        },
        "particle_selection": {
            "pdg": [2212, 2112],
            "status": [0],
            "pz_min_inclusive": 0.0,
        },
        "mst": {
            "baseline": type(
                baseline.baseline if args.isotope_filter else baseline
            ).__name__,
            **(
                {
                    "pair_rest_frame_momentum_difference_cutoff_gev": cutoff,
                    "momentum_distance": "|p_i* - p_j*| = 2*k*, not k*",
                    "candidate_search": "all unordered pairs; no spatial cut",
                }
                if args.momentum
                else {"pair_rest_frame_cutoff_fm": cutoff}
            ),
            "time_convention": "frozen boosted snapshot, no propagation",
        },
        "source_time_fm": times,
        **(
            {
                "isotope_filter": filter_configuration(baseline.postprocessor),
                "filter_diagnostics": {
                    name: summary(values)
                    for name, values in baseline.diagnostics().items()
                },
                "filter_checks": FILTER_CHECKS,
            }
            if args.isotope_filter
            else {}
        ),
        "nucleon_mass_gev": MASS,
        "regularization_coefficient": WEIGHT,
        "coefficients": PARAMETERS,
        "coefficient_status": "Illustrative test values, not calibrated production parameters",
        "units": "GeV for energies, momenta and masses; fm for positions and ranges",
        "precision": "Dataset float32 encoding followed by float64 MST/reward arithmetic",
        "particle_counts": summary(result.particle_counts.numpy()),
        "fragment_counts": summary(result.fragment_counts.numpy()),
        "empty_events": int((result.particle_counts == 0).sum()),
        "reward_positive_fraction_policy": POSITIVE_FRACTION_POLICY,
        "reward_statistics_gev": {
            name: summary(values, zero_energy_events=zero_energy_events)
            for name, values in scores.items()
        },
        "checks": {
            "all_scores_finite": True,
            "contribution_sum_matches_wrapper": True,
            "event_particle_counts_aligned": True,
            **(
                {"same_events_and_particle_counts_as_spatial_diagnostic": True}
                if args.momentum or args.isotope_filter
                else {}
            ),
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_distributions(
        scores,
        len(dataset),
        momentum=args.momentum,
        cutoff=cutoff,
        output=output,
        isotope_filter=args.isotope_filter,
    )
    print(
        json.dumps(
            {
                name: summary(scores[name], zero_energy_events=zero_energy_events)
                for name in ("physical", "total")
            },
            indent=2,
        )
    )
    print(f"Wrote plots and event scores to {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
