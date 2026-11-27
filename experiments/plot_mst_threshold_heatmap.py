"""Sweep a spatial or momentum MST cutoff and plot event-reward distributions.

Run with .venv/bin/python experiments/plot_mst_threshold_heatmap.py.
Add --without-weizsaecker for physical rewards alone, saved separately.
Add --momentum for the momentum-only baseline (0.025 to 0.700 GeV/c).
Add --isotope-filter to extract one allowed isotope from each MST parent.
Uses exactly the event selection and diagnostic coefficients of plot_mst_rewards.
The corresponding histogram CSV/report verify scores at its reference cutoff.
"""

import argparse
import json

import plot_mst_rewards as reference

# isort: split

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator
from torch.utils.data import DataLoader

from model.baselines import evaluate_baseline

THRESHOLDS = np.arange(1.0, 8.125, 0.25)
MOMENTUM_THRESHOLDS = np.arange(1, 29) * 0.025
OUTPUT = reference.ROOT / "experiments/results/mst_threshold_heatmap_fb_3_3p5"
MOMENTUM_OUTPUT = (
    reference.ROOT / "experiments/results/momentum_mst_threshold_heatmap_fb_3_3p5"
)
REWARD_BINS = 100


def plot_heatmap(
    rewards,
    counts,
    reward_edges,
    *,
    regularization_coefficient=reference.WEIGHT,
    thresholds=THRESHOLDS,
    momentum=False,
    isotope_filter=False,
    reference_cutoff=reference.CUTOFF,
    output=OUTPUT,
):
    physical_only = regularization_coefficient == 0
    # Thresholds are evaluated at the cell centers; no interpolation is applied.
    step = thresholds[1] - thresholds[0]
    threshold_edges = np.r_[thresholds - step / 2, thresholds[-1] + step / 2]
    unit = "GeV/c" if momentum else "fm"
    plt.rcParams.update({"font.size": 11, "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(11.5, 7.0))
    cmap = plt.get_cmap("viridis").with_extremes(bad="#F3F3F3")
    mesh = ax.pcolormesh(
        threshold_edges,
        reward_edges,
        np.ma.masked_equal(counts.T, 0),
        shading="flat",
        cmap=cmap,
        norm=LogNorm(vmin=1, vmax=counts.max()),
        rasterized=True,
    )
    median = ax.plot(
        thresholds,
        np.median(rewards, axis=1),
        color="white",
        linewidth=1.8,
        label="Median reward",
    )[0]
    median.set_path_effects(
        [
            path_effects.Stroke(linewidth=3.0, foreground="#333333"),
            path_effects.Normal(),
        ]
    )
    ax.axvline(
        reference_cutoff,
        color="#E27341",
        linestyle="--",
        linewidth=1.6,
        label=f"Histogram cutoff: {reference_cutoff:g} {unit}",
    )
    ax.set_xlabel(
        "MST pair-COM momentum-difference threshold |Δp*| [GeV/c]"
        if momentum
        else "MST pair-rest-frame distance threshold [fm]",
        labelpad=10,
    )
    ax.set_ylabel(
        "Physical event reward [GeV]"
        if physical_only
        else "Combined event reward [GeV]",
        labelpad=10,
    )
    if momentum:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
    else:
        ax.set_xticks(np.arange(1, 9))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        ncol=2,
        frameon=False,
        fontsize=10,
        borderaxespad=0,
    )
    bar = fig.colorbar(mesh, ax=ax, pad=0.025)
    bar.set_label("Events per reward bin (logarithmic color scale)", labelpad=12)
    bar.set_ticks(
        [tick for tick in (1, 3, 10, 30, 100, 300, 1000) if tick <= counts.max()]
    )
    bar.set_ticklabels(
        [str(tick) for tick in (1, 3, 10, 30, 100, 300, 1000) if tick <= counts.max()]
    )
    fig.suptitle(
        (
            f"{'Momentum' if momentum else 'Spatial'} MST + isotope filter · "
            + ("physical reward" if physical_only else "combined reward")
        )
        if isotope_filter
        else ("Momentum " if momentum else "")
        + (
            "MST threshold vs. physical reward (without Weizsäcker)"
            if physical_only
            else "MST threshold vs. reward distribution"
        ),
        fontsize=17,
        y=0.97,
    )
    fig.text(
        0.5,
        0.91,
        f"{rewards.shape[1]:,} identical events per column · {reference.B_MIN:g} ≤ fB < {reference.B_MAX:g} fm · diagnostic test coefficients",
        ha="center",
    )
    bin_mev = (reward_edges[1] - reward_edges[0]) * 1000
    formula = "R = −(T + V)" + (
        "" if physical_only else f" + {regularization_coefficient:g} B"
    )
    fig.text(
        0.5,
        0.035,
        f"{formula} · cutoff step {step:g} {unit} · reward bins {bin_mev:.2f} MeV · blank cells: no events",
        ha="center",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.1, right=0.92, bottom=0.15, top=0.85)
    fig.savefig(output / "threshold_reward_heatmap.png", dpi=180)
    fig.savefig(output / "threshold_reward_heatmap.svg")
    plt.close(fig)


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
    parser.add_argument(
        "--without-weizsaecker",
        action="store_true",
        help="Use R=-(T+V) with zero Weizsaecker weight; save a separate heatmap",
    )
    args = parser.parse_args()
    weight = 0.0 if args.without_weizsaecker else reference.WEIGHT
    thresholds = MOMENTUM_THRESHOLDS if args.momentum else THRESHOLDS
    base_output = MOMENTUM_OUTPUT if args.momentum else OUTPUT
    histogram_output = reference.MOMENTUM_OUTPUT if args.momentum else reference.OUTPUT
    if args.isotope_filter:
        base_output = reference.filtered_output(base_output)
        histogram_output = reference.filtered_output(histogram_output)
    threshold_key = "threshold_gev" if args.momentum else "threshold_fm"
    cutoff_key = (
        "pair_rest_frame_momentum_difference_cutoff_gev"
        if args.momentum
        else "pair_rest_frame_cutoff_fm"
    )
    previous_report = json.loads((histogram_output / "report.json").read_text())
    if ("isotope_filter" in previous_report) != args.isotope_filter:
        raise AssertionError("Histogram and sweep must use the same filtering mode")
    reference_cutoff = previous_report["mst"][cutoff_key]
    unit = "GeV/c" if args.momentum else "fm"
    output = (
        base_output.with_name(base_output.name + "_no_weizsaecker")
        if args.without_weizsaecker
        else base_output
    )
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    dataset, times = reference.load_dataset()
    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        collate_fn=reference.double_precision_batch,
    )
    wrapper = reference.make_reward_wrapper(regularization_coefficient=weight)
    rewards, fragments, parent_fragments = [], [], []
    event_metadata = None
    rows, statistics = [], []
    for cutoff in thresholds:
        baseline = reference.make_baseline(
            float(cutoff), momentum=args.momentum, isotope_filter=args.isotope_filter
        )
        if args.isotope_filter:
            if (
                reference.filter_configuration(baseline.postprocessor)
                != previous_report["isotope_filter"]
            ):
                raise AssertionError(
                    "Isotope table or filter settings differ from the histogram"
                )
        result = evaluate_baseline(
            loader,
            baseline,
            wrapper,
        )
        values = result.rewards.numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite rewards at threshold {cutoff:g} {unit}")
        if event_metadata is None:
            event_metadata = result.events
        else:
            torch.testing.assert_close(result.events, event_metadata, rtol=0, atol=0)
        rewards.append(values)
        fragments.append(result.fragment_counts.numpy())
        diagnostics = baseline.diagnostics() if args.isotope_filter else {}
        parent_fragments.append(
            diagnostics["parent_fragment_count"]
            if args.isotope_filter
            else result.fragment_counts.numpy()
        )
        stats = {
            threshold_key: float(cutoff),
            **reference.summary(
                values,
                zero_energy_events=(
                    result.fragment_counts.numpy() == result.particle_counts.numpy()
                ),
            ),
        }
        stats["mean_fragment_count"] = float(result.fragment_counts.double().mean())
        stats.update(
            {
                "mean_" + name: float(values.mean())
                for name, values in diagnostics.items()
            }
        )
        statistics.append(stats)
        rows.append(
            pl.DataFrame(
                {
                    threshold_key: np.full(len(dataset), cutoff),
                    "fEventNr": result.events[:, 0].long().numpy(),
                    "fB": result.events[:, 1].numpy(),
                    "particle_count": result.particle_counts.numpy(),
                    "fragment_count": result.fragment_counts.numpy(),
                    **diagnostics,
                    "total_reward_gev": values,
                }
            )
        )
        print(
            f"Cutoff {cutoff:.3f} {unit}: mean {values.mean()*1000:+7.2f}, median {np.median(values)*1000:+7.2f} MeV/event",
            flush=True,
        )

    rewards = np.stack(rewards)
    fragments = np.stack(fragments)
    # Radius increases only merge MST parents. Filtered output counts may
    # increase when a merged parent releases more nucleons as singletons.
    if (np.diff(np.stack(parent_fragments), axis=0) > 0).any():
        raise AssertionError("Parent counts increased with the MST cutoff")
    reward_edges = np.linspace(rewards.min(), rewards.max(), REWARD_BINS + 1)
    counts = np.stack(
        [np.histogram(values, bins=reward_edges)[0] for values in rewards]
    )
    np.testing.assert_array_equal(
        counts.sum(axis=1), np.full(len(thresholds), len(dataset))
    )

    old_scores = pl.read_csv(histogram_output / "event_rewards.csv")
    np.testing.assert_array_equal(
        event_metadata[:, 0].long().numpy(), old_scores["fEventNr"].to_numpy()
    )
    reference_index = int(
        np.flatnonzero(np.isclose(thresholds, reference_cutoff, rtol=0, atol=1e-12))[0]
    )
    reference_column = (
        "physical_reward_gev" if args.without_weizsaecker else "total_reward_gev"
    )
    np.testing.assert_allclose(
        rewards[reference_index],
        old_scores[reference_column].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
    )
    pl.concat(rows).write_csv(output / "event_rewards_by_threshold.csv")
    pl.DataFrame(statistics).write_csv(output / "threshold_statistics.csv")
    report = {
        "event_selection": previous_report["event_selection"],
        "particle_selection": previous_report["particle_selection"],
        "data": previous_report["data"],
        "nucleon_mass_gev": reference.MASS,
        "coefficients": reference.PARAMETERS,
        "regularization_coefficient": weight,
        "reward_formula": "R=-(T+V)" if weight == 0 else f"R=-(T+V)+{weight:g}*B",
        "coefficient_status": previous_report["coefficient_status"],
        "source_time_fm": times,
        "time_convention": previous_report["mst"]["time_convention"],
        "mst": previous_report["mst"],
        **(
            {
                "isotope_filter": previous_report["isotope_filter"],
                "filter_checks": reference.FILTER_CHECKS,
                "filtered_fragment_count_increase_steps": int(
                    (np.diff(fragments, axis=0) > 0).sum()
                ),
                "filtered_count_policy": "Only original MST parent counts are required to be nonincreasing; filtering may release extra singleton nucleons after a merge",
            }
            if args.isotope_filter
            else {}
        ),
        **reference.git_provenance(),
        "histogram_reference_provenance": {
            key: previous_report.get(key)
            for key in ("git_commit", "branch", "git_worktree_has_uncommitted_changes")
        },
        "reward_positive_fraction_policy": reference.POSITIVE_FRACTION_POLICY,
        "thresholds_gev" if args.momentum else "thresholds_fm": thresholds.tolist(),
        "reward_bin_edges_gev": reward_edges.tolist(),
        "heatmap_counts_threshold_by_reward_bin": counts.tolist(),
        "color": "Event count per common reward bin, logarithmic scale; zero counts masked",
        "statistics_gev": statistics,
        "checks": {
            "all_scores_finite": True,
            "same_events_at_every_threshold": True,
            "parent_fragment_counts_nonincreasing"
            if args.isotope_filter
            else "fragment_counts_nonincreasing": True,
            "every_column_contains_all_events": True,
            "histogram_cutoff_reproduces_previous_scores": True,
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_heatmap(
        rewards,
        counts,
        reward_edges,
        regularization_coefficient=weight,
        thresholds=thresholds,
        momentum=args.momentum,
        isotope_filter=args.isotope_filter,
        reference_cutoff=reference_cutoff,
        output=output,
    )
    print(f"Saved heatmap and scores to {output.relative_to(reference.ROOT)}")


if __name__ == "__main__":
    main()
