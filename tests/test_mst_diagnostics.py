"""Regressions for reward sign reporting and independent sweep provenance."""

import importlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch


@pytest.fixture
def diagnostics(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments")
    )
    return (
        importlib.import_module("plot_mst_rewards"),
        importlib.import_module("plot_mst_threshold_heatmap"),
    )


def test_reward_sign_statistics_ignore_known_zero_noise_but_keep_small_binding(
    diagnostics,
):
    reference, _ = diagnostics
    values = np.array([2e-15, -2e-15, 0, 1e-18, -1e-18])
    original = values.copy()
    # The first three events are singletons or empty. The last two contain
    # multi-nucleon fragments, whose signs must survive regardless of scale.
    result = reference.summary(
        values, zero_energy_events=[True, True, True, False, False]
    )
    assert result["positive_fraction"] == 1 / 5
    raw = reference.summary(values)
    assert raw["positive_fraction"] == 2 / 5
    for name in raw.keys() - {"positive_fraction"}:
        assert result[name] == raw[name]
    np.testing.assert_array_equal(values, original)


def test_reward_sign_mask_must_match_events(diagnostics):
    reference, _ = diagnostics
    with pytest.raises(ValueError, match="must match values.shape"):
        reference.summary(np.array([0, 1]), zero_energy_events=[True])


def test_heatmap_records_current_provenance_separately_from_histogram(
    diagnostics, monkeypatch, tmp_path
):
    reference, heatmap = diagnostics
    histogram_output = tmp_path / "histogram"
    histogram_output.mkdir()
    output = tmp_path / "sweep"
    monkeypatch.setattr(reference, "ROOT", tmp_path)
    monkeypatch.setattr(reference, "OUTPUT", histogram_output)
    monkeypatch.setattr(heatmap, "OUTPUT", output)
    monkeypatch.setattr(heatmap, "THRESHOLDS", np.array([1.0, 2.0]))
    monkeypatch.setattr(heatmap, "plot_heatmap", lambda *args, **kwargs: None)
    monkeypatch.setattr("sys.argv", ["plot_mst_threshold_heatmap.py"])

    # A moving singleton and a stationary pn pair give a nonzero reward range.
    particles = torch.zeros(2, 2, 8, dtype=torch.float64)
    particles[..., 6] = 0.938
    particles[0, 0, 2] = 0.75
    particles[0, 0, 7] = 1
    particles[1, 1, 3] = 1
    particles[1, 0, 7] = 1
    batch = {
        "particles": particles,
        "mask": torch.tensor([[True, False], [True, True]]),
        "event": torch.tensor([[1, 0, 1], [2, 0, 2]], dtype=torch.float64),
    }
    monkeypatch.setattr(
        reference, "load_dataset", lambda: ([0, 1], {"min": 0, "max": 0})
    )
    monkeypatch.setattr(heatmap, "DataLoader", lambda *args, **kwargs: [batch])
    parents = reference.make_baseline(1.0)(particles, batch["mask"])
    saved_rewards = reference.make_reward_wrapper()(particles, parents, batch["mask"])
    pl.DataFrame(
        {"fEventNr": [1, 2], "total_reward_gev": saved_rewards.numpy()}
    ).write_csv(histogram_output / "event_rewards.csv")

    histogram_provenance = {
        "git_commit": "old-histogram-commit",
        "branch": "old-histogram-branch",
        "git_worktree_has_uncommitted_changes": False,
    }
    previous_report = {
        **histogram_provenance,
        "event_selection": {"event_count": 2},
        "particle_selection": {},
        "data": "fixture",
        "coefficient_status": "test coefficients",
        "mst": {"pair_rest_frame_cutoff_fm": 1.0, "time_convention": "frozen snapshot"},
    }
    (histogram_output / "report.json").write_text(json.dumps(previous_report))
    current_provenance = {
        "git_commit": "current-sweep-commit",
        "branch": "current-sweep-branch",
        "git_worktree_has_uncommitted_changes": True,
    }
    monkeypatch.setattr(reference, "git_provenance", lambda: current_provenance.copy())

    heatmap.main()

    report = json.loads((output / "report.json").read_text())
    for name, value in current_provenance.items():
        assert report[name] == value
    assert report["histogram_reference_provenance"] == histogram_provenance
    assert (
        report["reward_positive_fraction_policy"] == reference.POSITIVE_FRACTION_POLICY
    )
    assert all(report["checks"].values())
    rows = pl.read_csv(output / "event_rewards_by_threshold.csv")
    # Reference comparisons and output retain the original energies exactly.
    np.testing.assert_array_equal(
        rows.filter(pl.col("threshold_fm") == 1.0)["total_reward_gev"].to_numpy(),
        saved_rewards.numpy(),
    )


def test_filtered_sweep_checks_parent_counts_when_singleton_release_increases_outputs(
    diagnostics, monkeypatch, tmp_path
):
    reference, heatmap = diagnostics
    table = tmp_path / "isotopes.csv"
    table.write_text("N,Z,A\n0,1,1\n1,2,3\n2,2,4\n")
    monkeypatch.setattr(reference, "ISOTOPE_TABLE", table)
    monkeypatch.setattr(reference, "ROOT", tmp_path)
    histogram_base = tmp_path / "histogram"
    monkeypatch.setattr(reference, "OUTPUT", histogram_base)
    histogram_output = reference.filtered_output(histogram_base)
    histogram_output.mkdir()
    output_base = tmp_path / "sweep"
    monkeypatch.setattr(heatmap, "OUTPUT", output_base)
    monkeypatch.setattr(heatmap, "THRESHOLDS", np.array([1.0, 6.0]))
    monkeypatch.setattr(heatmap, "plot_heatmap", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "sys.argv", ["plot_mst_threshold_heatmap.py", "--isotope-filter"]
    )
    provenance = {
        "git_commit": "filtered-test-commit",
        "branch": "filtered-test-branch",
        "git_worktree_has_uncommitted_changes": True,
    }
    monkeypatch.setattr(reference, "git_provenance", lambda: provenance.copy())

    # Two He-3 parents merge into an N=2,Z=4 cluster. Its largest allowed
    # isotope is He-4, so releasing two protons increases outputs from 2 to 3.
    particles = torch.zeros(2, 6, 8, dtype=torch.float64)
    particles[..., 6] = 0.938
    particles[0, :, 3] = torch.tensor([0, 0.1, 0.2, 5, 5.1, 5.2])
    particles[0, :, 7] = torch.tensor([1, 1, 0, 1, 1, 0])
    mask = torch.tensor([[True] * 6, [False] * 6])
    batch = {
        "particles": particles,
        "mask": mask,
        "event": torch.tensor([[10, 0, 6], [20, 0, 0]], dtype=torch.float64),
    }
    monkeypatch.setattr(
        reference, "load_dataset", lambda: ([0, 1], {"min": 0, "max": 0})
    )
    monkeypatch.setattr(heatmap, "DataLoader", lambda *args, **kwargs: [batch])
    baseline = reference.make_baseline(1.0, isotope_filter=True)
    labels = baseline(particles, mask)
    saved_rewards = reference.make_reward_wrapper()(particles, labels, mask)
    pl.DataFrame(
        {"fEventNr": [10, 20], "total_reward_gev": saved_rewards.numpy()}
    ).write_csv(histogram_output / "event_rewards.csv")
    previous_report = {
        **provenance,
        "event_selection": {"event_count": 2},
        "particle_selection": {},
        "data": "fixture",
        "coefficient_status": "test coefficients",
        "mst": {"pair_rest_frame_cutoff_fm": 1.0, "time_convention": "frozen snapshot"},
        "isotope_filter": reference.filter_configuration(baseline.postprocessor),
    }
    (histogram_output / "report.json").write_text(json.dumps(previous_report))

    heatmap.main()

    output = reference.filtered_output(output_base)
    rows = pl.read_csv(output / "event_rewards_by_threshold.csv")
    nonempty = rows.filter(pl.col("fEventNr") == 10)
    assert nonempty["parent_fragment_count"].to_list() == [2, 1]
    assert nonempty["fragment_count"].to_list() == [2, 3]
    assert nonempty["retained_nucleon_count"].to_list() == [6, 4]
    assert nonempty["free_nucleon_count"].to_list() == [0, 2]
    assert nonempty["stable_nucleus_count"].to_list() == [2, 1]
    report = json.loads((output / "report.json").read_text())
    assert report["filtered_fragment_count_increase_steps"] == 1
    assert all(report["filter_checks"].values())
    assert report["checks"]["parent_fragment_counts_nonincreasing"]
