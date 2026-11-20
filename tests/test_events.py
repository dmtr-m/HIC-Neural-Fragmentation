import numpy as np
import polars as pl
import pytest

from dataset.preprocess import load_events, split_events

N = 50_000


@pytest.fixture
def events_df():
    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {
            # Gaps in the numbering, like the real files after dropping events
            "fEventNr": np.arange(1, 2 * N, 2, dtype=np.int32),
            "fB": rng.uniform(0, 14, N),
        }
    )


def keys(df):
    return set(df["fEventNr"].to_list())


def test_split_is_disjoint_and_complete(events_df):
    splits = split_events(events_df, {"train": 0.7, "val": 0.1, "test": 0.2})
    all_keys = [keys(df) for df in splits.values()]
    assert sum(len(k) for k in all_keys) == events_df.height
    assert set.union(*all_keys) == keys(events_df)
    assert all(
        a.isdisjoint(b) for i, a in enumerate(all_keys) for b in all_keys[i + 1 :]
    )


def test_split_fractions_are_approximately_respected(events_df):
    splits = split_events(events_df, {"train": 0.8, "test": 0.2})
    assert len(splits["train"]) / events_df.height == pytest.approx(0.8, abs=0.01)


def test_split_is_deterministic_and_seed_dependent(events_df):
    a = split_events(events_df, seed=1)
    b = split_events(events_df, seed=1)
    c = split_events(events_df, seed=2)
    assert keys(a["train"]) == keys(b["train"])
    assert keys(a["train"]) != keys(c["train"])


def test_salt_changes_assignment(events_df):
    a = split_events(events_df, salt="file_1")
    b = split_events(events_df, salt="file_2")
    assert keys(a["train"]) != keys(b["train"])


def test_filter_and_split_commute(events_df):
    cut = events_df.filter(pl.col("fB").is_between(0, 5, closed="left"))
    split_after_cut = split_events(cut)
    cut_after_split = {
        name: df.filter(pl.col("fB").is_between(0, 5, closed="left"))
        for name, df in split_events(events_df).items()
    }
    for name in split_after_cut:
        assert keys(split_after_cut[name]) == keys(cut_after_split[name])


def test_paired_files_are_split_identically(events_df):
    """The fragmented file shares fEventNr with the UrQMD one."""
    paired = events_df.with_columns(pl.col("fB") + 1e-3)
    assert keys(split_events(events_df)["test"]) == keys(split_events(paired)["test"])


def test_split_does_not_depend_on_row_order(events_df):
    shuffled = events_df.sample(fraction=1.0, shuffle=True, seed=3)
    assert keys(split_events(events_df)["test"]) == keys(split_events(shuffled)["test"])


def test_split_is_independent_of_event_number_trend():
    """A key correlated with the observable must not give different distributions."""
    n = 40_000
    df = pl.DataFrame({"fEventNr": np.arange(n), "fB": np.linspace(0, 14, n)})
    splits = split_events(df)
    # If the split followed fEventNr order, mean fB would differ strongly.
    assert splits["train"]["fB"].mean() == pytest.approx(
        splits["test"]["fB"].mean(), abs=0.2
    )


def test_hash_buckets_are_stable():
    """Fails if a Polars upgrade silently changes the hash, reshuffling every split."""
    df = pl.DataFrame({"fEventNr": [0, 1, 2, 3, 4, 5]}, schema={"fEventNr": pl.Int64})
    buckets = df.select((pl.col("fEventNr").hash(seed=0) % 10_000).alias("b"))[
        "b"
    ].to_list()
    assert buckets == [4395, 9424, 1433, 8670, 4839, 8663]


def test_invalid_fractions_raise(events_df):
    with pytest.raises(ValueError):
        split_events(events_df, {"train": 0.8, "test": 0.3})


def test_non_unique_key_raises():
    df = pl.DataFrame({"fEventNr": [1, 1, 2]})
    with pytest.raises(ValueError):
        split_events(df)


def test_load_events_applies_half_open_limits(tmp_path):
    path = tmp_path / "events.parquet"
    pl.DataFrame({"fEventNr": [1, 2, 3, 4], "fB": [0.0, 1.0, 5.0, 3.0]}).write_parquet(
        path
    )
    assert load_events(str(path), {"fB": (0, 5)})["fEventNr"].to_list() == [1, 2, 4]
    assert load_events(str(path))["fEventNr"].to_list() == [1, 2, 3, 4]
