import numpy as np
import polars as pl
import pytest
import torch

from dataset.dataset import (
    EventsDataset,
    pdg_quantum_numbers,
    preprocess_event,
    torch_condition,
)
from dataset.preprocess import load_events, parse_condition, polars_condition

PDG = "fParticles.fPdg"
PZ = "fParticles.fPz"
PX = "fParticles.fPx"


@pytest.fixture
def events_df():
    return pl.DataFrame(
        {
            "fEventNr": [1, 2, 3],
            "fB": [1.0, 2.0, 3.0],
            "fNpa": [4, 3, 0],
            PDG: [[2212, 2112, 211, 2212], [2212, 2112, 2212], []],
            PZ: [[1.0, -1.0, 2.0, 0.0], [0.5, 0.5, -0.5], []],
            PX: [[10.0, 20.0, 30.0, 40.0], [50.0, 60.0, 70.0], []],
        },
        schema_overrides={PDG: pl.List(pl.Int32), "fNpa": pl.Int32},
    )


def make(events_df, **kwargs):
    defaults = dict(
        particle_wise_limits={PDG: {2212, 2112}, PZ: (0, None)},
        particle_columns=[PX, PZ],
        event_columns=["fB", "fNpa"],
    )
    return EventsDataset(events_df, **{**defaults, **kwargs})


# --- conditions ---------------------------------------------------------------


def test_set_condition():
    values = torch.tensor([2212, 2112, 211, 22])
    assert torch_condition(values, {2212, 2112}).tolist() == [True, True, False, False]


def test_interval_is_half_open_and_may_be_unbounded():
    values = torch.tensor([-1.0, 0.0, 1.0, 5.0])
    assert torch_condition(values, (0, 5)).tolist() == [False, True, True, False]
    assert torch_condition(values, (0, None)).tolist() == [False, True, True, True]
    assert torch_condition(values, (None, 1)).tolist() == [True, True, False, False]
    assert torch_condition(values, (0, float("inf"))).tolist() == [
        False,
        True,
        True,
        True,
    ]


def test_ambiguous_or_empty_conditions_are_rejected():
    with pytest.raises(TypeError):
        parse_condition([2212, 2112])  # a list could mean a set or an interval
    with pytest.raises(ValueError):
        parse_condition((5, 0))


def test_polars_and_torch_conditions_agree():
    values = [-1.0, 0.0, 1.0, 5.0]
    for condition in [(0, 5), (0, None), (None, 1), {0.0, 5.0}]:
        in_polars = (
            pl.DataFrame({"x": values})
            .select(polars_condition("x", condition))
            .to_series()
        )
        assert (
            in_polars.to_list()
            == torch_condition(torch.tensor(values), condition).tolist()
        )


def test_load_events_accepts_set_conditions(tmp_path):
    path = tmp_path / "events.parquet"
    pl.DataFrame({"fNes": [1, 2, 3], "fB": [0.0, 1.0, 2.0]}).write_parquet(path)
    kept = load_events(str(path), {"fNes": {1, 3}, "fB": (0, None)})
    assert kept["fNes"].to_list() == [1, 3]


# --- preprocess_event ---------------------------------------------------------


def test_preprocess_event_applies_all_cuts_and_keeps_column_order(events_df):
    row = events_df.row(0, named=True)
    particles = preprocess_event(row, [PZ, PX], {PDG: {2212, 2112}, PZ: (0, None)})
    # kept: (2212, pz=1), (2212, pz=0); dropped: pz<0 neutron, pion
    assert particles.tolist() == [[1.0, 10.0], [0.0, 40.0]]
    assert particles.dtype == torch.float32


def test_preprocess_event_cut_column_need_not_be_an_output_column(events_df):
    particles = preprocess_event(events_df.row(1, named=True), [PX], {PZ: (0, None)})
    assert particles.shape == (2, 1)


def test_preprocess_event_handles_empty_and_fully_cut_events(events_df):
    assert preprocess_event(events_df.row(2, named=True), [PX, PZ], {}).shape == (0, 2)
    assert preprocess_event(events_df.row(0, named=True), [PX], {PDG: {1}}).shape == (
        0,
        1,
    )


def test_cuts_use_native_dtype_so_nuclear_pdg_codes_stay_exact():
    # 1000010020 (deuteron) is not representable in float32; 1000010021 would collide
    row = {PDG: [1000010020, 1000010021], PX: [1.0, 2.0]}
    particles = preprocess_event(row, [PX], {PDG: {1000010020}})
    assert particles.tolist() == [[1.0]]


# --- EventsDataset ------------------------------------------------------------


def test_item_has_event_and_particle_properties(events_df):
    item = make(events_df)[0]
    assert set(item) == {"event", "particles"}
    assert item["particles"].shape == (2, 2)
    assert item["event"].dtype == torch.float32


def test_fnpa_is_replaced_by_the_number_of_kept_particles(events_df):
    dataset = make(events_df)
    assert dataset[0]["event"].tolist() == [1.0, 2.0]  # 4 particles in the file, 2 kept
    assert dataset[1]["event"].tolist() == [2.0, 2.0]
    assert dataset[2]["event"].tolist() == [3.0, 0.0]


def test_preload_gives_the_same_items_as_lazy_loading(events_df):
    lazy, eager = make(events_df), make(events_df, preload=True)
    assert len(lazy) == len(eager) == 3
    for i in range(len(lazy)):
        assert torch.equal(lazy[i]["particles"], eager[i]["particles"])
        assert torch.equal(lazy[i]["event"], eager[i]["event"])


def test_shuffle_is_reproducible_and_permutes_events(events_df):
    a = make(events_df, shuffle=True, shuffle_seed=1)
    b = make(events_df, shuffle=True, shuffle_seed=1)
    assert [a[i]["event"][0].item() for i in range(3)] == [
        b[i]["event"][0].item() for i in range(3)
    ]
    assert sorted(a[i]["event"][0].item() for i in range(3)) == [1.0, 2.0, 3.0]


def test_invalid_arguments_raise(events_df):
    with pytest.raises(KeyError):
        make(events_df, particle_columns=["fParticles.fNope"])
    with pytest.raises(ValueError):
        make(events_df, particle_columns=[])
    with pytest.raises(ValueError):
        make(events_df, particle_columns=["fB"])  # a scalar is not a particle column
    with pytest.raises(ValueError):
        make(events_df, event_columns=[PX])  # a list is not an event column


# --- PDG-derived features -----------------------------------------------------


def test_nucleon_charge_and_baryon_number_including_antinucleons():
    derived = pdg_quantum_numbers(torch.tensor([2212, 2112, -2212, -2112]))
    assert derived["charge"].tolist() == [1, 0, -1, 0]
    assert derived["baryon_number"].tolist() == [1, 1, -1, -1]


def test_non_nucleons_fail_loudly():
    with pytest.raises(ValueError, match="211"):
        pdg_quantum_numbers(torch.tensor([2212, 211]))


def test_preprocess_event_appends_pdg_features_after_particle_columns(events_df):
    limits = {PDG: {2212, 2112}, PZ: (0, None)}
    particles = preprocess_event(
        events_df.row(1, named=True), [PX], limits, ["charge", "baryon_number"]
    )
    # event 1 keeps a proton (px=50) and a neutron (px=60)
    assert particles.tolist() == [[50.0, 1.0, 1.0], [60.0, 0.0, 1.0]]


def test_pdg_features_follow_the_requested_order(events_df):
    limits = {PDG: {2212, 2112}}
    particles = preprocess_event(
        events_df.row(1, named=True), [PX], limits, ["baryon_number", "charge"]
    )
    assert particles[:, 1:].tolist() == [[1.0, 1.0], [1.0, 0.0], [1.0, 1.0]]


def test_dataset_items_include_pdg_features(events_df):
    # the PDG column is read for the features even if it is neither cut on nor output
    dataset = make(
        events_df,
        particle_wise_limits={PDG: {2212, 2112}, PZ: (0, None)},
        pdg_features=["charge", "baryon_number"],
    )
    assert dataset[0]["particles"].shape == (2, 4)
    assert dataset[2]["particles"].shape == (0, 4)  # fully empty events still work


def test_pdg_features_work_without_a_pdg_cut_on_pure_nucleon_data():
    df = pl.DataFrame({"fB": [1.0], PDG: [[2212, 2112]], PX: [[1.0, 2.0]]})
    dataset = EventsDataset(
        df, particle_columns=[PX], pdg_features=["charge"], event_columns=["fB"]
    )
    assert dataset[0]["particles"].tolist() == [[1.0, 1.0], [2.0, 0.0]]


def test_missing_pdg_cut_raises_when_pions_survive(events_df):
    dataset = make(
        events_df,
        particle_wise_limits={PZ: (0, None)},  # keeps the pion of event 0
        pdg_features=["charge"],
    )
    with pytest.raises(ValueError, match="211"):
        dataset[0]


def test_unknown_pdg_feature_raises(events_df):
    with pytest.raises(ValueError):
        make(events_df, pdg_features=["strangeness"])
