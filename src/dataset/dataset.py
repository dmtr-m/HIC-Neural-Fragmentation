from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import polars as pl
import torch
from preprocess import Condition, load_events, parse_condition, split_events


def torch_condition(values: torch.Tensor, condition: Condition) -> torch.Tensor:
    """Boolean mask of the entries of `values` that satisfy `condition`."""
    members, low, high = parse_condition(condition)

    if members is not None:
        return torch.isin(values, torch.tensor(members, dtype=values.dtype))

    mask = torch.ones_like(values, dtype=torch.bool)
    if low is not None:
        mask &= values >= low
    if high is not None:
        mask &= values < high
    return mask


def preprocess_event(
    row: Mapping[str, Sequence],
    particle_columns: Sequence[str],
    particle_wise_limits: Mapping[str, Condition],
) -> torch.Tensor:
    """Apply particle-wise cuts to one event and stack the kept particles.

    Only the particle lists of `row` are read; event-level scalars are not
    touched here. Cuts are evaluated in the native dtype of each column (so
    that e.g. nuclear PDG codes stay exact) and only the output is cast.

    Returns a float32 tensor of shape (n_kept_particles, len(particle_columns)).
    """
    needed = dict.fromkeys([*particle_columns, *particle_wise_limits])
    columns = {name: torch.from_numpy(np.asarray(row[name])) for name in needed}

    mask = torch.ones(len(columns[particle_columns[0]]), dtype=torch.bool)
    for name, condition in particle_wise_limits.items():
        mask &= torch_condition(columns[name], condition)

    return torch.stack(
        [columns[name][mask].to(torch.float32) for name in particle_columns], dim=1
    )


class EventsDataset(torch.utils.data.Dataset):
    """Events of one split.

    An item is a dict with
      "event":     (len(event_columns),) float32 tensor of event-level scalars,
                   where "fNpa", if requested, is the number of particles kept
                   after the particle-wise cuts;
      "particles": (n_kept, len(particle_columns)) float32 tensor.
    The number of particles varies between events, so batching needs a collate
    function. Particle columns are given by their full names, e.g. "fParticles.fPz".
    """

    def __init__(
        self,
        events_df: pl.DataFrame,
        shuffle: bool = False,
        shuffle_seed: int = 42,
        particle_wise_limits: Optional[Dict[str, Condition]] = None,
        particle_columns: Optional[List[str]] = None,
        event_columns: Optional[List[str]] = None,
        preload: bool = False,
    ) -> None:
        super().__init__()

        self.particle_wise_limits = dict(particle_wise_limits or {})
        self.particle_columns = list(particle_columns or [])
        self.event_columns = list(event_columns or [])

        self._validate(events_df)

        if shuffle:
            events_df = events_df.sample(fraction=1.0, shuffle=True, seed=shuffle_seed)

        # Keep only what is needed: the raw frame holds many unused list columns
        needed = dict.fromkeys(
            [*self.event_columns, *self.particle_columns, *self.particle_wise_limits]
        )
        self.events_df = events_df.select(list(needed))

        self._length = self.events_df.height
        self._npa_index = (
            self.event_columns.index("fNpa") if "fNpa" in self.event_columns else None
        )

        self._items = None
        if preload:
            self._items = [
                self._process(row) for row in self.events_df.iter_rows(named=True)
            ]
            self.events_df = None  # the processed tensors replace the raw frame

    def _validate(self, events_df: pl.DataFrame) -> None:
        if not self.particle_columns:
            raise ValueError("particle_columns must not be empty")

        particle_names = [*self.particle_columns, *self.particle_wise_limits]
        missing = [
            name
            for name in [*self.event_columns, *particle_names]
            if name not in events_df.columns
        ]
        if missing:
            raise KeyError(f"Columns not found in the events: {missing}")

        not_lists = [
            n for n in particle_names if not isinstance(events_df.schema[n], pl.List)
        ]
        if not_lists:
            raise ValueError(f"Particle columns must hold lists per event: {not_lists}")
        lists = [
            n for n in self.event_columns if isinstance(events_df.schema[n], pl.List)
        ]
        if lists:
            raise ValueError(f"Event columns must be scalars: {lists}")

    def _process(self, row: Mapping) -> Dict[str, torch.Tensor]:
        particles = preprocess_event(
            row, self.particle_columns, self.particle_wise_limits
        )

        event = torch.tensor(
            [row[name] for name in self.event_columns], dtype=torch.float32
        )
        if self._npa_index is not None:
            event[self._npa_index] = particles.shape[0]

        return {"event": event, "particles": particles}

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index) -> Dict[str, torch.Tensor]:
        if self._items is not None:
            return self._items[index]
        assert self.events_df is not None  # only dropped together with preloading
        return self._process(self.events_df.row(index, named=True))


if __name__ == "__main__":
    path = "data/urqmd_parquet/xecs_hse.parquet"

    events_df = load_events(path, event_wise_limits={"fB": (0, 5)})
    splits = split_events(
        events_df, {"train": 0.8, "test": 0.2}, seed=0, salt="xecs_hse"
    )
    datasets = {
        name: EventsDataset(
            df,
            particle_wise_limits={
                "fParticles.fPdg": {2212, 2112},
                "fParticles.fPz": (0, None),
            },
            particle_columns=[
                "fParticles.fPx",
                "fParticles.fPy",
                "fParticles.fPz",
                "fParticles.fE",
            ],
            event_columns=["fB", "fPhi", "fNpa"],
        )
        for name, df in splits.items()
    }

    for name, dataset in datasets.items():
        item = dataset[0]
        print(name, len(dataset), item["event"], item["particles"].shape)
