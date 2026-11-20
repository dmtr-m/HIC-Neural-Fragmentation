import polars as pl
import torch
from torch.utils.data import DataLoader

from dataset.collate import collate_events
from dataset.dataset import EventsDataset


def item(n_particles, n_features=2, start=1.0):
    values = start + torch.arange(n_particles * n_features, dtype=torch.float32)
    return {
        "event": torch.tensor([float(n_particles), 7.0]),
        "particles": values.reshape(n_particles, n_features),
    }


def test_padding_mask_and_lengths():
    batch = collate_events([item(2), item(3, start=10.0)])
    assert batch["event"].shape == (2, 2)
    assert batch["particles"].shape == (2, 3, 2)
    assert batch["lengths"].tolist() == [2, 3]
    assert batch["mask"].tolist() == [[True, True, False], [True, True, True]]


def test_real_particles_keep_their_order_and_padding_is_zero():
    first, second = item(2), item(3, start=10.0)
    batch = collate_events([first, second])
    assert torch.equal(batch["particles"][0, :2], first["particles"])
    assert torch.equal(batch["particles"][1], second["particles"])
    assert torch.equal(batch["particles"][0, 2], torch.zeros(2))


def test_mask_selects_exactly_the_real_particles():
    items = [item(2), item(0), item(3, start=10.0)]
    batch = collate_events(items)
    assert torch.equal(
        batch["particles"][batch["mask"]],
        torch.cat([it["particles"] for it in items]),
    )


def test_empty_events_are_fully_masked():
    batch = collate_events([item(0), item(2)])
    assert batch["mask"].tolist() == [[False, False], [True, True]]
    assert batch["lengths"].tolist() == [0, 2]


def test_batch_of_only_empty_events():
    batch = collate_events([item(0), item(0)])
    assert batch["particles"].shape == (2, 0, 2)
    assert batch["mask"].shape == (2, 0)


def test_dataloader_end_to_end_and_fnpa_matches_the_mask():
    pdg, px = "fParticles.fPdg", "fParticles.fPx"
    df = pl.DataFrame(
        {
            "fB": [1.0, 2.0, 3.0, 4.0],
            "fNpa": [3, 2, 0, 4],
            pdg: [[2212, 2112, 2212], [2112, 2212], [], [2212] * 4],
            px: [[1.0, 2.0, 3.0], [4.0, 5.0], [], [6.0, 7.0, 8.0, 9.0]],
        }
    )
    dataset = EventsDataset(
        df,
        particle_columns=[px],
        event_columns=["fB", "fNpa"],
        pdg_features=["charge", "baryon_number"],
        preload=True,
    )
    batch = next(iter(DataLoader(dataset, batch_size=4, collate_fn=collate_events)))

    assert batch["particles"].shape == (4, 4, 3)
    assert torch.equal(batch["event"][:, 1].long(), batch["mask"].sum(dim=1))
    assert batch["lengths"].tolist() == [3, 2, 0, 4]
