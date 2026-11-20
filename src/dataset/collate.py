from typing import Dict, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

# Item keys holding one row per particle; they are padded to the longest event.
# Every other key holds one tensor per event and is stacked.
PER_PARTICLE_KEYS = ("particles",)


def collate_events(items: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Batch `EventsDataset` items whose particle counts differ.

    Returns a dict with
      "event":     (B, F_e), the stacked event-level scalars;
      "particles": (B, N_max, F_p), zero-padded after each event's last particle;
      "mask":      (B, N_max) bool, True for real particles, False for padding;
      "lengths":   (B,) number of real particles per event.

    The zero padding is only a placeholder: `mask` is the source of truth, and
    anything other than a plain sum over particles (means, softmax, min/max,
    attention) has to respect it. A zero row is otherwise indistinguishable
    from a real particle, e.g. a neutron at rest with zero charge.
    """
    batch = {}
    for key in items[0]:
        tensors = [item[key] for item in items]
        if key in PER_PARTICLE_KEYS:
            batch[key] = pad_sequence(tensors, batch_first=True)
        else:
            batch[key] = torch.stack(tensors)

    lengths = torch.tensor([item["particles"].shape[0] for item in items])
    positions = torch.arange(batch["particles"].shape[1])
    batch["lengths"] = lengths
    batch["mask"] = positions[None, :] < lengths[:, None]
    return batch
