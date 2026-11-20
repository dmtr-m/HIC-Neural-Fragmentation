"""Event-level loading, filtering and train/val/test splitting.

Kept free of torch so that it can be imported and tested on its own.
One row of the parquet files is one event.
"""
import hashlib
from typing import AbstractSet, Dict, List, Mapping, Optional, Tuple, Union

import polars as pl

# Resolution of the hash bucket: split fractions are rounded to 1 / N_BUCKETS.
N_BUCKETS = 10_000

DEFAULT_TRAIN_FRACTION = 0.8
DEFAULT_TEST_FRACTION = 0.2

# A cut on one column: a set of allowed values, e.g. {2212, 2112}, or a
# half-open interval (low, high) meaning low <= x < high, where None (or
# +-inf) leaves a side unbounded, e.g. (0, None) for x >= 0.
Condition = Union[AbstractSet, Tuple[Optional[float], Optional[float]]]


def parse_condition(
    condition: Condition,
) -> Tuple[Optional[List], Optional[float], Optional[float]]:
    """Return `(values, low, high)`: `values` is set for a set condition, else None."""
    if isinstance(condition, (set, frozenset)):
        return sorted(condition), None, None

    if isinstance(condition, tuple) and len(condition) == 2:
        low, high = condition
        if low is not None and high is not None and not low < high:
            raise ValueError(f"Empty interval {condition}: need low < high")
        return None, low, high

    raise TypeError(
        f"A condition must be a set of values or a (low, high) tuple, got {condition!r}"
    )


def polars_condition(key: str, condition: Condition) -> pl.Expr:
    """Boolean polars expression for a cut on column `key`."""
    values, low, high = parse_condition(condition)
    column = pl.col(key)

    if values is not None:
        return column.is_in(values)

    expression = pl.lit(True)
    if low is not None:
        expression = expression & (column >= low)
    if high is not None:
        expression = expression & (column < high)
    return expression


def load_events(
    path: str,
    event_wise_limits: Optional[Mapping[str, Condition]] = None,
) -> pl.DataFrame:
    """Read a parquet file of events and apply event-wise cuts.

    `event_wise_limits` maps a column name to a `Condition` (a set of allowed
    values, or a half-open `(low, high)` interval); an event is kept when every
    condition holds.
    """
    events_df = pl.read_parquet(path)

    if event_wise_limits:
        events_df = events_df.filter(
            polars_condition(key, condition)
            for key, condition in event_wise_limits.items()
        )

    return events_df


def _effective_seed(seed: int, salt: str) -> int:
    """Fold `seed` and `salt` into one unsigned 64-bit hash seed."""
    digest = hashlib.blake2b(f"{seed}:{salt}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def split_events(
    events_df: pl.DataFrame,
    fractions: Optional[Mapping[str, float]] = None,
    seed: int = 0,
    salt: str = "",
    key: str = "fEventNr",
) -> Dict[str, pl.DataFrame]:
    """Split events into named subsets by hashing an event identifier.

    The subset of an event depends only on its `key` value, `seed` and `salt`,
    so the assignment does not change when events are filtered or added, and
    two files with the same keys (e.g. the UrQMD file and its fragmented
    counterpart) are split identically.

    `key` must identify an event within one file, and `salt` should differ
    between files whose keys overlap (e.g. use the file name), otherwise
    events with the same number in different files always land together.

    The requested fractions are approximate: subset sizes fluctuate binomially.
    """
    if fractions is None:
        fractions = {"train": DEFAULT_TRAIN_FRACTION, "test": DEFAULT_TEST_FRACTION}
    if any(f < 0 for f in fractions.values()):
        raise ValueError("Split fractions must be non-negative")
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(
            f"Split fractions must sum to 1, got {sum(fractions.values())}"
        )
    if events_df[key].n_unique() != events_df.height:
        raise ValueError(f"Column '{key}' must be unique per event to split on it")

    bucket = pl.col(key).hash(seed=_effective_seed(seed, salt)) % N_BUCKETS

    splits, cumulative, low = {}, 0.0, 0
    for name, fraction in fractions.items():
        cumulative += fraction
        high = N_BUCKETS if cumulative >= 1.0 - 1e-9 else round(cumulative * N_BUCKETS)
        splits[name] = events_df.filter(bucket.is_between(low, high, closed="left"))
        low = high

    return splits
