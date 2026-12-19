"""Keep run identity and classification across a Data Preference reread.

Changing Data Preference rereads the loaded HDF5 file from the other stream
(raw or instrument-corrected). Every run used to get a new random observation
ID, which orphaned the Sr and Pb calibration-standard selections keyed by it,
and sample types and Include settings reverted to the file's.

Runs are matched by ``(name, run_number)``. A run matches only when that pair
is unique in both reads. A matched run keeps its observation ID, sample type
and Include setting; an unmatched run keeps the file's. Manual cycle
exclusions, cycle windows, custom ratios and per-run uncertainty settings are
not carried over: the caller tells the operator they were reset.

The functions here change only the freshly loaded samples and the prepared
processing configuration, before the caller commits them, so a failed load
leaves the session untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Set, Tuple

from domain.models import Sample

_RunKey = Tuple[str, int]


@dataclass(frozen=True)
class _RunState:
    observation_id: str
    sample_type: str
    excluded: bool


def _run_key(sample: Sample) -> _RunKey:
    return (str(sample.name), int(sample.run_number))


def _unique_by_key(samples: Sequence[Sample]) -> Dict[_RunKey, Sample]:
    counts: Dict[_RunKey, int] = {}
    for sample in samples:
        counts[_run_key(sample)] = counts.get(_run_key(sample), 0) + 1
    return {_run_key(s): s for s in samples if counts[_run_key(s)] == 1}


def capture_session(samples: Sequence[Sample]) -> Dict[_RunKey, _RunState]:
    """Identity, type and Include setting of each uniquely named run."""
    return {
        key: _RunState(
            observation_id=str(sample.observation_id),
            sample_type=sample.sample_type,
            excluded=bool(sample.metadata.get("excluded", False)),
        )
        for key, sample in _unique_by_key(samples).items()
    }


def reuse_observation_ids(
    carry: Dict[_RunKey, _RunState], loaded: Sequence[Sample],
) -> Set[str]:
    """Give matched runs their previous observation ID; returns the matched IDs.

    Call before ``original_samples`` is copied, so the originals share the IDs
    exactly as on a normal load.
    """
    matched: Set[str] = set()
    for key, sample in _unique_by_key(loaded).items():
        previous = carry.get(key)
        if previous is not None:
            sample.observation_id = previous.observation_id
            matched.add(previous.observation_id)
    return matched


def restore_classification(
    carry: Dict[_RunKey, _RunState], loaded: Sequence[Sample],
) -> None:
    """Reapply the previous type and Include setting to each matched run.

    Call after ``original_samples`` is copied, so "Restore original" still
    means the file's values.
    """
    for key, sample in _unique_by_key(loaded).items():
        previous = carry.get(key)
        if previous is not None:
            sample.sample_type = previous.sample_type
            sample.metadata["excluded"] = previous.excluded


def reconcile_calibration_selection(config: Any, matched_ids: Set[str]) -> None:
    """Keep only calibration selections whose run is in the new read.

    Sr standards and every Pb per-run map (role, material, locator) are keyed
    by observation ID. An ID with no run would be rejected by the pipeline at
    Execute; removing it here keeps the configuration consistent. Changes
    ``config`` in place.
    """
    if getattr(config, "sr_calibration_standard_ids", None) is not None:
        config.sr_calibration_standard_ids = [
            i for i in config.sr_calibration_standard_ids if str(i) in matched_ids
        ]
    pb = getattr(config, "pb_standard_calibration", None)
    if pb is not None:
        for name in ("role_assignments", "material_assignments", "assignment_locators"):
            mapping = getattr(pb, name, None)
            if isinstance(mapping, dict):
                setattr(pb, name, {k: v for k, v in mapping.items() if str(k) in matched_ids})


def describe_reread(n_matched: int, n_loaded: int, data_preference_label: str) -> str:
    """One line for the operator after a reread."""
    unmatched = n_loaded - n_matched
    if n_matched == 0:
        return (
            f"Reread with {data_preference_label}. No run could be matched by name "
            "and run number, so every run uses the file's settings and calibration "
            "standards must be selected again."
        )
    text = (
        f"Reread with {data_preference_label}. Sample types, Include settings and "
        "calibration standards were kept. Manual cycle exclusions, cycle windows, "
        "custom ratios and per-sample uncertainty settings were reset."
    )
    if unmatched:
        text += (
            f" {unmatched} run{'s' if unmatched != 1 else ''} could not be matched "
            f"by name and run number and {'use' if unmatched != 1 else 'uses'} the "
            "file's settings."
        )
    return text
