"""Numbered kinetic fields in the repository's processed graph files."""

DIMER_FIELDS = ("AP2", "DR2")
INTERACTION_FIELDS = {
    "monomer": DIMER_FIELDS,
    "dimer": DIMER_FIELDS,
    "trimer": ("AP2", "AP3", "DR2", "DR3"),
    "tetramer": ("AP2", "AP3", "AP4", "DR2", "DR3", "DR4"),
}
DIMER_TARGETS = DIMER_FIELDS + ("RD", "LF")

# These are aliases for the single dimer interaction only.
DIMER_ALIASES = {"AP2": ("AP1", "AP"), "DR2": ("DR1", "DR")}
DC_ENCODING = "AP2x50_DR2x20dt_RD_LFx10_DC30sqrt2Ddt_v1"
_PREVIOUS_DC_ENCODING = "AP1x50_DR1x20dt_RD_LFx10_DC30sqrt2Ddt_v1"


def dimer_target_value(graph, name):
    for field in (name,) + DIMER_ALIASES.get(name, ()):
        value = getattr(graph, field, None)
        if value is not None:
            return value
    return None


def canonical_dimer_metadata(metadata):
    """Translate the exact former dimer target order, preserving every other check."""
    result = dict(metadata)
    order = result.get("target_order")
    if isinstance(order, (tuple, list)):
        old = ("AP1", "DR1", "RD", "LF")
        if tuple(order) in (old, old + ("DC",)):
            result["target_order"] = list(DIMER_FIELDS) + list(order[2:])
            if len(order) == 5 and result.get("target_encoding") == _PREVIOUS_DC_ENCODING:
                result["target_encoding"] = DC_ENCODING
    return result


def canonical_dimer_columns(frame, formats):
    """Read older dimer CSV columns into the repository naming scheme."""
    import numpy as np
    import pandas as pd

    for canonical, aliases in DIMER_ALIASES.items():
        for fmt in formats:
            new = fmt.format(canonical)
            for alias in aliases:
                old = fmt.format(alias)
                if old not in frame:
                    continue
                if new in frame:
                    if not np.allclose(pd.to_numeric(frame[old]), pd.to_numeric(frame[new]),
                                       equal_nan=True):
                        raise ValueError(f"Conflicting columns: {old}, {new}")
                    frame = frame.drop(columns=old)
                else:
                    frame = frame.rename(columns={old: new})
    return frame
