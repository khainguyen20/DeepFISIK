"""Numbered kinetic fields use oligomer size as the index."""

DIMER_FIELDS = ("AP2", "DR2")
INTERACTION_FIELDS = {
    "dimer": DIMER_FIELDS,
    "trimer": ("AP2", "AP3", "DR2", "DR3"),
    "tetramer": ("AP2", "AP3", "AP4", "DR2", "DR3", "DR4"),
}
DIMER_TARGETS = DIMER_FIELDS + ("RD", "LF")
DIMER_ALIASES = {"AP2": ("AP1", "AP"), "DR2": ("DR1", "DR")}


def dimer_target_value(graph, name):
    for field in (name,) + DIMER_ALIASES.get(name, ()):
        value = getattr(graph, field, None)
        if value is not None:
            return value
    return None


def canonical_dimer_metadata(metadata):
    """Translate a complete pair of older dimer field names in the same order."""
    result = dict(metadata)
    order = result.get("target_order")
    if isinstance(order, (tuple, list)) and tuple(order) == ("AP1", "DR1", "RD", "LF"):
        result["target_order"] = list(DIMER_TARGETS)
        if result.get("target_encoding") == "AP1x50_DR1x20dt_RD_LFx20_v1":
            result["target_encoding"] = "AP2x50_DR2x20dt_RD_LFx20_v1"
    return result
