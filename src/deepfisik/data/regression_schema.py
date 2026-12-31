"""Output identity, physical units and checkpoint compatibility."""
from dataclasses import dataclass
import math

from .interaction_labels import INTERACTION_FIELDS, canonical_dimer_metadata, dimer_target_value


@dataclass(frozen=True)
class RegressionSpec:
    state: str = "dimer"
    with_dc: bool = False
    lf_scale = 10

    def __post_init__(self):
        if self.state not in ("dimer", "trimer", "tetramer"):
            raise ValueError(f"Unknown regression state: {self.state}")

    @property
    def targets(self):
        return INTERACTION_FIELDS[self.state] + ("RD", "LF") + (("DC",) if self.with_dc else ())

    @property
    def variant(self):
        suffix = "with_dc" if self.with_dc else "no_dc"
        return f"deepfisik_{self.state}_{suffix}_v1"

    @property
    def encoding(self):
        codes = {"RD": "RD", "LF": f"LFx{self.lf_scale}", "DC": "DC30sqrt2Ddt"}
        return "_".join(name + "x50" if name.startswith("AP") else
                        name + "x20dt" if name.startswith("DR") else codes[name]
                        for name in self.targets) + "_v1"

    @property
    def head_names(self):
        # Preserve the parameter names in calibrated dimer state dictionaries.
        historical = {"AP2": "AP", "DR2": "DR"} if self.state == "dimer" else {}
        return tuple(historical.get(name, name) + "Out" for name in self.targets)

    def label(self, graph, name):
        if self.state == "dimer":
            return dimer_target_value(graph, name)
        return getattr(graph, name, None)

    def validate_checkpoint(self, checkpoint):
        expected = {"target_order": list(self.targets), "model_variant": self.variant,
                    "target_encoding": self.encoding}
        outer = canonical_dimer_metadata(checkpoint)
        inner = canonical_dimer_metadata(checkpoint.get("run_metadata", {}))
        # Original calibrated four-head runs stored just the target order in run_metadata.
        historical = self == RegressionSpec() and "model_variant" not in outer and "model_variant" not in inner
        for key, value in expected.items():
            found = [source[key] for source in (outer, inner) if key in source]
            if historical and not found and key != "target_order":
                continue
            if not found or any(item != value for item in found):
                raise ValueError(f"Incompatible checkpoint for {self.variant}: expected {key}={value}")


def convert_column(values, name, dt, decode=False, *, lf_scale=10):
    """Convert a NumPy array or tensor column; kinetic rates use seconds per frame."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("time_step must be finite and positive")
    if name == "DC":
        if decode:
            return (values / 30) ** 2 / (2 * dt)
        if (values < 0).any():
            raise ValueError("DC must be nonnegative before square-root encoding")
        return 30 * (2 * dt * values) ** 0.5
    if name.startswith("AP"):
        scale = 50
    elif name.startswith("DR"):
        scale = 20 * dt
    else:
        scale = {"RD": 1, "LF": lf_scale}[name]
    return values / scale if decode else values * scale
