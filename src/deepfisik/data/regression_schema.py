"""Target order, encoding and physical units for interaction regression."""

from dataclasses import dataclass
import math

from .interaction_labels import INTERACTION_FIELDS, canonical_dimer_metadata, dimer_target_value


@dataclass(frozen=True)
class RegressionSpec:
    state: str = "dimer"

    def __post_init__(self):
        if self.state not in INTERACTION_FIELDS:
            raise ValueError(f"Unknown regression state: {self.state}")

    @property
    def targets(self):
        return INTERACTION_FIELDS[self.state] + ("RD", "LF")

    @property
    def variant(self):
        # These identifiers are part of existing training checkpoints.
        return f"deepfisik_{self.state}_no_dc_v1"

    @property
    def lf_scale(self):
        # Preserve the encodings used in the respective training workflows.
        return 20 if self.state == "dimer" else 10

    @property
    def encoding(self):
        codes = {"RD": "RD", "LF": f"LFx{self.lf_scale}"}
        return "_".join(name + "x50" if name.startswith("AP") else
                        name + "x20dt" if name.startswith("DR") else codes[name]
                        for name in self.targets) + "_v1"

    @property
    def head_names(self):
        dimer = {"AP2": "AP", "DR2": "DR"} if self.state == "dimer" else {}
        return tuple(dimer.get(name, name) + "Out" for name in self.targets)

    def label(self, graph, name):
        if self.state == "dimer":
            return dimer_target_value(graph, name)
        return getattr(graph, name, None)

    def validate_checkpoint(self, checkpoint):
        """Check both the actual heads and any recorded units before loading weights."""
        state = checkpoint.get("model_state_dict", {})
        heads = {key.split("module.", 1)[-1] for key in state
                 if key.endswith(("Out.weight", "Out.bias"))}
        expected_heads = {head + "." + part for head in self.head_names
                          for part in ("weight", "bias")}
        if heads != expected_heads:
            raise ValueError(f"Expected a {self.state} checkpoint for {', '.join(self.targets)}. "
                             "Check --state and the checkpoint file.")
        schema = dict(target_order=list(self.targets), model_variant=self.variant,
                      target_encoding=self.encoding)
        records = [canonical_dimer_metadata(record) for record in
                   (checkpoint, checkpoint.get("run_metadata", {}))]
        # The initial four-head training runs predate explicit encoding tags.
        untagged = self.state == "dimer" and not any(
            key in record for record in records for key in schema)
        for key, expected in schema.items():
            found = [record[key] for record in records if key in record]
            if (not found and not untagged) or any(value != expected for value in found):
                raise ValueError(f"Incompatible {self.state} checkpoint: expected {key}={expected} "
                                 f"(LF x{self.lf_scale}).")


def convert_column(values, name, dt, decode=False, *, lf_scale=20):
    """Convert one tensor or array. dt is the observed interval in seconds."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("time_step must be finite and positive")
    if name.startswith("AP"):
        scale = 50
    elif name.startswith("DR"):
        scale = 20 * dt
    else:
        scale = {"RD": 1, "LF": lf_scale}[name]
    return values / scale if decode else values * scale
