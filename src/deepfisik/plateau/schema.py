"""Plateau checkpoints encode LF at 20x. Keep the standard 10x workflow separate."""
import torch

from deepfisik.data.regression_schema import RegressionSpec
from deepfisik.inference.regression import GraphTransform as BaseTransform
from deepfisik.models.regression import RegressionGNN
from deepfisik.training.settings import finetune_setup as setup


class PlateauSpec(RegressionSpec):
    lf_scale = 20

    def __post_init__(self):
        if self.state != "dimer" or self.with_dc:
            raise ValueError("Plateau requires a dimer model with four outputs")

    def validate_checkpoint(self, checkpoint):
        # Early Plateau checkpoints had a transform and four heads but no encoding tag.
        heads = {key.split("module.", 1)[-1] for key in checkpoint.get("model_state_dict", {})
                 if key.endswith(("Out.weight", "Out.bias"))}
        if heads != {head + "." + part for head in self.head_names for part in ("weight", "bias")}:
            raise ValueError("Expected the four Plateau regression heads")
        for record in (checkpoint, checkpoint.get("run_metadata", {})):
            order = tuple(record.get("target_order", self.targets))
            legacy = ("AP1", "DR1", "RD", "LF")
            encoding = self.encoding
            if order == legacy:
                encoding = encoding.replace("AP2x50_DR2x20dt", "AP1x50_DR1x20dt")
            if (order not in (self.targets, legacy)
                    or record.get("model_variant", self.variant) != self.variant
                    or record.get("target_encoding", encoding) != encoding):
                raise ValueError("Incompatible checkpoint for four-output Plateau regression with LF x20")


SPEC = PlateauSpec()
TARGETS = SPEC.targets
N_TARGETS = len(TARGETS)
TARGET_ENCODING = SPEC.encoding
MODEL_VARIANT = SPEC.variant


class GraphTransform(BaseTransform):
    def __init__(self):
        super().__init__(SPEC)

    def __call__(self, original):
        label = getattr(original, "oligoLabel", None)
        if ((label is not None and (torch.as_tensor(label) != 1).any()) or
                any(getattr(original, key, None) is not None for key in ("AP3", "DR3", "AP4", "DR4"))):
            raise ValueError("Dimer regression requires dimer simulation labels")
        for prefix in ("AP", "DR"):
            if all(getattr(original, prefix + suffix, None) is not None for suffix in ("1", "2")):
                raise ValueError("Ambiguous dimer labels")
        return super().__call__(original)


def plateau_model(model_params):
    return RegressionGNN(model_params, SPEC)


def finetune_setup(checkpoint, requested_time_step, transform_config, batch_size):
    return setup(checkpoint, requested_time_step, transform_config, batch_size, SPEC)
