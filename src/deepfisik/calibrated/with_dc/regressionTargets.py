"""Target order and checkpoint identity for the DC-enabled dimer model."""
from deepfisik.data.interaction_labels import DC_ENCODING, DIMER_TARGETS, canonical_dimer_metadata

TARGETS = DIMER_TARGETS + ("DC",)
N_TARGETS = len(TARGETS)
DC_SCALE = 30.0
MODEL_VARIANT = "deepfisik_dimer_with_dc_v1"
TARGET_ENCODING = DC_ENCODING


def validate_checkpoint_schema(checkpoint):
    schema = canonical_dimer_metadata(checkpoint)
    if (schema.get("model_variant") != MODEL_VARIANT
            or schema.get("target_order") != list(TARGETS)
            or schema.get("target_encoding") != TARGET_ENCODING):
        raise ValueError("Use a compatible five-output checkpoint from scriptPredictInteractionsDC.py "
                         "with the dimer target order and matching LF/DC scaling.")
