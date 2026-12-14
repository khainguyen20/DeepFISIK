"""Training/checkpoint compatibility checks that do not require PyTorch."""
from copy import deepcopy
import math
from pathlib import Path

from deepfisik.data.regression_schema import RegressionSpec


def validate_training_options(learning_rate, weight_decay, n_epochs, patience,
                              min_delta, scheduler, lr_patience, lr_factor, min_lr):
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning-rate must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight-decay must be finite and nonnegative")
    if n_epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be at least 1")
    if not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("min-delta must be finite and nonnegative")
    if scheduler not in ("step", "plateau", "none"):
        raise ValueError("lr-scheduler must be step, plateau, or none")
    if lr_patience < 0 or not math.isfinite(lr_factor) or not 0 < lr_factor < 1:
        raise ValueError("lr-patience must be nonnegative and lr-factor between 0 and 1")
    if not math.isfinite(min_lr) or min_lr < 0:
        raise ValueError("min-lr must be finite and nonnegative")
    if scheduler == "plateau" and min_lr > learning_rate:
        raise ValueError("min-lr must not exceed learning-rate")


def finetune_setup(checkpoint, requested_time_step, transform_config, batch_size, spec=RegressionSpec('dimer', True)):
    """Inherit architecture and output semantics; never reinterpret old weights."""
    spec.validate_checkpoint(checkpoint)
    if "model_state_dict" not in checkpoint or not checkpoint.get("model_params"):
        raise ValueError("Checkpoint must contain model_state_dict and model_params")
    meta = checkpoint.get("run_metadata", {})
    if not isinstance(meta, dict) or meta.get("transform") != transform_config:
        raise ValueError("Fine-tuning requires matching saved graph preprocessing metadata")
    time_step = checkpoint.get("time_step")
    if time_step is None or not math.isfinite(float(time_step)) or float(time_step) <= 0:
        raise ValueError("Checkpoint must specify a finite, positive time_step")
    time_step = float(time_step)
    if requested_time_step is not None:
        if (not math.isfinite(requested_time_step)
                or not math.isclose(time_step, requested_time_step, rel_tol=1e-7, abs_tol=1e-12)):
            raise ValueError("--time-step must match the source checkpoint for fine-tuning")
    params = deepcopy(checkpoint["model_params"])
    # Batch size changes memory use, not the learned architecture.
    params["model_batch_size"] = [batch_size]
    return params, time_step, deepcopy(meta)


def check_finetune_features(params, node_dim, edge_dim, source_names, requested_names=None):
    if (int(params["model_feature_size"][0]) != node_dim
            or int(params["model_edge_dim"][0]) != edge_dim):
        raise ValueError("New graphs have different node/edge feature counts from the checkpoint")
    if source_names is not None:
        if (len(source_names.get("node", [])) != node_dim
                or len(source_names.get("edge", [])) != edge_dim):
            raise ValueError("Saved feature names do not match the checkpoint dimensions")
        if requested_names is not None and source_names != requested_names:
            raise ValueError("Feature schema differs from the source checkpoint; column order must match")


def check_finetune_data_root(source_meta, data_root, supplied_splits_digest=None):
    """Do not reshuffle a previously fitted dataset into new test/calibration sets.

    Paths cannot identify copied or newly rendered versions of the same simulation.
    The caller must keep those simulation identities disjoint as well.
    """
    root = str(Path(data_root).resolve())
    previous_root = source_meta.get("dataset_root")
    previous_roots = source_meta.get("ancestor_dataset_roots", [])
    if previous_root and root == str(Path(previous_root).resolve()):
        saved_digest = source_meta.get("splits_sha256")
        if not saved_digest or supplied_splits_digest != saved_digest:
            raise ValueError("This is the source model's dataset. Supply its exact original --splits "
                             "manifest to preserve held-out membership, or select the newer dataset.")
    elif root in {str(Path(value).resolve()) for value in previous_roots}:
        raise ValueError("This dataset was used earlier in the checkpoint's training history. "
                         "Use independent newer simulations for this fine-tuning workflow.")


def training_settings(args):
    return dict(learning_rate=float(args.learning_rate), weight_decay=float(args.weight_decay),
                epochs=int(args.epochs), patience=int(args.patience), min_delta=float(args.min_delta),
                lr_scheduler=args.lr_scheduler, lr_patience=int(args.lr_patience),
                lr_factor=float(args.lr_factor), min_lr=float(args.min_lr),
                optimizer="Adam", amsgrad=True, optimizer_state="fresh",
                scheduler_state="fresh", trainable_layers="all",
                step_scheduler=dict(step_size=15, gamma=.4))
