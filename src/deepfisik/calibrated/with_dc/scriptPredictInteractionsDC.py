"""Train, fine-tune, calibrate, predict or explain the FIVE-output dimer model.

Outputs: AP2, DR2, RD, LF, DC. Fine-tuning starts from a compatible DC checkpoint.
See docs/calibrated-workflows.md for commands and output descriptions.
"""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from deepfisik.calibrated.with_dc.regressionDiagnostics import RegressionDiagnostics, make_splits, validate_splits, regression_metrics, TARGETS
from deepfisik.calibrated.common.regressionDatasetFiles import graph_reader_class, dataset_sample_ids, dataset_file_manifest, check_file_manifest
from deepfisik.calibrated.with_dc.regressionWorkflow import (GraphTransform, extract_predictions, feature_means,
                                diagnostic_metadata, prediction_frame,
                                integrated_gradients, checkpoint_digest,
                                physical_targets, validate_checkpoint_schema)
from deepfisik.calibrated.with_dc.regressionTargets import MODEL_VARIANT, TARGET_ENCODING
from deepfisik.calibrated.with_dc.regressionTrainingConfig import (finetune_setup, check_finetune_features,
                                      check_finetune_data_root, training_settings,
                                      validate_training_options)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def make_loader(dataset, indices, args, shuffle=False):
    return DataLoader(Subset(dataset, indices), batch_size=args.batch_size,
                      shuffle=shuffle, num_workers=args.num_workers,
                      generator=torch.Generator().manual_seed(args.seed))


def make_dataset(args, transform):
    for path in args.code_dir:
        # Local revised modules take precedence over old versions elsewhere.
        sys.path.append(str(Path(path).resolve()))
    try:
        cls = graph_reader_class(args.dataset_module, args.dataset_class)
    except (ImportError, AttributeError) as exc:
        raise ImportError(f"Cannot load graph reader {args.dataset_module}.{args.dataset_class}: {exc}") from exc
    kwargs = {"transform": transform}
    if args.test_files:
        kwargs["test"] = True
    return cls(str(Path(args.data_root).resolve()), **kwargs)


def groups_from_csv(path, n):
    if not path:
        return [str(i) for i in range(n)]
    frame = pd.read_csv(path, dtype={"group_id": str}, keep_default_na=False)
    if set(("dataset_index", "group_id")) - set(frame.columns):
        raise ValueError("Group CSV requires dataset_index,group_id columns")
    frame = frame.sort_values("dataset_index")
    if frame.dataset_index.tolist() != list(range(n)) or (frame.group_id == "").any():
        raise ValueError("Group CSV must cover each dataset index exactly once, with nonempty group IDs")
    return frame.group_id.tolist()


def feature_names(args, sample, transform):
    original_edge_dim = sample.edge_attr.shape[1]
    if args.feature_schema:
        schema = json.loads(Path(args.feature_schema).read_text())
    else:
        schema = {"node": [f"node_{i}" for i in range(3)],
                  "edge": [f"edge_{i}" for i in range(original_edge_dim)]}
    if len(schema["node"]) != 3 or len(schema["edge"]) != original_edge_dim:
        raise ValueError("Feature schema must name all three original node and all original edge columns")
    return {kind: [str(name) for name in schema[kind]] for kind in ("node", "edge")}


def fresh_folder(path):
    folder = Path(path)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"Choose a new/empty output directory: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def sample_ids(args, dataset, indices):
    return dataset_sample_ids(dataset, args.data_root, indices)


def save_predictions(folder, name, extracted, diagnostic, ids, diag_path):
    report = diagnostic.predict(extracted["embeddings"], extracted["predictions"])
    bounds = diagnostic.training_bounds if len(diagnostic.training_bounds) else None
    frame = prediction_frame(extracted, report, ids, bounds)
    frame["diagnostics_sha256"] = checkpoint_digest(diag_path)
    frame.to_csv(folder / f"{name}_predictions.csv", index=False)
    if "truth" in extracted:
        pd.DataFrame(regression_metrics(extracted["truth"], extracted["predictions"], report)).to_csv(
            folder / f"{name}_metrics.csv", index=False)
    return frame


def calibrate_and_test(args, dataset, splits, model, device, time_step, transform,
                       checkpoint_path, out):
    extracted = {}
    for name in ("train", "validation", "calibration", "test"):
        print(f"Extracting {name}: {len(splits[name])} graphs", flush=True)
        extracted[name] = extract_predictions(model, make_loader(dataset, splits[name], args),
                                               device, time_step, require_labels=True)
    ref, val, cal = (extracted[k] for k in ("train", "validation", "calibration"))
    diagnostic = RegressionDiagnostics(args.k, args.local_k, args.alpha, args.coverage).fit(
        ref["embeddings"], val["embeddings"], val["truth"], val["predictions"],
        cal["embeddings"], cal["truth"], cal["predictions"],
        reference_ids=sample_ids(args, dataset, splits["train"]),
        validation_ids=sample_ids(args, dataset, splits["validation"]),
        calibration_ids=sample_ids(args, dataset, splits["calibration"]),
        reference_y=ref["truth"],
        metadata=diagnostic_metadata(checkpoint_path, time_step, transform))
    diag_path = out / "regression_diagnostics.npz"
    diagnostic.save(diag_path)
    save_predictions(out, "test", extracted["test"], diagnostic,
                     sample_ids(args, dataset, splits["test"]), diag_path)
    write_json(out / "diagnostic_settings.json", dict(
        **diagnostic.config, calibration_n=len(cal["truth"]),
        target_order=list(TARGETS), model_variant=MODEL_VARIANT,
        nominal_coverage=1 - args.alpha,
        note="Coverage is marginal for exchangeable data, not conditional on OOD status. No OOD coverage claim."))


def train_command(args, device):
    validate_training_options(args.learning_rate, args.weight_decay, args.epochs,
                              args.patience, args.min_delta, args.lr_scheduler,
                              args.lr_patience, args.lr_factor, args.min_lr)
    transform = GraphTransform()
    source_checkpoint = None
    source_meta = {}
    initial_model = None
    if args.command == "finetune":
        source_path = Path(args.checkpoint).resolve()
        source_digest = checkpoint_digest(source_path)
        source_checkpoint = torch.load(source_path, map_location="cpu", weights_only=True)
        params, args.time_step, source_meta = finetune_setup(
            source_checkpoint, args.time_step, transform.config(), args.batch_size)
        check_finetune_data_root(source_meta, args.data_root,
                                 checkpoint_digest(args.splits) if args.splits else None)
        print(f"Fine-tuning all five outputs from {source_path}; time_step={args.time_step:g}",
              flush=True)
    dataset = make_dataset(args, transform)
    groups = groups_from_csv(args.group_csv, len(dataset))
    if len(set(groups)) != len(groups):
        warnings.warn("Grouped splitting prevents overlap, but repeated calibration windows are correlated. "
                      "For standard conformal coverage, use one independent graph/movie per calibration sample.")
    if args.splits:
        manifest = json.loads(Path(args.splits).read_text())
        if manifest["dataset_length"] != len(dataset):
            raise ValueError("Dataset length differs from split manifest")
        if manifest["dataset_root"] != str(Path(args.data_root).resolve()):
            raise ValueError("Split manifest belongs to another dataset root")
        check_file_manifest(dataset, manifest)
        splits = manifest["splits"]
        if manifest["groups"] != groups:
            raise ValueError("Group assignments differ from split manifest")
        validate_splits(splits, len(dataset), groups)
    else:
        splits = make_splits(len(dataset), args.split_seed, groups, args.split_fractions)
    if args.k > len(splits["train"]) or args.local_k > len(splits["validation"]):
        raise ValueError("Lower --k/--local-k for a small dataset")
    sample = dataset[0]
    # Catch common missing-label errors before reserving a run directory.
    physical_targets(sample, "cpu")
    names = feature_names(args, sample, transform)
    if source_checkpoint is not None:
        check_finetune_features(params, sample.x.shape[1], sample.edge_attr.shape[1],
                                source_meta.get("feature_names"),
                                names if args.feature_schema else None)
        names = source_meta.get("feature_names") or names
        from deepfisik.calibrated.with_dc.newGNNModel import newGNN
        initial_model = newGNN(model_params=params)
        state = source_checkpoint["model_state_dict"]
        if state and all(key.startswith("module.") for key in state):
            state = {key[7:]: value for key, value in state.items()}
        initial_model.load_state_dict(state, strict=True)
        # No optimizer or scheduler state is loaded from the source checkpoint.
        del state, source_checkpoint
    else:
        params = {"node_model_embedding_size": [args.embedding_dim],
                  "edge_model_embedding_size": [args.embedding_dim],
                  "model_attention_head_dimension": [args.embedding_dim],
                  "model_attention_heads": [args.heads], "model_layers": [args.layers],
                  "model_attention_dropout_rate": [0.0], "model_layer_dropout_rate": [0.0],
                  "model_top_k_ratio": [1.0], "model_top_k_every_n": [10],
                  "model_edge_dim": [sample.edge_attr.shape[1]], "model_feature_size": [sample.x.shape[1]],
                  "model_batch_size": [args.batch_size], "model_laplacian": [10]}
    out = fresh_folder(args.out)
    write_json(out / "splits.json", dict(dataset_root=str(Path(args.data_root).resolve()),
                                         dataset_length=len(dataset), groups=groups, splits=splits,
                                         dataset_files=dataset_file_manifest(dataset),
                                         split_seed=args.split_seed))
    train_loader = make_loader(dataset, splits["train"], args, shuffle=True)
    val_loader = make_loader(dataset, splits["validation"], args)
    node_mean, edge_mean = feature_means(make_loader(dataset, splits["train"], args))
    write_json(out / "model_params.json", params)
    settings = training_settings(args)
    initialization = dict(mode="scratch")
    ancestor_roots = []
    if args.command == "finetune":
        initialization = dict(mode="finetune", checkpoint=str(source_path),
                              checkpoint_sha256=source_digest,
                              source_dataset_root=source_meta.get("dataset_root"))
        ancestor_roots = list(source_meta.get("ancestor_dataset_roots", []))
        if source_meta.get("dataset_root"):
            ancestor_roots.append(str(Path(source_meta["dataset_root"]).resolve()))
        ancestor_roots = sorted(set(ancestor_roots))
    write_json(out / "training_settings.json", dict(
        **settings, initialization=initialization, time_step=args.time_step,
        batch_size=args.batch_size, device=str(device), seed=args.seed,
        target_order=list(TARGETS), target_encoding=TARGET_ENCODING))
    metadata = dict(transform=transform.config(), feature_names=names,
                    model_variant=MODEL_VARIANT, target_order=list(TARGETS),
                    target_encoding=TARGET_ENCODING,
                    node_baseline=node_mean, edge_baseline=edge_mean, seed=args.seed,
                    dataset_root=str(Path(args.data_root).resolve()), dataset_length=len(dataset),
                    test_files=bool(args.test_files),
                    dataset_module=args.dataset_module, dataset_class=args.dataset_class,
                    splits_sha256=checkpoint_digest(out / "splits.json"),
                    initialization=initialization, training_settings=settings,
                    ancestor_dataset_roots=ancestor_roots)
    from deepfisik.calibrated.with_dc.newGNNModel import newGNN
    from deepfisik.calibrated.with_dc.trainInteractionsDimerComponent import train_testDimerComponent
    model, _ = train_testDimerComponent(
        device, train_loader, val_loader, newGNN, args.time_step, params, str(out), "regression_dc",
        learning_rate=args.learning_rate, e_patience=args.patience, min_acc=args.min_delta,
        n_epochs=args.epochs, weight_decay=args.weight_decay, run_metadata=metadata,
        initial_model=initial_model, lr_scheduler=args.lr_scheduler,
        lr_patience=args.lr_patience, lr_factor=args.lr_factor, min_lr=args.min_lr)
    calibrate_and_test(args, dataset, splits, model, device, args.time_step, transform,
                       out / "best_checkpoint.pt", out)
    print(f"Saved best model, calibration, held-out predictions and metrics to {out}")


def load_checkpoint(args, device):
    for path in args.code_dir:
        sys.path.append(str(Path(path).resolve()))
    from deepfisik.calibrated.with_dc.newGNNModel import newGNN
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if "model_state_dict" not in checkpoint:
        raise ValueError("Use a state_dict checkpoint, not a pickled full model")
    validate_checkpoint_schema(checkpoint)
    params = checkpoint["model_params"]
    time_step = checkpoint["time_step"]
    if args.time_step is not None:
        if time_step is not None and not np.isclose(time_step, args.time_step):
            raise ValueError("--time-step does not match checkpoint")
        time_step = args.time_step
    if time_step is None:
        raise ValueError("Provide the training --time-step for this checkpoint")
    meta = checkpoint.get("run_metadata", {})
    config = meta.get("transform", GraphTransform().config())
    transform = GraphTransform()
    if config != transform.config():
        raise ValueError("Unsupported checkpoint preprocessing version")
    model = newGNN(params).to(device)
    state = checkpoint["model_state_dict"]
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, float(time_step), transform, meta


def calibrate_command(args, device):
    model, time_step, transform, meta = load_checkpoint(args, device)
    dataset = make_dataset(args, transform)
    manifest = json.loads(Path(args.splits).read_text())
    if meta.get("splits_sha256") and meta["splits_sha256"] != checkpoint_digest(args.splits):
        raise ValueError("Use the exact original split manifest saved with this checkpoint")
    if manifest["dataset_root"] != str(Path(args.data_root).resolve()):
        raise ValueError("Split manifest belongs to another dataset")
    if manifest["dataset_length"] != len(dataset) or len(manifest["groups"]) != len(dataset):
        raise ValueError("Dataset size changed")
    check_file_manifest(dataset, manifest)
    validate_splits(manifest["splits"], len(dataset), manifest["groups"])
    if not meta.get("splits_sha256"):
        raise ValueError("Checkpoint has no original split manifest identity")
    out = fresh_folder(args.out)
    write_json(out / "splits.json", manifest)
    # Save training-only means alongside independently saved calibration outputs.
    means = feature_means(make_loader(dataset, manifest["splits"]["train"], args))
    write_json(out / "explanation_baselines.json", dict(node=means[0], edge=means[1]))
    calibrate_and_test(args, dataset, manifest["splits"], model, device, time_step,
                       transform, args.checkpoint, out)


def inference_command(args, device):
    model, time_step, transform, meta = load_checkpoint(args, device)
    dataset = make_dataset(args, transform)
    diagnostic = RegressionDiagnostics.load(args.diagnostics,
        expected_metadata=diagnostic_metadata(args.checkpoint, time_step, transform))
    indices = list(range(len(dataset)))
    ids = sample_ids(args, dataset, indices)
    fitted = set(diagnostic.reference_ids) | set(diagnostic.validation_ids) | set(diagnostic.calibration_ids)
    if fitted.intersection(ids):
        raise ValueError("Prediction data include fitting/calibration graphs. Select only independent files")
    extracted = extract_predictions(model, make_loader(dataset, indices, args), device,
                                     time_step, require_labels=args.labels)
    out = fresh_folder(args.out)
    frame = save_predictions(out, "input", extracted, diagnostic, ids, args.diagnostics)
    print(frame.latent_support.value_counts().to_string())
    print(f"Saved {len(frame)} predictions to {out}")


def explain_command(args, device):
    model, time_step, transform, meta = load_checkpoint(args, device)
    dataset = make_dataset(args, transform)
    if not 0 <= args.graph_index < len(dataset):
        raise ValueError("graph-index is outside dataset")
    if args.baselines:
        base = json.loads(Path(args.baselines).read_text())
        node_mean, edge_mean = base["node"], base["edge"]
    elif "node_baseline" in meta:
        node_mean, edge_mean = meta["node_baseline"], meta["edge_baseline"]
    else:
        raise ValueError("Supply --baselines explanation_baselines.json")
    attrs = integrated_gradients(model, dataset[args.graph_index], device, time_step,
                                  node_mean, edge_mean, args.steps)
    out = fresh_folder(args.out)
    np.savez_compressed(out / "attributions.npz", **attrs)
    names = meta.get("feature_names") or feature_names(args, dataset[args.graph_index], transform)
    rows = []
    for kind, key in (("node", "node_attributions"), ("edge", "edge_attributions")):
        for target_i, target in enumerate(TARGETS):
            for col, name in enumerate(names[kind]):
                values = attrs[key][target_i, :, col]
                rows.append(dict(parameter=target, feature_kind=kind, feature_column=col,
                                 feature_name=name, signed_sum=float(values.sum()),
                                 absolute_sum=float(np.abs(values).sum()),
                                 mean_absolute=float(np.abs(values).mean()) if len(values) else 0.0))
    pd.DataFrame(rows).to_csv(out / "feature_attributions.csv", index=False)
    pd.DataFrame({"parameter": TARGETS, "prediction": attrs["prediction"],
                  "baseline_prediction": attrs["baseline_prediction"],
                  "completeness_residual": attrs["completeness_residual"]}).to_csv(
                      out / "attribution_completeness.csv", index=False)
    write_json(out / "explanation_settings.json", dict(graph_index=args.graph_index,
        checkpoint_sha256=checkpoint_digest(args.checkpoint), steps=args.steps,
        node_baseline=node_mean, edge_baseline=edge_mean, transform=transform.config()))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "finetune", "calibrate", "predict", "explain"):
        p = sub.add_parser(command)
        p.add_argument("--data-root", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--code-dir", action="append", default=[])
        p.add_argument("--dataset-module", default="datasetInteractionsReadAll")
        p.add_argument("--dataset-class", default="SMI")
        p.add_argument("--test-files", action="store_true",
                       help="Read processed/data_test_<integer>.pt instead of data_<integer>.pt")
        p.add_argument("--device", default="auto")
        p.add_argument("--batch-size", type=int, default=200)
        p.add_argument("--num-workers", type=int, default=0)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--time-step", type=float, default=.1 if command == "train" else None)
        p.add_argument("--feature-schema")
        if command != "train":
            p.add_argument("--checkpoint", required=True)
        if command in ("train", "finetune", "calibrate"):
            p.add_argument("--splits", required=command == "calibrate")
            p.add_argument("--k", type=int, default=10)
            p.add_argument("--local-k", type=int, default=30)
            p.add_argument("--alpha", type=float, default=.1)
            p.add_argument("--coverage", choices=["marginal", "joint"], default="marginal",
                           help="Per-target coverage, or simultaneous coverage of all five targets")
        if command in ("train", "finetune"):
            p.add_argument("--group-csv")
            p.add_argument("--split-seed", type=int, default=50)
            p.add_argument("--split-fractions", type=float, nargs=4,
                           default=(.80, .05, .10, .05),
                           metavar=("TRAIN", "VALIDATION", "CALIBRATION", "TEST"),
                           help="Default: 0.80 0.05 0.10 0.05; ignored when --splits is supplied")
            if command == "train":
                p.add_argument("--layers", type=int, default=int(os.getenv("MODEL_LAYERS", 7)))
                p.add_argument("--embedding-dim", type=int, default=int(os.getenv("EMB_DIM", 96)))
                p.add_argument("--heads", type=int, default=6)
            p.add_argument("--epochs", type=int, default=100)
            p.add_argument("--patience", type=int, default=20 if command == "finetune" else 10)
            p.add_argument("--min-delta", type=float, default=0.)
            p.add_argument("--learning-rate", type=float, default=1e-5 if command == "finetune" else 1e-4)
            p.add_argument("--weight-decay", type=float, default=.001)
            p.add_argument("--lr-scheduler", choices=("step", "plateau", "none"),
                           default="plateau" if command == "finetune" else "step",
                           help="step: original 15-epoch decay; plateau: validation-loss decay")
            p.add_argument("--lr-patience", type=int, default=5,
                           help="Epoch patience for plateau scheduler")
            p.add_argument("--lr-factor", type=float, default=.5,
                           help="Learning-rate multiplier for plateau scheduler")
            p.add_argument("--min-lr", type=float, default=1e-7,
                           help="Minimum learning rate for plateau scheduler")
        if command == "predict":
            p.add_argument("--diagnostics", required=True)
            p.add_argument("--labels", action="store_true", help="Also evaluate known simulation labels")
        if command == "explain":
            p.add_argument("--graph-index", type=int, required=True)
            p.add_argument("--steps", type=int, default=64)
            p.add_argument("--baselines")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size must be positive and --num-workers nonnegative")
    if args.time_step is not None and (not np.isfinite(args.time_step) or args.time_step <= 0):
        parser.error("--time-step must be finite and positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    {"train": train_command, "finetune": train_command, "calibrate": calibrate_command,
     "predict": inference_command, "explain": explain_command}[args.command](args, device)


if __name__ == "__main__":
    main()
