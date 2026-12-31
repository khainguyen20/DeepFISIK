"""Estimate interaction parameters for dimers, trimers or tetramers."""
import argparse
import json
import os
from pathlib import Path
import random
import warnings

import numpy as np
import pandas as pd
import torch
from deepfisik.parallel import graph_parallel as parallel
from deepfisik.parallel.recovery import Run
from deepfisik.parallel.graph_parallel import loader as make_loader

from deepfisik.data.splits import make_splits, validate_splits
from deepfisik.data.files import dataset_sample_ids, dataset_file_manifest, check_file_manifest
from deepfisik.diagnostics.regression import RegressionDiagnostics, prediction_frame, regression_metrics
from deepfisik.data.provenance import checkpoint_digest, graph_metadata, input_fingerprints, check_independent
from deepfisik.inference.regression import (
    extract_predictions, feature_means, diagnostic_metadata, integrated_gradients, physical_targets,
)
from deepfisik.commands.common import write_json, groups_from_csv, fresh_folder
from deepfisik.commands.common import add_checkpoint_options, resolve_prediction
from deepfisik.data.groups import regression_groups
from deepfisik.data.regression_schema import RegressionSpec
from deepfisik.data.processed import SMI
from deepfisik.inference.regression import GraphTransform
from deepfisik.models.regression import RegressionGNN
from deepfisik.training.settings import finetune_setup
from deepfisik.training.settings import (
    check_finetune_features, check_finetune_data_root, training_settings, validate_training_options,
)


def make_dataset(args, transform, metadata=None):
    root = Path(args.data_root).expanduser().resolve()
    metadata = metadata or {}
    settings = graph_metadata(root)
    if (settings is not None and metadata.get("graph_preprocessing") is not None
            and settings != metadata["graph_preprocessing"]):
        raise ValueError("Preprocessing mismatch. Check pixel size, radius and intensity scale.")
    if args.command == "predict" or (args.command == "finetune" and not args.splits):
        check_independent([root], metadata)
    info = root / "dataset.json"
    if info.is_file() and transform.include_labels:
        state = json.loads(info.read_text()).get("state")
        if state is None:
            raise ValueError(f"Missing targets. Prepare the labeled CSV with --state {args.state}.")
        if state != args.state:
            raise ValueError(f"Input graphs are labeled for {state}. Check --state {args.state}.")
    return SMI(root, test=args.test_files, transform=transform)


def feature_names(args, sample, transform):
    original_edge_dim = sample.edge_attr.shape[1]
    schema = graph_metadata(args.data_root) or {}
    if args.feature_schema:
        schema = json.loads(Path(args.feature_schema).read_text())
    elif "edge" in schema:
        schema["node"] = ["x_minmax", "y_minmax", "intensity_minmax"]
    else:
        schema = {"node": [f"node_{i}" for i in range(3)],
                  "edge": [f"edge_{i}" for i in range(original_edge_dim)]}
    if len(schema.get("node", [])) != 3 or len(schema.get("edge", [])) != original_edge_dim:
        raise ValueError("Feature schema must name all three original node and all original edge columns")
    return {kind: [str(name) for name in schema[kind]] for kind in ("node", "edge")}


def sample_ids(args, dataset, indices):
    return dataset_sample_ids(dataset, args.data_root, indices)


def save_predictions(folder, name, extracted, diagnostic, ids, diag_path):
    report = diagnostic.predict(extracted["embeddings"], extracted["predictions"])
    bounds = diagnostic.training_bounds if len(diagnostic.training_bounds) else None
    frame = prediction_frame(extracted, report, ids, bounds, diagnostic.targets)
    frame["diagnostics_sha256"] = checkpoint_digest(diag_path)
    frame.to_csv(folder / f"{name}_predictions.csv", index=False)
    if "truth" in extracted:
        pd.DataFrame(regression_metrics(extracted["truth"], extracted["predictions"], report, diagnostic.targets)).to_csv(
            folder / f"{name}_metrics.csv", index=False)
    return frame


def calibrate_and_test(args, dataset, splits, model, device, time_step, transform,
                       checkpoint_path, out):
    extracted = {}
    for name in ("train", "validation", "calibration", "test"):
        parallel.log(f"Extracting {name}: {len(splits[name])} graphs", flush=True)
        extracted[name] = parallel.extract(
            extract_predictions, model, make_loader(dataset, splits[name], args),
            device, args, time_step=time_step, require_labels=True)
    if not parallel.primary():
        return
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
        nominal_coverage=1 - args.alpha,
        note="Coverage is marginal for exchangeable data, not conditional on OOD status. No OOD coverage claim."))


def train_command(args, device):
    if args.accumulation_steps < 1:
        raise ValueError("--accumulation-steps must be positive")
    effective = args.batch_size * args.accumulation_steps
    if args.accumulation_steps > 1:
        parallel.log(f"Batch {args.batch_size} x {args.accumulation_steps} = {effective} graphs per update",
              flush=True)
    validate_training_options(args.learning_rate, args.weight_decay, args.epochs,
                              args.patience, args.min_delta, args.lr_scheduler,
                              args.lr_patience, args.lr_factor, args.min_lr)
    spec = RegressionSpec(args.state)
    transform = GraphTransform(spec)
    source_checkpoint = None
    source_meta = {}
    initial_model = None
    if args.command == "train" and (args.layers < 0 or args.heads < 1 or args.embedding_dim < 4
                                    or args.embedding_dim % args.heads):
        raise ValueError("Use nonnegative --layers and an --embedding-dim of at least 4 divisible by --heads")
    if args.command == "finetune":
        source_path = Path(args.checkpoint).resolve()
        source_digest = checkpoint_digest(source_path)
        source_checkpoint = torch.load(source_path, map_location="cpu", weights_only=True)
        params, args.time_step, source_meta = finetune_setup(
            source_checkpoint, args.time_step, transform.config(), args.batch_size, spec)
        check_finetune_data_root(source_meta, args.data_root,
                                 checkpoint_digest(args.splits) if args.splits else None)
        parallel.log(f"Fine-tuning all {len(spec.targets)} outputs from {source_path}; time_step={args.time_step:g}",
              flush=True)
    dataset = make_dataset(args, transform, source_meta)
    replay = None
    if hasattr(args, "replay_labels") and not hasattr(args, "replay_fraction"):
        raise ValueError("--replay-labels requires --replay-fraction")
    if hasattr(args, "replay_fraction"):
        if spec.state != "dimer":
            raise ValueError("Replay is available for dimer fine-tuning only")
        from deepfisik.data.replay import prepare_replay
        dataset, groups, splits, replay = prepare_replay(dataset, transform, args, source_meta)
        calibration_groups = [groups[i] for i in splits["calibration"]]
        if len(set(calibration_groups)) < len(calibration_groups):
            warnings.warn("Crops from each simulation stay together, but calibration crops are correlated. "
                          "Use one graph per simulation for independent calibration samples.")
        count = len(replay["source_indices"])
        parallel.log(f"Training with {len(splits['train']) - count} new and {count} original graphs. "
                     "All holdouts use new simulations.", flush=True)
    else:
        supplied = groups_from_csv(args.group_csv, len(dataset)) if args.group_csv else None
        groups = regression_groups(dataset, supplied)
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
    if not 1 <= args.k <= len(splits["train"]) or not 1 <= args.local_k <= len(splits["validation"]):
        raise ValueError(f"Choose --k from 1 to {len(splits['train'])} and --local-k from 1 to "
                         f"{len(splits['validation'])} for these splits.")
    sample = dataset[0]
    # Catch common missing-label errors before reserving a run directory.
    physical_targets(sample, "cpu", spec)
    names = feature_names(args, sample, transform)
    if source_checkpoint is not None:
        check_finetune_features(params, sample.x.shape[1], sample.edge_attr.shape[1],
                                source_meta.get("feature_names"),
                                names if args.feature_schema else None)
        names = source_meta.get("feature_names") or names
        initial_model = RegressionGNN(params, spec)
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
    manifest = dict(dataset_root=str(Path(args.data_root).resolve()),
                    dataset_length=len(dataset), groups=groups, splits=splits,
                    dataset_files=dataset_file_manifest(dataset), split_seed=args.split_seed)
    if replay is not None:
        manifest["replay"] = replay
    run = Run(args, fresh_folder, manifest)
    out = run.folder
    train_loader = make_loader(dataset, splits["train"], args, shuffle=True)
    val_loader = make_loader(dataset, splits["validation"], args)
    if run.state is not None:
        previous = run.state["metadata"]
        node_mean, edge_mean = previous["node_baseline"], previous["edge_baseline"]
        if names != previous["feature_names"] or transform.config() != previous["transform"]:
            raise ValueError("Cannot resume with changed features or preprocessing")
    else:
        parallel.log(f"Computing feature means from {len(splits['train'])} training graphs.", flush=True)
        node_mean, edge_mean = parallel.baselines(
            feature_means, make_loader(dataset, splits["train"], args), args)
    run.record("model_params.json", params)
    settings = training_settings(args)
    settings.update(world_size=parallel.size(), accumulation_steps=args.accumulation_steps, effective_batch_size=effective)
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
    run.record("training_settings.json", dict(
        **settings, initialization=initialization, time_step=args.time_step,
        batch_size=args.batch_size, device=str(device), seed=args.seed,
        kinetic_naming="oligomer_size", target_order=list(spec.targets), target_encoding=spec.encoding))
    inputs = input_fingerprints([args.data_root]).union(source_meta.get("training_inputs", []))
    metadata = dict(transform=transform.config(), feature_names=names,
                    graph_preprocessing=graph_metadata(args.data_root), training_inputs=sorted(inputs),
                    accumulation_steps=args.accumulation_steps, effective_batch_size=effective,
                    model_variant=spec.variant, kinetic_naming="oligomer_size", target_order=list(spec.targets),
                    target_encoding=spec.encoding,
                    node_baseline=node_mean, edge_baseline=edge_mean, seed=args.seed,
                    dataset_root=str(Path(args.data_root).resolve()), dataset_length=len(dataset),
                    test_files=bool(args.test_files),
                    dataset_module="deepfisik.data.processed", dataset_class="SMI",
                    splits_sha256=checkpoint_digest(out / "splits.json"),
                    initialization=initialization, training_settings=settings,
                    ancestor_dataset_roots=ancestor_roots)
    from deepfisik.training.regression import train_regression
    model, _ = train_regression(
        device, train_loader, val_loader, spec, args.time_step, params, out,
        learning_rate=args.learning_rate, e_patience=args.patience, min_acc=args.min_delta,
        accumulation_steps=args.accumulation_steps,
        n_epochs=args.epochs, weight_decay=args.weight_decay, run_metadata=metadata,
        initial_model=initial_model, recovery_run=run, lr_scheduler=args.lr_scheduler,
        lr_patience=args.lr_patience, lr_factor=args.lr_factor, min_lr=args.min_lr)
    calibrate_and_test(args, dataset, splits, model, device, args.time_step, transform,
                       out / "best_checkpoint.pt", out)
    run.complete()
    parallel.log(f"Saved best model, calibration, held-out predictions and metrics to {out}")


def load_checkpoint(args, device):
    spec = RegressionSpec(args.state)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if "model_state_dict" not in checkpoint:
        raise ValueError("Use a state_dict checkpoint, not a pickled full model")
    params = checkpoint.get("model_params")
    if params is None:
        raise ValueError("Model parameters missing. Use the best_checkpoint.pt saved by training.")
    time_step = checkpoint.get("time_step", params.get("Time_Step", [None])[0])
    if args.time_step is not None:
        if time_step is not None and not np.isclose(time_step, args.time_step):
            raise ValueError("--time-step does not match checkpoint")
        time_step = args.time_step
    if time_step is None:
        raise ValueError("Provide the training --time-step for this checkpoint")
    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("The checkpoint needs a finite positive time step")
    meta = checkpoint.get("run_metadata", {})
    config = meta.get("transform", GraphTransform().config())
    transform = GraphTransform(spec, include_labels=(
        args.command in ("calibrate", "finetune") or (args.command == "predict" and args.labels)))
    if config != transform.config():
        raise ValueError("Unsupported checkpoint preprocessing version")
    spec.validate_checkpoint(checkpoint)
    model = RegressionGNN(params, spec).to(device)
    state = checkpoint["model_state_dict"]
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, float(time_step), transform, meta


def calibrate_command(args, device):
    model, time_step, transform, meta = load_checkpoint(args, device)
    dataset = make_dataset(args, transform, meta)
    manifest = json.loads(Path(args.splits).read_text())
    if meta.get("splits_sha256") and meta["splits_sha256"] != checkpoint_digest(args.splits):
        raise ValueError("Use the exact original split manifest saved with this checkpoint")
    if manifest["dataset_root"] != str(Path(args.data_root).resolve()):
        raise ValueError("Split manifest belongs to another dataset")
    if "replay" in manifest:
        from deepfisik.data.replay import restore_replay
        dataset = restore_replay(dataset, transform, manifest)
    if manifest["dataset_length"] != len(dataset) or len(manifest["groups"]) != len(dataset):
        raise ValueError("Dataset size changed")
    check_file_manifest(dataset, manifest)
    validate_splits(manifest["splits"], len(dataset), manifest["groups"])
    if not meta.get("splits_sha256"):
        warnings.warn("No split digest. Training membership cannot be verified automatically. "
                      "Calibration/test graphs must never have influenced training or model selection.")
    out = parallel.fresh(args.out, fresh_folder)
    parallel.write(write_json, out / "splits.json", manifest)
    # Legacy checkpoints have no baseline metadata. Save train-only means separately for explanations.
    means = parallel.baselines(
        feature_means, make_loader(dataset, manifest["splits"]["train"], args), args)
    parallel.write(write_json, out / "explanation_baselines.json", dict(node=means[0], edge=means[1]))
    calibrate_and_test(args, dataset, manifest["splits"], model, device, time_step,
                       transform, args.checkpoint, out)


def inference_command(args, device):
    model, time_step, transform, meta = load_checkpoint(args, device)
    dataset = make_dataset(args, transform, meta)
    diagnostic = RegressionDiagnostics.load(args.diagnostics, implicit_spec=transform.spec,
        expected_metadata=diagnostic_metadata(args.checkpoint, time_step, transform))
    indices = list(range(len(dataset)))
    ids = sample_ids(args, dataset, indices)
    fitted = set(diagnostic.reference_ids) | set(diagnostic.validation_ids) | set(diagnostic.calibration_ids)
    if fitted.intersection(ids):
        raise ValueError("Prediction data include fitting/calibration graphs. Select only independent files")
    extracted = parallel.extract(
        extract_predictions, model, make_loader(dataset, indices, args), device, args,
        time_step=time_step, require_labels=args.labels)
    out = parallel.fresh(args.out, fresh_folder)
    if not parallel.primary():
        return
    frame = save_predictions(out, "input", extracted, diagnostic, ids, args.diagnostics)
    print(frame.latent_support.value_counts().to_string())
    print(f"Saved {len(frame)} predictions to {out}")


def explain_command(args, device):
    model, time_step, transform, meta = load_checkpoint(args, device)
    dataset = make_dataset(args, transform, meta)
    spec = transform.spec
    if not 0 <= args.graph_index < len(dataset):
        raise ValueError("graph-index is outside dataset")
    if args.baselines:
        base = json.loads(Path(args.baselines).read_text())
        node_mean, edge_mean = base["node"], base["edge"]
    elif "node_baseline" in meta:
        node_mean, edge_mean = meta["node_baseline"], meta["edge_baseline"]
    else:
        raise ValueError("Missing feature baselines. Supply --baselines explanation_baselines.json")
    attrs = integrated_gradients(model, dataset[args.graph_index], device, time_step,
                                  node_mean, edge_mean, args.steps)
    out = parallel.fresh(args.out, fresh_folder)
    np.savez_compressed(out / "attributions.npz", **attrs)
    names = meta.get("feature_names") or feature_names(args, dataset[args.graph_index], transform)
    rows = []
    for kind, key in (("node", "node_attributions"), ("edge", "edge_attributions")):
        for target_i, target in enumerate(spec.targets):
            for col, name in enumerate(names[kind]):
                values = attrs[key][target_i, :, col]
                rows.append(dict(parameter=target, feature_kind=kind, feature_column=col,
                                 feature_name=name, signed_sum=float(values.sum()),
                                 absolute_sum=float(np.abs(values).sum()),
                                 mean_absolute=float(np.abs(values).mean()) if len(values) else 0.0))
    pd.DataFrame(rows).to_csv(out / "feature_attributions.csv", index=False)
    pd.DataFrame({"parameter": spec.targets, "prediction": attrs["prediction"],
                  "baseline_prediction": attrs["baseline_prediction"],
                  "completeness_residual": attrs["completeness_residual"]}).to_csv(
                      out / "attribution_completeness.csv", index=False)
    write_json(out / "explanation_settings.json", dict(graph_index=args.graph_index,
        checkpoint_sha256=checkpoint_digest(args.checkpoint), steps=args.steps,
        node_baseline=node_mean, edge_baseline=edge_mean, transform=transform.config()))


def build_parser():
    parser = argparse.ArgumentParser(prog="deepfisik regression", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    actions = {
        "train": "Train a regressor on labeled graphs",
        "finetune": "Adapt a checkpoint to new labeled simulations",
        "predict": "Estimate interaction parameters for independent graphs",
        "calibrate": "Rebuild diagnostics with the saved splits",
        "explain": "Calculate feature attributions for one graph",
    }
    for command, purpose in actions.items():
        p = sub.add_parser(command, help=purpose, description=purpose,
                           formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        p.add_argument("--data-root", required=True, help="Folder containing processed/data_<ID>.pt")
        p.add_argument("--out", required=True, help="New or empty output folder")
        p.add_argument("--state", choices=("dimer", "trimer", "tetramer"), default="dimer",
                       help="Oligomer state of the regression model")
        p.add_argument("--test-files", action="store_true",
                       help="Read processed/data_test_<integer>.pt instead of data_<integer>.pt")
        p.add_argument("--device", default="auto", help="cpu, cuda or auto")
        p.add_argument("--batch-size", type=int, default=200)
        p.add_argument("--num-workers", type=int, default=0)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--time-step", type=float, default=.1 if command == "train" else None,
                       help="Seconds between observed frames. Inherited from the checkpoint after training.")
        p.add_argument("--feature-schema")
        if command != "train":
            add_checkpoint_options(p, command)
        if command in ("train", "finetune", "calibrate"):
            p.add_argument("--splits", required=command == "calibrate")
            p.add_argument("--k", type=int, default=10)
            p.add_argument("--local-k", type=int, default=30, help="Validation neighbors for local errors")
            p.add_argument("--alpha", type=float, default=.1)
            p.add_argument("--coverage", choices=["marginal", "joint"], default="marginal",
                           help="Per-target coverage, or simultaneous coverage of all targets")
        if command == "finetune":
            p.add_argument("--replay-labels", default=argparse.SUPPRESS,
                           help="External label CSV for the original tensor-only training graphs")
            p.add_argument("--replay-fraction", type=float, default=argparse.SUPPRESS,
                           help="Fraction of training graphs from the source training split, e.g. 0.20. "
                                "Use only for independent dimer data.")
        if command in ("train", "finetune"):
            p.add_argument("--group-csv", help="CSV with dataset_index,group_id for crops")
            p.add_argument("--resume", action="store_true",
                           help="Resume an interrupted run in the same --out using the original options")
            p.add_argument("--accumulation-steps", type=int, default=1,
                           help="Training minibatches per optimizer update")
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
                           default="plateau",
                           help="step: original 15-epoch decay; plateau: validation-loss decay")
            p.add_argument("--lr-patience", type=int, default=5,
                           help="Epoch patience for plateau scheduler")
            p.add_argument("--lr-factor", type=float, default=.5,
                           help="Learning-rate multiplier for plateau scheduler")
            p.add_argument("--min-lr", type=float, default=1e-7,
                           help="Minimum learning rate for plateau scheduler")
        if command == "predict":
            p.add_argument("--labels", action="store_true", help="Also evaluate known simulation labels")
        if command == "explain":
            p.add_argument("--graph-index", type=int, required=True)
            p.add_argument("--steps", type=int, default=64)
            p.add_argument("--baselines")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    resolve_prediction(args, parser, "regression")
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size must be positive and --num-workers nonnegative")
    if args.time_step is not None and (not np.isfinite(args.time_step) or args.time_step <= 0):
        parser.error("--time-step must be finite and positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    with parallel.session(args) as device:
        commands = {"train": train_command, "finetune": train_command, "calibrate": calibrate_command,
                    "predict": inference_command, "explain": explain_command}
        commands[args.command](args, device)


if __name__ == "__main__":
    main()
