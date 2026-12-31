"""Classify single-molecule movies as monomer, dimer, trimer or tetramer."""
import argparse
import json
import os
from pathlib import Path
import random
import warnings

import numpy as np
import torch

from deepfisik.parallel import graph_parallel as parallel
from deepfisik.parallel.recovery import Run
from deepfisik.data.groups import simulation_groups
from deepfisik.parallel.graph_parallel import loader as make_loader
from deepfisik.diagnostics.classification import (
    CLASS_NAMES, ClassificationDiagnostics, stratified_splits, write_classification_predictions,
)
from deepfisik.inference.classification import extract_classification
from deepfisik.data.classification import OligomerDataset, verify_movies
from deepfisik.data.graphs import GraphConfig
from deepfisik.data.splits import validate_splits
from deepfisik.data.provenance import checkpoint_digest, check_independent
from deepfisik.commands.common import (
    add_checkpoint_options, resolve_prediction, groups_from_csv, fresh_folder, write_json,
)


def classification_metadata(checkpoint_path, config):
    return dict(
        task="oligomer_classification",
        checkpoint_sha256=checkpoint_digest(checkpoint_path),
        class_names=list(CLASS_NAMES),
        transform=config.metadata(),
        embedding="quantile_pool_before_mlp",
        sample_id_scheme="detection_csv_paths_v1",
        prediction_set_method="class_conditional_LAC",
    )


def data_sources(args):
    names = ("monomer", "dimer", "trimer", "tetramer")
    roots = [getattr(args, key + "_root", None) for key in names]
    if getattr(args, "data_root", None):
        if any(roots):
            raise ValueError("Choose a single --data-root or four class-specific roots")
        if args.command == "predict":
            if args.labels and args.class_label is None:
                raise ValueError("Supply --class-label for a single-class prediction dataset")
            return [dict(root=args.data_root, class_index=args.class_label)]
        roots = [Path(args.data_root) / name for name in names]
    if not all(roots) or getattr(args, "class_label", None) is not None:
        raise ValueError("Supply --data-root or one root for each of the four classes")
    return [dict(root=root, class_index=i) for i, root in enumerate(roots)]


def make_dataset(args, config=None, limit=None):
    if config is None:
        config = GraphConfig(
            pixel_size_um=args.pixel_size_um,
            radius_um=args.radius_um,
            imean=args.imean,
            normalize_xy=getattr(args, "normalize_xy", False),
        )
        limit = args.limit
    file_order = "numeric"
    saved = getattr(args, "splits", None)
    if saved:
        # Manifests predating file_order used seed 42 before applying the limit.
        file_order = json.loads(Path(saved).read_text()).get("file_order", "seed42")
    return OligomerDataset(data_sources(args), config, limit=limit, cache_dir=args.cache_dir,
                           processed=getattr(args, "processed", False), file_order=file_order)


def ids_for(dataset, indices):
    return [dataset.sample_id(i) for i in indices]


def read_manifest(path, dataset, labels, groups=None):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("task") != "oligomer_classification" or manifest.get("class_names") != list(
        CLASS_NAMES
    ):
        raise ValueError("Expected a classification split manifest with the confirmed class mapping")
    if manifest["dataset_length"] != len(dataset) or manifest["sources"] != dataset.sources:
        raise ValueError("Dataset roots/length differ from original split manifest")
    if manifest["labels"] != labels.tolist():
        raise ValueError("Class assignments changed since splitting")
    verify_movies(dataset, manifest["dataset_files"])
    if groups is not None and manifest["groups"] != groups:
        raise ValueError("Group assignments differ from the saved manifest")
    if len(manifest["groups"]) != len(dataset):
        raise ValueError("Missing group IDs")
    simulation_groups(dataset, manifest["groups"])
    validate_splits(manifest["splits"], len(dataset), manifest["groups"])
    return manifest


def make_splits(args, dataset):
    labels = dataset.labels()
    groups = groups_from_csv(args.group_csv, len(dataset)) if args.group_csv else None
    if args.splits:
        manifest = read_manifest(args.splits, dataset, labels, groups)
    else:
        groups = simulation_groups(dataset, groups)
        manifest = dict(
            task="oligomer_classification",
            class_names=list(CLASS_NAMES),
            sources=dataset.sources,
            dataset_length=len(dataset),
            dataset_files=dataset.manifest,
            labels=labels.tolist(),
            groups=groups,
            splits=stratified_splits(labels, args.split_seed, groups,
                                     fractions=getattr(args, "split_fractions", None)),
            split_seed=args.split_seed,
        )
    if len(set(manifest["groups"])) != len(dataset):
        warnings.warn("Grouped splits avoid overlap, but correlated windows can affect calibration.")
    manifest["transform"] = dataset.config.metadata()
    manifest["limit"] = args.limit
    manifest["file_order"] = dataset.file_order
    return manifest


def graph_stats(g):
    """Workers write their own cache entry. Only return scalars to the parent."""
    near = (g.edge_attr[:, 2] < 0.001).float().mean().item() if g.num_edges else ""
    return g.oligoLabel.item(), g.num_nodes, g.num_edges, g.num_edges / g.num_nodes, near


def prepare_command(args):
    """Optional cache warmup. Summaries are descriptive and never used for fitting."""
    import csv
    from torch.utils.data import DataLoader

    dataset = make_dataset(args)
    out = parallel.fresh(args.out, fresh_folder)
    parallel.write(write_json, out / "preprocessing.json", dataset.config.metadata())
    membership = {}
    if args.splits:
        manifest = make_splits(args, dataset)
        parallel.write(write_json, out / "splits.json", manifest)
        membership = {i: name for name, indices in manifest["splits"].items() for i in indices}
    with (out / "graph_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset_index",
                "split",
                "sample_id",
                "cache_path",
                "class",
                "nodes",
                "edges",
                "edges_per_node",
                "near_zero_similarity",
            ]
        )
        loader = DataLoader(
            dataset, batch_size=None, num_workers=args.num_workers, collate_fn=graph_stats
        )
        for i, stats in enumerate(loader):
            if args.link_processed:
                raw, _, cache = dataset.records[i]
                folder = raw.parent.parent / "processed"
                folder.mkdir(exist_ok=True)
                target = folder / ("data_" + raw.stem[6:] + ".pt")
                try:
                    os.link(cache, target)
                except FileExistsError:
                    if not target.samefile(cache):
                        raise FileExistsError(f"Refusing to replace a different graph at {target}")
            writer.writerow(
                [i, membership.get(i, ""), dataset.sample_id(i), dataset.records[i][2], *stats]
            )
            if (i + 1) % 500 == 0:
                print(f"Prepared {i+1}/{len(dataset)}", flush=True)
    print(f"Verified {len(dataset)} graphs. Summary in {out}")


def calibrate_and_test(args, dataset, splits, model, device, checkpoint, out):
    extracted = {}
    for name in ("train", "validation", "calibration", "test"):
        parallel.log(f"Extracting classification {name}: {len(splits[name])} graphs", flush=True)
        extracted[name] = parallel.extract(
            extract_classification, model, make_loader(dataset, splits[name], args), device, args, require_labels=name != "train"
        )
    if not parallel.primary():
        return
    ref, val, cal = (extracted[name] for name in ("train", "validation", "calibration"))
    diagnostics = ClassificationDiagnostics(k=args.k, alpha=args.alpha).fit(
        ref["embeddings"],
        val["logits"],
        val["labels"],
        cal["embeddings"],
        cal["logits"],
        cal["labels"],
        reference_ids=ids_for(dataset, splits["train"]),
        validation_ids=ids_for(dataset, splits["validation"]),
        calibration_ids=ids_for(dataset, splits["calibration"]),
        metadata=classification_metadata(checkpoint, dataset.config),
    )
    path = out / "classification_diagnostics.npz"
    diagnostics.save(path)
    write_classification_predictions(
        out, "test", extracted["test"], diagnostics, ids_for(dataset, splits["test"]), path
    )
    write_json(
        out / "diagnostic_settings.json",
        dict(
            **diagnostics.config,
            temperature=float(diagnostics.temperature),
            prediction_set_method="class_conditional_LAC",
            calibration_class_counts=diagnostics.calibration_class_counts.tolist(),
            nominal_set_coverage=1 - args.alpha,
            note="Coverage assumes exchangeability within each true class; no OOD or experimental guarantee.",
        ),
    )


def train_command(args, device):
    initial, previous, ancestors = None, {}, set()
    initialization = dict(mode="scratch")
    if args.command == "finetune":
        initial, previous, config, params = load_classifier(args, device, with_params=True)
        # Inherit normalization and feature conventions, even when defaults change.
        dataset = make_dataset(args, config, args.limit)
        prior = {str(Path(src["root"]).resolve()) for src in previous["sources"]}
        ancestors = set(previous.get("ancestor_dataset_roots", []))
        roots = {src["root"] for src in dataset.sources}
        if not roots & prior and args.processed:
            check_independent(roots, previous)
        if roots & prior:
            if (previous["sources"] != dataset.sources or not args.splits
                    or checkpoint_digest(args.splits) != previous.get("splits_sha256")):
                raise ValueError("Reusing class roots requires all original roots and exact --splits")
        if roots & (ancestors - prior):
            raise ValueError("Choose independent data outside the checkpoint's ancestor datasets")
        ancestors.update(prior)
        initialization = dict(mode="finetune", checkpoint=str(Path(args.checkpoint).resolve()),
                              checkpoint_sha256=checkpoint_digest(args.checkpoint))
    else:
        dataset = make_dataset(args)
    for source in dataset.manifest:
        files = source["files"]
        name = CLASS_NAMES[source["class_index"]]
        parallel.log(
            f"Selected {len(files):,} graphs for {name} before splitting "
            f"(first {files[0]['file_name']}, last {files[-1]['file_name']})",
            flush=True,
        )
    manifest = make_splits(args, dataset)
    splits = manifest["splits"]
    if initial is None and (args.layers < 0 or args.embedding_dim < 4 or args.heads <= 0
                            or args.embedding_dim % args.heads):
        raise ValueError(
            "Use nonnegative --layers and an --embedding-dim of at least 4 divisible by --heads"
        )
    if args.k < 1 or args.k > len(splits["train"]):
        raise ValueError("--k must be positive and at most the training reference size")
    sample = dataset[0]
    if initial is not None:
        params["model_batch_size"] = [args.batch_size]
        if (params["model_edge_dim"] != [sample.edge_attr.shape[1]]
                or params["model_feature_size"] != [sample.x.shape[1]]):
            raise ValueError("Fine-tuning graph dimensions must match the checkpoint")
    else:
        params = {
            "node_model_embedding_size": [args.embedding_dim],
            "edge_model_embedding_size": [args.embedding_dim],
            "model_attention_head_dimension": [args.embedding_dim],
            "model_attention_heads": [args.heads],
            "model_layers": [args.layers],
            "model_attention_dropout_rate": [0.0],
            "model_layer_dropout_rate": [0.0],
            "model_top_k_ratio": [1.0],
            "model_top_k_every_n": [10],
            "model_edge_dim": [sample.edge_attr.shape[1]],
            "model_feature_size": [sample.x.shape[1]],
            "model_batch_size": [args.batch_size],
            "model_laplacian": [10],
            "model_noClasses": [4],
        }
    run = Run(args, fresh_folder, manifest)
    out = run.folder
    run.record("model_params.json", params)
    run.record("preprocessing.json", dataset.config.metadata())
    settings = dict(world_size=parallel.size(), batch_size=args.batch_size,
                    accumulation_steps=args.accumulation_steps,
                    effective_batch_size=args.batch_size * args.accumulation_steps,
                    learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                    epochs=args.epochs, patience=args.patience, min_delta=args.min_delta,
                    optimizer="Adam", lr_scheduler="step", seed=args.seed)
    run.record("training_settings.json", dict(settings, initialization=initialization))
    metadata = dict(
        initialization=initialization, ancestor_dataset_roots=sorted(ancestors),
        training_settings=settings,
        class_names=list(CLASS_NAMES),
        transform=dataset.config.metadata(),
        sources=dataset.sources,
        training_inputs=sorted(dataset.input_digests.union(previous.get("training_inputs", []))),
        limit=args.limit,
        seed=args.seed,
        splits_sha256=checkpoint_digest(out / "splits.json"),
    )
    from deepfisik.models.classification import GNNOligo
    from deepfisik.training.classification import train_testOligo

    model, _ = train_testOligo(
        device,
        make_loader(dataset, splits["train"], args, shuffle=True),
        make_loader(dataset, splits["validation"], args),
        GNNOligo,
        params,
        out,
        learning_rate=args.learning_rate,
        e_patience=args.patience,
        min_acc=args.min_delta,
        n_epochs=args.epochs,
        weight_decay=args.weight_decay,
        run_metadata=metadata, initial_model=initial, recovery_run=run, accumulation_steps=args.accumulation_steps,
    )
    calibrate_and_test(args, dataset, splits, model, device, out / "best_checkpoint.pt", out)
    run.complete()
    parallel.log(f"Classification run saved to {out}", flush=True)


def load_classifier(args, device, with_params=False):
    from deepfisik.models.classification import GNNOligo

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    meta = checkpoint.get("run_metadata", {})
    transform = meta.get("transform", {})
    config = GraphConfig(**transform.get("settings", {}))
    if transform != config.metadata() or meta.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Incompatible preprocessing or class order. Retrain with this package.")
    net = GNNOligo(checkpoint["model_params"]).to(device)
    net.load_state_dict(checkpoint["model_state_dict"], strict=True)
    net.eval()
    if with_params:
        return net, meta, config, checkpoint["model_params"]
    return net, meta, config


def calibrate_command(args, device):
    model, meta, config = load_classifier(args, device)
    if checkpoint_digest(args.splits) != meta["splits_sha256"]:
        raise ValueError("Use splits.json from the selected run")
    dataset = make_dataset(args, config, meta["limit"])
    manifest = read_manifest(args.splits, dataset, dataset.labels())
    out = parallel.fresh(args.out, fresh_folder)
    parallel.write(write_json, out / "splits.json", manifest)
    calibrate_and_test(args, dataset, manifest["splits"], model, device, args.checkpoint, out)


def predict_command(args, device):
    model, meta, config = load_classifier(args, device)
    diagnostics = ClassificationDiagnostics.load(
        args.diagnostics, expected_metadata=classification_metadata(args.checkpoint, config)
    )
    dataset = make_dataset(args, config)
    if args.processed:
        check_independent((src["root"] for src in dataset.sources), meta)
    indices = list(range(len(dataset)))
    ids = ids_for(dataset, indices)
    fitted = (
        set(diagnostics.reference_ids)
        | set(diagnostics.validation_ids)
        | set(diagnostics.calibration_ids)
    )
    if fitted.intersection(ids):
        raise ValueError(
            "Prediction data contain fitting/calibration graphs. Select independent files"
        )
    extracted = parallel.extract(
        extract_classification, model, make_loader(dataset, indices, args), device, args,
        require_labels=args.labels,
    )
    out = parallel.fresh(args.out, fresh_folder)
    if not parallel.primary():
        return
    frame = write_classification_predictions(
        out, "input", extracted, diagnostics, ids, args.diagnostics
    )
    print(frame.latent_support.value_counts().to_string())
    print(f"Saved {len(frame)} classification predictions to {out}", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(prog="deepfisik classification", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    actions = {
        "train": "Train a four-class classifier",
        "finetune": "Adapt a classifier to new labeled data",
        "predict": "Predict class probabilities for independent movies",
        "calibrate": "Rebuild diagnostics from the training split file",
        "cache": "Precompute feature graphs for four folders of raw CSVs",
    }
    for command, purpose in actions.items():
        p = sub.add_parser(command, help=purpose, description=purpose,
                           formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        p.add_argument("--data-root", help=("Folder containing independent graphs" if command == "predict"
                        else "Folder with monomer, dimer, trimer and tetramer subfolders"))
        roots = p.add_argument_group("Alternative to --data-root for four separate folders")
        for label in ("monomer", "dimer", "trimer", "tetramer"):
            roots.add_argument(f"--{label}-root", help=f"Root for the {label} class")
        p.add_argument("--out", required=True, help="Fresh output directory")
        p.add_argument(
            "--cache-dir",
            required=command == "cache",
            help="Reusable, separate graph cache. For raw CSVs, train defaults to OUT/graphs",
        )
        p.add_argument("--num-workers", type=int, default=0)
        if command in ("train", "finetune", "cache"):
            p.add_argument(
                "--limit",
                type=int,
                help="First N available movie IDs per class in numeric order (train default 5000, cache all)",
            )
            if command != "finetune":
                p.add_argument("--pixel-size-um", type=float, default=0.081)
                p.add_argument("--radius-um", type=float, default=1.5)
                p.add_argument("--imean", type=float, default=GraphConfig.imean,
                               help="Single intensity scale for all four classes (default 0.0022)")
            p.add_argument("--group-csv")
            p.add_argument("--split-seed", type=int, default=50)
            p.add_argument("--splits", help="Reuse a saved splits.json")
            p.add_argument("--split-fractions", type=float, nargs=4,
                           metavar=("TRAIN", "VALIDATION", "CALIBRATION", "TEST"),
                           help="Fractions of simulations per class (default 0.80 0.05 0.10 0.05)")
        if command == "cache":
            p.add_argument("--link-processed", action="store_true",
                           help="Hard-link cache tensors into each ROOT/processed/data_<id>.pt")
            continue
        inputs = p.add_mutually_exclusive_group()
        inputs.add_argument("--processed", action="store_true", default=None,
                            help="Use processed/data_<id>.pt graphs (auto-detected by default)")
        inputs.add_argument("--raw", dest="processed", action="store_false", default=None,
                            help="Read raw/graph_<id>.csv even if a processed folder exists")
        p.add_argument("--device", default="auto", help="cpu, cuda or auto")
        p.add_argument("--batch-size", type=int, default=200)
        p.add_argument("--seed", type=int, default=42)
        if command in ("finetune", "calibrate", "predict"):
            add_checkpoint_options(p, command)
        if command == "calibrate":
            p.add_argument("--splits", required=True)
        if command in ("train", "finetune", "calibrate"):
            p.add_argument("--k", type=int, default=10)
            p.add_argument("--alpha", type=float, default=0.1)
        if command == "train":
            xy = p.add_mutually_exclusive_group()
            xy.add_argument("--normalize-xy", action="store_true",
                            help="Min-max scale X and Y independently per graph (default)")
            xy.add_argument("--no-normalize-xy", dest="normalize_xy", action="store_false",
                            help="Keep raw pixel coordinates")
            p.set_defaults(normalize_xy=True)
            p.add_argument("--layers", type=int, default=int(os.getenv("MODEL_LAYERS", 10)))
            p.add_argument("--embedding-dim", type=int, default=int(os.getenv("EMB_DIM", 72)))
            p.add_argument("--heads", type=int, default=6)
        if command in ("train", "finetune"):
            p.add_argument("--resume", action="store_true",
                           help="Resume an interrupted run in the same --out using the original options")
            p.add_argument("--accumulation-steps", type=int, default=1)
            p.add_argument("--epochs", type=int, default=100)
            p.add_argument("--patience", type=int, default=10)
            p.add_argument("--min-delta", type=float, default=0.0)
            p.add_argument("--learning-rate", type=float, default=1e-5 if command == "finetune" else 1e-4)
            p.add_argument("--weight-decay", type=float, default=0.001)
        if command == "predict":
            p.add_argument("--labels", action="store_true", help="Evaluate known simulation labels")
            p.add_argument(
                "--class-label",
                type=int,
                choices=range(4),
                help="Only for a known single-class simulation root; never guess for experiments",
            )

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    resolve_prediction(args, parser, "classification")
    if args.num_workers < 0 or getattr(args, "batch_size", 1) < 1:
        parser.error("--batch-size must be positive and --num-workers nonnegative")
    if getattr(args, "accumulation_steps", 1) < 1:
        parser.error("--accumulation-steps must be positive")
    if args.command != "cache" and args.processed is None:
        args.processed = not args.cache_dir and all(
            (Path(source["root"]) / "processed").is_dir() for source in data_sources(args))

    if args.command in ("cache", "train", "finetune") and args.limit is None:
        if args.splits:
            args.limit = json.loads(Path(args.splits).read_text())["limit"]
        elif args.command in ("train", "finetune"):
            args.limit = 5000
    if args.command == "cache" and int(os.getenv("WORLD_SIZE", "1")) > 1:
        parser.error("Use a single process for caching")
    if args.command == "cache":
        return prepare_command(args)
    if args.command in ("train", "finetune") and not args.cache_dir and not args.processed:
        args.cache_dir = Path(args.out) / "graphs"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    with parallel.session(args) as device:
        commands = {"train": train_command, "finetune": train_command,
                    "calibrate": calibrate_command, "predict": predict_command}
        commands[args.command](args, device)


if __name__ == "__main__":
    main()
