"""Train, calibrate and predict oligomer classes with confidence and OOD checks.

Class order: 0 monomers, 1 dimers, 2 trimers, 3 tetramers.
Uses the shared reader for already processed .pt graphs.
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

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from deepfisik.calibrated.standard.classificationDiagnostics import (
    CLASS_NAMES, ClassificationDiagnostics, sample_class_rows, stratified_splits,
)
from deepfisik.calibrated.standard.classificationWorkflow import (OligomerDataset, ClassificationTransform, extract_classification,
                                     classification_metadata, write_classification_predictions)
from deepfisik.calibrated.standard.regressionDiagnostics import validate_splits
from deepfisik.calibrated.common.regressionDatasetFiles import check_file_manifest
from deepfisik.calibrated.standard.regressionWorkflow import checkpoint_digest
from deepfisik.calibrated.standard.scriptPredictInteractions import make_loader, groups_from_csv, fresh_folder, write_json


def data_sources(args):
    roots = [getattr(args, key + "_root") for key in ("monomer", "dimer", "trimer", "tetramer")]
    if args.data_root:
        if any(roots):
            raise ValueError("Use --data-root OR the four class-specific roots")
        return [dict(root=args.data_root, class_index=getattr(args, "class_label", None))]
    if not all(roots):
        raise ValueError("Provide --data-root with stored labels, or all four class-specific roots")
    if getattr(args, "class_label", None) is not None:
        raise ValueError("--class-label is only valid with a single --data-root")
    return [dict(root=root, class_index=i) for i, root in enumerate(roots)]


def make_dataset(args):
    for path in args.code_dir:
        sys.path.append(str(Path(path).resolve()))
    return OligomerDataset(data_sources(args), args.dataset_module, args.dataset_class, args.test_files)


def ids_for(dataset, indices):
    return [dataset.sample_id(i) for i in indices]


def read_manifest(path, dataset, group_csv=None):
    manifest = json.loads(Path(path).read_text())
    dataset.restore_rows(manifest)
    labels = dataset.labels()
    if manifest.get("task") != "oligomer_classification" or manifest.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Expected a classification split manifest with the confirmed class mapping")
    if manifest["dataset_length"] != len(dataset) or manifest["sources"] != dataset.sources:
        raise ValueError("Dataset roots/length differ from original split manifest")
    if manifest["labels"] != labels.tolist():
        raise ValueError("Class assignments changed since splitting")
    check_file_manifest(dataset, manifest)
    if group_csv:
        all_groups = groups_from_csv(group_csv, dataset.ends[-1])
        if manifest["groups"] != [all_groups[i] for i in dataset.rows]:
            raise ValueError("Group assignments differ from the saved manifest")
    validate_splits(manifest["splits"], len(dataset), manifest["groups"])
    return manifest


def calibrate_and_test(args, dataset, splits, model, device, checkpoint, out):
    extracted = {}
    for name in ("train", "validation", "calibration", "test"):
        print(f"Extracting classification {name}: {len(splits[name])} graphs", flush=True)
        extracted[name] = extract_classification(model, make_loader(dataset, splits[name], args), device,
                                                 require_labels=name != "train")
    ref, val, cal = (extracted[name] for name in ("train", "validation", "calibration"))
    diagnostics = ClassificationDiagnostics(k=args.k, alpha=args.alpha).fit(
        ref["embeddings"], val["logits"], val["labels"], cal["embeddings"], cal["logits"], cal["labels"],
        reference_ids=ids_for(dataset, splits["train"]), validation_ids=ids_for(dataset, splits["validation"]),
        calibration_ids=ids_for(dataset, splits["calibration"]), metadata=classification_metadata(checkpoint))
    path = out / "classification_diagnostics.npz"
    diagnostics.save(path)
    write_classification_predictions(out, "test", extracted["test"], diagnostics,
                                       ids_for(dataset, splits["test"]), path)
    write_json(out / "diagnostic_settings.json", dict(**diagnostics.config,
        temperature=float(diagnostics.temperature), prediction_set_method="class_conditional_LAC",
        calibration_class_counts=diagnostics.calibration_class_counts.tolist(),
        nominal_set_coverage=1 - args.alpha,
        note="Coverage assumes exchangeability within each true class; no OOD or experimental guarantee."))


def train_command(args, device):
    dataset = make_dataset(args)
    if args.splits:
        manifest = read_manifest(args.splits, dataset, args.group_csv)
        splits = manifest["splits"]
    else:
        labels = dataset.labels()
        count = args.samples_per_class
        if count is None:
            count = 5000 if len(dataset.sources) == len(CLASS_NAMES) else 0
        if count != 0:
            dataset.select_rows(sample_class_rows(labels, count, args.sample_seed))
            labels = labels[dataset.rows]
        all_groups = groups_from_csv(args.group_csv, dataset.ends[-1])
        groups = [all_groups[i] for i in dataset.rows]
        splits = stratified_splits(labels, args.split_seed, groups, fractions=args.split_fractions)
        manifest = dict(task="oligomer_classification", class_names=list(CLASS_NAMES),
                        sources=dataset.sources, dataset_length=len(dataset),
                        dataset_files=dataset.file_manifest(), labels=labels.tolist(), groups=groups,
                        splits=splits, split_seed=args.split_seed, split_fractions=args.split_fractions,
                        samples_per_class=count, sample_seed=args.sample_seed, selected_rows=dataset.rows.tolist())
    if len(set(manifest["groups"])) != len(manifest["groups"]):
        warnings.warn("Grouped splitting prevents cross-split leakage. Conformal calibration assumes "
                      "independent graph/movie units.")
    if args.k > len(splits["train"]):
        raise ValueError("--k exceeds the training reference size")
    out = fresh_folder(args.out)
    write_json(out / "splits.json", manifest)
    sample = dataset[0]
    params = {"node_model_embedding_size": [args.embedding_dim],
              "edge_model_embedding_size": [args.embedding_dim],
              "model_attention_head_dimension": [args.embedding_dim],
              "model_attention_heads": [args.heads], "model_layers": [args.layers],
              "model_attention_dropout_rate": [0.], "model_layer_dropout_rate": [0.],
              "model_top_k_ratio": [1.], "model_top_k_every_n": [10],
              "model_edge_dim": [sample.edge_attr.shape[1]], "model_feature_size": [sample.x.shape[1]],
              "model_batch_size": [args.batch_size], "model_laplacian": [10], "model_noClasses": [4]}
    write_json(out / "model_params.json", params)
    metadata = dict(class_names=list(CLASS_NAMES), transform=ClassificationTransform().config(),
                    sources=dataset.sources, test_files=bool(args.test_files), seed=args.seed,
                    splits_sha256=checkpoint_digest(out / "splits.json"))
    from deepfisik.calibrated.standard.GNNOligo import GNNOligo
    from deepfisik.calibrated.standard.trainOligo import train_testOligo
    model, _ = train_testOligo(device, make_loader(dataset, splits["train"], args, shuffle=True),
        make_loader(dataset, splits["validation"], args), GNNOligo, .1, params, str(out), "classification",
        learning_rate=args.learning_rate, e_patience=args.patience, min_acc=args.min_delta,
        n_epochs=args.epochs, weight_decay=args.weight_decay, run_metadata=metadata)
    calibrate_and_test(args, dataset, splits, model, device, out / "best_checkpoint.pt", out)
    print(f"Classification run saved to {out}", flush=True)


def load_classifier(args, device):
    for path in args.code_dir:
        sys.path.append(str(Path(path).resolve()))
    from deepfisik.calibrated.standard.GNNOligo import GNNOligo
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if "model_state_dict" not in checkpoint:
        raise ValueError("Use a state_dict checkpoint, not a pickled full model")
    params = checkpoint.get("model_params")
    if params is None:
        if not args.model_params_csv:
            raise ValueError("Legacy classifier checkpoint requires --model-params-csv")
        params = pd.read_csv(args.model_params_csv).iloc[:1].to_dict(orient="list")
    if int(params.get("model_noClasses", [0])[0]) != len(CLASS_NAMES):
        raise ValueError("The confirmed mapping requires a four-class checkpoint")
    meta = checkpoint.get("run_metadata", {})
    if meta.get("class_names", list(CLASS_NAMES)) != list(CLASS_NAMES):
        raise ValueError("Checkpoint class mapping does not match 0/1/2/3 = monomers/dimers/trimers/tetramers")
    if meta.get("transform", ClassificationTransform().config()) != ClassificationTransform().config():
        raise ValueError("Checkpoint preprocessing does not match the bundled transform")
    net = GNNOligo(params).to(device)
    state = checkpoint["model_state_dict"]
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    net.load_state_dict(state, strict=True)
    net.eval()
    return net, meta


def calibrate_command(args, device):
    model, meta = load_classifier(args, device)
    dataset = make_dataset(args)
    manifest = read_manifest(args.splits, dataset)
    if meta.get("splits_sha256") and checkpoint_digest(args.splits) != meta["splits_sha256"]:
        raise ValueError("Use the exact original split manifest saved with this checkpoint")
    if not meta.get("splits_sha256"):
        warnings.warn("Legacy checkpoint: calibration/test independence cannot be checked automatically. "
                      "Those graphs must never have influenced training or model selection.")
    out = fresh_folder(args.out)
    write_json(out / "splits.json", manifest)
    calibrate_and_test(args, dataset, manifest["splits"], model, device, args.checkpoint, out)


def predict_command(args, device):
    model, _ = load_classifier(args, device)
    diagnostics = ClassificationDiagnostics.load(args.diagnostics,
                                                 expected_metadata=classification_metadata(args.checkpoint))
    dataset = make_dataset(args)
    indices = list(range(len(dataset)))
    ids = ids_for(dataset, indices)
    fitted = set(diagnostics.reference_ids) | set(diagnostics.validation_ids) | set(diagnostics.calibration_ids)
    if fitted.intersection(ids):
        raise ValueError("Prediction data contain fitting/calibration graphs. Select independent files")
    extracted = extract_classification(model, make_loader(dataset, indices, args), device,
                                         require_labels=args.labels)
    out = fresh_folder(args.out)
    frame = write_classification_predictions(out, "input", extracted, diagnostics, ids, args.diagnostics)
    print(frame.latent_support.value_counts().to_string())
    print(f"Saved {len(frame)} classification predictions to {out}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "calibrate", "predict"):
        p = sub.add_parser(command)
        p.add_argument("--data-root", help="Mixed labeled graphs, or unlabeled prediction graphs")
        for label in ("monomer", "dimer", "trimer", "tetramer"):
            p.add_argument(f"--{label}-root")
        p.add_argument("--out", required=True)
        p.add_argument("--code-dir", action="append", default=[])
        p.add_argument("--dataset-module", default="datasetInteractionsReadAll")
        p.add_argument("--dataset-class", default="SMI")
        p.add_argument("--test-files", action="store_true")
        p.add_argument("--device", default="auto")
        p.add_argument("--batch-size", type=int, default=200)
        p.add_argument("--num-workers", type=int, default=0)
        p.add_argument("--seed", type=int, default=42)
        if command != "train":
            p.add_argument("--checkpoint", required=True)
            p.add_argument("--model-params-csv")
        if command in ("train", "calibrate"):
            p.add_argument("--splits", required=command == "calibrate")
            p.add_argument("--k", type=int, default=10)
            p.add_argument("--alpha", type=float, default=.1)
        if command == "train":
            p.add_argument("--group-csv")
            p.add_argument("--samples-per-class", type=int,
                           help="Graphs per state before splitting (four roots: 5000, mixed root: all). 0 uses all.")
            p.add_argument("--sample-seed", type=int, default=42)
            p.add_argument("--split-fractions", type=float, nargs=4, default=(.80, .05, .10, .05),
                           metavar=("TRAIN", "VALIDATION", "CALIBRATION", "TEST"))
            p.add_argument("--split-seed", type=int, default=50)
            p.add_argument("--layers", type=int, default=int(os.getenv("MODEL_LAYERS", 7)))
            p.add_argument("--embedding-dim", type=int, default=int(os.getenv("EMB_DIM", 96)))
            p.add_argument("--heads", type=int, default=6)
            p.add_argument("--epochs", type=int, default=100)
            p.add_argument("--patience", type=int, default=10)
            p.add_argument("--min-delta", type=float, default=0.)
            p.add_argument("--learning-rate", type=float, default=1e-4)
            p.add_argument("--weight-decay", type=float, default=.001)
        if command == "predict":
            p.add_argument("--diagnostics", required=True)
            p.add_argument("--labels", action="store_true", help="Evaluate known simulation labels")
            p.add_argument("--class-label", type=int, choices=range(4),
                           help="Only for a known single-class simulation root; never guess for experiments")
    args = parser.parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    {"train": train_command, "calibrate": calibrate_command, "predict": predict_command}[args.command](args, device)


if __name__ == "__main__":
    main()
