"""Classification targets and extraction of calibrated model inputs."""
import numpy as np
import torch

from deepfisik.diagnostics.classification import CLASS_NAMES, class_indices


def classification_targets(data, device):
    label = getattr(data, "oligoLabel", None)
    if label is None:
        raise ValueError("This operation requires known oligoLabel values")
    y = class_indices(label.detach().cpu().numpy(), len(CLASS_NAMES))
    return torch.as_tensor(y, dtype=torch.long, device=device)


def extract_classification(model, loader, device, require_labels=False):
    previous = model.training
    model.eval()
    logits, embeddings, labels = [], [], []
    try:
        with torch.no_grad():
            for batch in loader:
                out = model(batch.x.to(device), batch.edge_index.long().to(device),
                            batch.edge_attr.to(device), batch.batch.to(device), device,
                            return_embeddings=True)
                logits.append(out[2].cpu().numpy())
                embeddings.append(out[3].cpu().numpy())
                if require_labels:
                    labels.append(classification_targets(batch, device).cpu().numpy())
    finally:
        model.train(previous)
    if not logits:
        raise ValueError("Empty classification loader")
    result = dict(logits=np.concatenate(logits), embeddings=np.concatenate(embeddings))
    if require_labels:
        result["labels"] = np.concatenate(labels)
    if any(not np.isfinite(value).all() for value in result.values()):
        raise ValueError("Nonfinite classification outputs")
    return result
