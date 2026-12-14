"""Match the original interaction heads to their numbered graph labels."""
import torch

from deepfisik.data.interaction_labels import INTERACTION_FIELDS


def parallel_device_ids(device):
    device = torch.device(device)
    if device.type != "cuda" or torch.cuda.device_count() < 2:
        return []
    primary = torch.cuda.current_device() if device.index is None else device.index
    return [primary] + [i for i in range(torch.cuda.device_count()) if i != primary]


def interaction_losses(model, batch, device, time_step, criterion, model_name):
    """Compute train and validation losses in the model's physical head order."""
    if isinstance(batch, list):
        predictions = model(batch)[3:]  # PyG DataParallel scatters a list of graphs.
        graphs = batch
    else:
        predictions = model(batch.x.to(device), batch.edge_index.long().to(device),
                            batch.edge_attr.to(device), batch.batch.to(device), device)[3:]
        graphs = (batch,)
    names = ("DC",) + INTERACTION_FIELDS[model_name] + ("RD", "LF")
    if len(predictions) != len(names):
        raise ValueError(f"Expected {len(names)} regression heads for a {model_name} model")
    targets = []
    for name, pred in zip(names, predictions):
        parts = [torch.as_tensor(getattr(graph, name), dtype=torch.float32,
                                 device=pred.device).reshape(-1, 1) for graph in graphs]
        value = parts[0] if len(parts) == 1 else torch.cat(parts)
        if name == "DC":
            value = (2 * value * time_step).sqrt() * 30
        elif name.startswith("AP"):
            value = value * 50
        elif name.startswith("DR"):
            value = value * (20 * time_step)
        elif name == "LF":
            value = value * 10
        if value.shape != pred.shape:
            raise ValueError(f"Expected one {name} label per graph, got {value.shape} for {pred.shape}")
        targets.append(value)
    return criterion(targets, predictions)
