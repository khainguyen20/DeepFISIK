"""Four-class training with model-selection validation and a saved best model."""
import json
from deepfisik.parallel import graph_parallel as parallel
from deepfisik.parallel.recovery import EpochState

import pandas as pd
import torch

from deepfisik.losses.classification import OligoClassificationLoss
from deepfisik.inference.classification import classification_targets


def _epoch(device, loader, model, criterion, optimizer=None, accumulation_steps=1):
    def objective(net, data):
        logits = net(data.x.to(device), data.edge_index.long().to(device),
                     data.edge_attr.to(device), data.batch.to(device), device)[2]
        labels = classification_targets(data, device)
        return criterion(logits, labels), (logits.argmax(1) == labels).double().mean()

    return parallel.epoch(device, loader, model, objective, 2, optimizer, accumulation_steps)


def train_testOligo(
    device,
    train_loader,
    validation_loader,
    model,
    model_params,
    folder,
    learning_rate,
    e_patience,
    min_acc,
    n_epochs,
    weight_decay,
    run_metadata,
    initial_model=None,
    accumulation_steps=1,
    recovery_run=None,
):
    """Select the lowest validation NLL, preserving the test split for evaluation."""
    if n_epochs < 1 or e_patience < 1 or min_acc < 0:
        raise ValueError("Invalid training settings")
    net = model(model_params=model_params) if initial_model is None else initial_model
    net = parallel.wrap(net.to(device).requires_grad_(True), device)
    criterion = OligoClassificationLoss().to(device)
    optimizer = torch.optim.Adam(
        net.parameters(), lr=learning_rate, weight_decay=weight_decay, amsgrad=True
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.4)
    params = {
        key: [v.item() if hasattr(v, "item") else v for v in model_params[key]] for key in model_params
    }
    state = EpochState(recovery_run, folder, net, optimizer, scheduler, device,
                       (train_loader, validation_loader), run_metadata)
    checkpoint = folder / "best_checkpoint.pt"

    def best_info(epoch):
        return dict(epoch=epoch, model_params=params, run_metadata=run_metadata or {},
                    task="oligomer_classification", validation_loss=state.best,
                    selection_source="initial_checkpoint" if epoch == -1 else "training_epoch")

    if not state.resume:
        if initial_model is not None:
            state.best, accuracy = _epoch(device, validation_loader, net, criterion)
            if parallel.primary():
                baseline = dict(validation_loss=state.best, validation_accuracy=accuracy)
                (folder / "initial_validation_metrics.json").write_text(json.dumps(baseline, indent=2) + "\n")
                print(f"Validation before fine-tuning: {state.best:.6g}", flush=True)
        state.commit(best_info(-1) if initial_model is not None else None)

    for epoch in range(len(state.rows), n_epochs):
        if state.stale >= e_patience:
            break
        train_loss, train_accuracy = _epoch(device, train_loader, net, criterion, optimizer, accumulation_steps)
        val_loss, val_accuracy = _epoch(device, validation_loader, net, criterion)
        scheduler.step()
        state.rows.append(
            dict(
                epoch=epoch,
                train_loss=train_loss,
                validation_loss=val_loss,
                train_accuracy=train_accuracy,
                validation_accuracy=val_accuracy,
                elapsed_minutes=state.elapsed(),
            )
        )
        improved = val_loss < state.best
        state.stale = 0 if val_loss < state.best - min_acc else state.stale + 1
        if improved:
            state.best = val_loss
        state.commit(best_info(epoch) if improved else None)
        parallel.log(
            f"Epoch {epoch + 1}: train_loss={train_loss:.6g}, val_loss={val_loss:.6g}, val_accuracy={val_accuracy:.4f}",
            flush=True,
        )
    parallel.barrier()
    net = parallel.bare(net)
    net.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)["model_state_dict"]
    )
    net.eval()
    return net, pd.DataFrame(state.rows)
