"""Four-output dimer regression with a separate model-selection validation set."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from deepfisik.calibrated.standard.customLoss import MultiMSE
from deepfisik.calibrated.standard.regressionWorkflow import TARGETS, encode_targets, physical_targets, run_model


def _epoch(device, loader, model, time_step, criterion, optimizer=None):
    model.train(optimizer is not None)
    totals = np.zeros(len(TARGETS) + 1, dtype=float)
    n = 0
    with torch.set_grad_enabled(optimizer is not None):
        for data in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            outputs = run_model(model, data, device)
            target = encode_targets(physical_targets(data, device), time_step)
            losses = criterion(list(target.split(1, dim=1)), list(outputs[3:7]))
            if not torch.isfinite(losses[-1]):
                raise ValueError("Nonfinite training/validation loss")
            if optimizer is not None:
                losses[-1].backward()
                optimizer.step()
            count = target.shape[0]
            # Weight by graphs, so the final short batch has the correct weight.
            totals += count * np.array([v.detach().item() for v in (losses[-1], *losses[:-1])])
            n += count
    if not n:
        raise ValueError("Empty training/validation loader")
    return (totals / n).tolist()


def train(device, train_loader, model, time_step, optimizer, criterion):
    return _epoch(device, train_loader, model, time_step, criterion, optimizer)


def test(device, loader, model, time_step, criterion):
    """Historical name retained for callers; use this on validation during fitting."""
    return _epoch(device, loader, model, time_step, criterion)


def train_testDimerComponent(device, train_loader, test_loader, model, time_step,
                            model_params, savePath, date, checkpointFlag=False,
                            edge_col_name=None, learning_rate=.01, e_patience=10,
                            min_acc=.005, n_epochs=500, weight_decay=.01,
                            checkpoint_path=None, run_metadata=None):
    """test_loader is VALIDATION, never calibration or final test.

    Uses one selected device even on a multi-GPU host. The previous DataParallel
    branch passed tensors as if they were Data lists and omitted two targets.
    checkpoint_path initializes weights only; it does not resume optimizer state.
    Returns the best validation checkpoint, not the final epoch.
    """
    if n_epochs < 1 or e_patience < 1 or min_acc < 0:
        raise ValueError("Invalid epoch/patience/improvement settings")
    folder = Path(savePath)
    folder.mkdir(parents=True, exist_ok=True)
    net = model(model_params=model_params).to(device)
    if checkpointFlag and checkpoint_path is None:
        raise ValueError("checkpointFlag requires an explicit checkpoint_path")
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        state = {k: v for k, v in ckpt["model_state_dict"].items()
                 if k not in ("DCOut.weight", "DCOut.bias")}
        net.load_state_dict(state, strict=True)
    criterion = MultiMSE().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay, amsgrad=True)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=.4)
    # Convert numpy/pandas scalars to plain JSON-like values for safe torch.load.
    params = {k: [v.item() if hasattr(v, "item") else v for v in model_params[k]]
              for k in model_params}
    best, stale, rows, start = float("inf"), 0, [], time.time()
    checkpoint_file = folder / "best_checkpoint.pt"
    for epoch in range(n_epochs):
        tr = train(device, train_loader, net, time_step, optimizer, criterion)
        va = test(device, test_loader, net, time_step, criterion)
        scheduler.step()
        row = dict(epoch=epoch, train_loss=tr[0], validation_loss=va[0],
                   elapsed_minutes=(time.time() - start) / 60)
        for j, name in enumerate(TARGETS, 1):
            row[f"train_{name}_mse_scaled"] = tr[j]
            row[f"validation_{name}_mse_scaled"] = va[j]
        rows.append(row)
        previous_best = best
        if va[0] < best:
            best = va[0]
            torch.save(dict(epoch=epoch, model_state_dict=net.state_dict(),
                            model_params=params, time_step=float(time_step),
                            run_metadata=run_metadata or {}, validation_loss=float(best)), checkpoint_file)
        stale = 0 if va[0] < previous_best - min_acc else stale + 1
        pd.DataFrame(rows).to_csv(folder / "training_history.csv", index=False)
        print(f"Epoch {epoch + 1}: train={tr[0]:.6g}, validation={va[0]:.6g}, best={best:.6g}", flush=True)
        if stale >= e_patience:
            break
    net.load_state_dict(torch.load(checkpoint_file, map_location=device, weights_only=True)["model_state_dict"])
    net.eval()
    return net, pd.DataFrame(rows)
