"""Four-class training with model-selection validation and a saved best model."""
from pathlib import Path
import time

import pandas as pd
import torch

from deepfisik.losses.classification import OligoClassificationLoss
from deepfisik.inference.classification import classification_targets


def _epoch(device, loader, model, criterion, optimizer=None):
    model.train(optimizer is not None)
    total_loss, total_correct, n = 0., 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for data in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(data.x.to(device), data.edge_index.long().to(device),
                           data.edge_attr.to(device), data.batch.to(device), device)[2]
            labels = classification_targets(data, device)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite classification loss')
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            n += len(labels)
            total_loss += len(labels) * loss.detach().item()
            total_correct += (logits.argmax(1) == labels).sum().item()
    if not n:
        raise ValueError('Empty classification loader')
    return total_loss / n, total_correct / n


def train_classifier(device, train_loader, validation_loader, net, model_params, folder,
                     *, learning_rate=1e-4, e_patience=10, min_acc=0., n_epochs=100,
                     weight_decay=.001, run_metadata=None):
    """Select the four-class checkpoint with minimum validation cross-entropy."""
    if n_epochs < 1 or e_patience < 1 or min_acc < 0:
        raise ValueError('Invalid training settings')
    if int(model_params['model_noClasses'][0]) != 4:
        raise ValueError('Expected four output logits')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    net = net.to(device)
    criterion = OligoClassificationLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate, weight_decay=weight_decay, amsgrad=True)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=.4)
    params = {key: [v.item() if hasattr(v, 'item') else v for v in model_params[key]] for key in model_params}
    best, stale, rows, start = float('inf'), 0, [], time.time()
    checkpoint = folder / 'best_checkpoint.pt'
    for epoch in range(n_epochs):
        train_loss, train_accuracy = _epoch(device, train_loader, net, criterion, optimizer)
        val_loss, val_accuracy = _epoch(device, validation_loader, net, criterion)
        scheduler.step()
        rows.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss,
                         train_accuracy=train_accuracy, validation_accuracy=val_accuracy,
                         elapsed_minutes=(time.time() - start) / 60))
        previous = best
        if val_loss < best:
            best = val_loss
            torch.save(dict(epoch=epoch, model_state_dict=net.state_dict(), model_params=params,
                            run_metadata=run_metadata or {}, task='oligomer_classification',
                            validation_loss=best), checkpoint)
        stale = 0 if val_loss < previous - min_acc else stale + 1
        pd.DataFrame(rows).to_csv(folder / 'training_history.csv', index=False)
        print(f'Epoch {epoch + 1}: train_loss={train_loss:.6g}, val_loss={val_loss:.6g}, val_accuracy={val_accuracy:.4f}', flush=True)
        if stale >= e_patience:
            break
    net.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)['model_state_dict'])
    net.eval()
    return net, pd.DataFrame(rows)
