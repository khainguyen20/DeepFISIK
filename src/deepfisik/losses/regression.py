"""Sum of equally weighted MSE losses in the encoded target units."""
import torch


class MultiMSE(torch.nn.Module):
    def __init__(self, num_targets):
        super().__init__()
        self.num_targets = num_targets
        self.mse = torch.nn.MSELoss()

    def forward(self, true, pred):
        if len(true) != self.num_targets or len(pred) != len(true):
            raise ValueError("Expected one prediction per target")
        for y, yhat in zip(true, pred):
            if y.shape != yhat.shape:
                raise ValueError(f"Target/prediction shape mismatch: {y.shape} / {yhat.shape}")
        losses = tuple(self.mse(y, yhat) for y, yhat in zip(true, pred))
        return (*losses, sum(losses))
