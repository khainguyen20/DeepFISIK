"""Equal-weight MSE in the original scaled target units; no DC loss."""
import torch


class MultiMSE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = torch.nn.MSELoss()

    def forward(self, true, pred):
        if len(true) != 4 or len(pred) != 4:
            raise ValueError("Regression requires AP2, DR2, RD, LF, in that order")
        for y, yhat in zip(true, pred):
            if y.shape != yhat.shape:
                raise ValueError(f"Target/prediction shape mismatch: {y.shape} / {yhat.shape}")
        losses = tuple(self.mse(y, yhat) for y, yhat in zip(true, pred))
        return (*losses, sum(losses))
