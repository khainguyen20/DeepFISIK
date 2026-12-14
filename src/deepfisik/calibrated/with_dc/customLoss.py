"""Sum of five equally weighted MSE losses in the encoded target units."""
import torch
from deepfisik.calibrated.with_dc.regressionTargets import TARGETS


class MultiMSE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = torch.nn.MSELoss()

    def forward(self, true, pred):
        if len(true) != len(TARGETS) or len(pred) != len(TARGETS):
            raise ValueError(f"Regression requires {', '.join(TARGETS)}, in that order")
        for y, yhat in zip(true, pred):
            if y.shape != yhat.shape:
                raise ValueError(f"Target/prediction shape mismatch: {y.shape} / {yhat.shape}")
        losses = tuple(self.mse(y, yhat) for y, yhat in zip(true, pred))
        return (*losses, sum(losses))
