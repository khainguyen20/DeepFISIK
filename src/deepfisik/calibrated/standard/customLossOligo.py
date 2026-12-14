"""Classification losses: the four-class workflow uses raw-logit cross entropy."""
import torch


class OligoClassificationLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_entropy = torch.nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        if logits.ndim != 2 or logits.shape[1] != 4:
            raise ValueError('Expected four logits: monomers, dimers, trimers, tetramers')
        if targets.ndim != 1 or len(targets) != len(logits):
            raise ValueError('Expected one integer class ID per graph')
        if not torch.isfinite(targets).all() or not torch.equal(targets, targets.long()):
            raise ValueError('Class IDs must be finite integers')
        if ((targets < 0) | (targets > 3)).any():
            raise ValueError('Class IDs must be from 0 through 3')
        return self.cross_entropy(logits, targets.long())


class BCE(torch.nn.Module):
    """Original probability-based BCE interface, retained for external callers.

    This is NOT used by the four-class classifier. Do not pass raw logits here.
    """
    def __init__(self):
        super().__init__()
        self.bce = torch.nn.BCELoss()

    def forward(self, true, pred):
        return self.bce(pred, true)
