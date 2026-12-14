"""Regression heads in the experiment's physical-target order."""
from torch.nn import Linear, functional as F

from deepfisik.data.regression_schema import RegressionSpec
from .backbone import GraphBackbone


class RegressionGNN(GraphBackbone):
    def __init__(self, model_params, spec=RegressionSpec()):
        super().__init__(model_params)
        self.spec = spec
        for head in spec.head_names:
            setattr(self, head, Linear(self.output_size, 1))

    def forward(self, x, edge_index, edge_attr, batch_index, device, return_embeddings=False):
        nodes, edges, hidden, pooled = self.features(x, edge_index, edge_attr, batch_index, device)
        predictions = []
        for name, head in zip(self.spec.targets, self.spec.head_names):
            value = getattr(self, head)(hidden)
            predictions.append(F.softplus(value) if name == "DC" else value)
        outputs = (nodes, edges, hidden, *predictions)
        return outputs + (pooled,) if return_embeddings else outputs
