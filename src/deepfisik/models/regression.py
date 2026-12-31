"""One regression head per physical target in the selected oligomer state."""
from torch.nn import Linear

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
        outputs = (nodes, edges, hidden, *(getattr(self, name)(hidden) for name in self.spec.head_names))
        return outputs + (pooled,) if return_embeddings else outputs
