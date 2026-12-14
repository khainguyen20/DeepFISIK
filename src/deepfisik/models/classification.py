"""Oligomer classifier with optional pooled graph representations."""
from torch.nn import Linear

from .backbone import GraphBackbone


class GNNOligo(GraphBackbone):
    def __init__(self, model_params):
        super().__init__(model_params)
        classes = int(model_params["model_noClasses"][0])
        if classes < 2:
            raise ValueError("At least two classes are required")
        self.noClasses = classes
        self.out = Linear(self.output_size, 1 if classes == 2 else classes)

    def forward(self, x, edge_index, edge_attr, batch_index, device, return_embeddings=False):
        nodes, edges, hidden, pooled = self.features(x, edge_index, edge_attr, batch_index, device)
        outputs = (nodes, edges, self.out(hidden))
        return outputs + (pooled,) if return_embeddings else outputs
