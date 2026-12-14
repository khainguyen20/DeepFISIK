"""Original linear DC-first heads for historical point-prediction checkpoints."""
from torch.nn import Linear

from deepfisik.data.interaction_labels import INTERACTION_FIELDS
from deepfisik.models.backbone import GraphBackbone


class LegacyRegressor(GraphBackbone):
    @property
    def targets(self):
        return ("DC",) + INTERACTION_FIELDS[self.state] + ("RD", "LF")

    def __init__(self, model_params):
        super().__init__(model_params)
        for name in self.targets:
            setattr(self, name + "Out", Linear(self.output_size, 1))

    def forward(self, x, edge_index=None, edge_attr=None, batch_index=None, device=None):
        if edge_index is None:
            graph = x
            x, edge_index, edge_attr = graph.x, graph.edge_index.long(), graph.edge_attr
            batch_index, device = graph.batch, graph.x.device
        nodes, edges, hidden, _ = self.features(x, edge_index, edge_attr, batch_index, device)
        return (nodes, edges, hidden, *(getattr(self, name + "Out")(hidden) for name in self.targets))


class GNNDimer(LegacyRegressor):
    state = "dimer"


class GNNTrimer(LegacyRegressor):
    state = "trimer"


class GNNTetramer(LegacyRegressor):
    state = "tetramer"
