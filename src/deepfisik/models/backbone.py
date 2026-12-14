"""Transformer graph encoder and quantile pooling shared by both tasks."""
import torch
import torch.nn.functional as F
from torch.nn import Linear, BatchNorm1d, ModuleList
from torch_geometric.nn import TransformerConv, QuantileAggregation

from deepfisik.models.encoders import nodeEncoder, edgeEncoder
from deepfisik.models.decoders import edgeDecoder


class GraphBackbone(torch.nn.Module):
    def __init__(self, model_params):
        super().__init__()
        node_size = int(model_params["node_model_embedding_size"][0])
        edge_size = int(model_params["edge_model_embedding_size"][0])
        attention_size = int(model_params["model_attention_head_dimension"][0])
        self.output_size = node_size // 4
        self.n_heads = int(model_params["model_attention_heads"][0])
        self.n_layers = int(model_params["model_layers"][0])
        attention_dropout = float(model_params["model_attention_dropout_rate"][0])
        self.layer_dropout_rate = float(model_params["model_layer_dropout_rate"][0])
        edge_dim = int(model_params["model_edge_dim"][0])
        feature_size = int(model_params["model_feature_size"][0])
        if node_size < 4 or node_size > attention_size or self.n_layers < 0:
            raise ValueError("Require 4 <= node embedding <= attention dimension and layers >= 0")
        if self.n_heads < 1 or attention_size % self.n_heads:
            raise ValueError("Attention dimension must be divisible by number of heads")
        if node_size < feature_size or edge_size < edge_dim:
            raise ValueError("Embedding size must accommodate input feature dimensions")
        self.node_encode = nodeEncoder(feature_size, node_size)
        self.edge_encode = edgeEncoder(edge_dim, edge_size)
        self.conv1 = TransformerConv(node_size, attention_size // self.n_heads,
                                     heads=self.n_heads, dropout=attention_dropout, edge_dim=edge_size)
        self.transf1 = Linear(attention_size, attention_size)
        self.bn1 = BatchNorm1d(attention_size)
        self.conv_layers, self.transf_layers, self.bn_layers = ModuleList(), ModuleList(), ModuleList()
        self.pooling_layers = ModuleList()
        for _ in range(self.n_layers):
            self.conv_layers.append(TransformerConv(attention_size, attention_size // self.n_heads,
                                                    heads=self.n_heads, dropout=attention_dropout,
                                                    edge_dim=edge_size))
            self.transf_layers.append(Linear(attention_size, attention_size))
            self.bn_layers.append(BatchNorm1d(attention_size))
        self.edge_decode = edgeDecoder(edge_dim, edge_size)
        # Keep the existing backbone dimensions; this version trains a new model.
        self.linear0 = Linear(attention_size * 9, node_size * 4)
        self.linear4_2 = Linear(node_size * 4, node_size * 2)
        self.linear1 = Linear(node_size * 2, node_size)
        self.linear2 = Linear(node_size, node_size // 2)
        self.linear3 = Linear(node_size // 2, node_size // 4)

    def features(self, x, edge_index, edge_attr, batch_index, device):
        x = self.node_encode(x)
        edge_attr = self.edge_encode(edge_attr)
        x = self.bn1(F.gelu(self.transf1(self.conv1(x, edge_index, edge_attr))))
        for conv, transform, bn in zip(self.conv_layers, self.transf_layers, self.bn_layers):
            x = bn(F.gelu(transform(conv(x, edge_index, edge_attr))))
        pooled = QuantileAggregation([.1, .2, .3, .4, .5, .6, .7, .8, .9]).to(device)(x, batch_index)
        u = F.gelu(self.linear0(pooled))
        u = F.gelu(self.linear4_2(u))
        u = F.gelu(self.linear1(u))
        u = F.gelu(self.linear2(u))
        u = F.gelu(self.linear3(u))
        return x, self.edge_decode(edge_attr), u, pooled
