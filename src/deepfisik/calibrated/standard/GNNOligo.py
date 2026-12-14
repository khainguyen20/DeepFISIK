import torch
import torch.nn.functional as F
from torch.nn import Linear, BatchNorm1d, ModuleList, GELU
from torch_geometric.nn import TransformerConv, TopKPooling, GATv2Conv
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
from torch_geometric.nn import QuantileAggregation
from torch.nn import Sigmoid, Softmax
from deepfisik.models.encoders import nodeEncoder, edgeEncoder
from deepfisik.models.decoders import edgeDecoder

class GNNOligo(torch.nn.Module):
    def __init__(self, model_params):
        super(GNNOligo, self).__init__()
        node_embedding_size = model_params["node_model_embedding_size"][0] # size of node embeddings
        edge_model_embedding_size = model_params["edge_model_embedding_size"][0] # size of edge embeddings
        n_heads = model_params["model_attention_heads"][0] # number of heads
        attention_size = model_params["model_attention_head_dimension"][0] # size of attention head
        self.n_layers = model_params["model_layers"][0] # number of layers
        attention_dropout_rate = model_params["model_attention_dropout_rate"][0] # dropout rate for attention mechanism
        top_k_ratio = model_params["model_top_k_ratio"][0]
        self.top_k_every_n = model_params["model_top_k_every_n"][0]
        edge_dim = model_params["model_edge_dim"][0] # number of edge features
        feature_size = model_params["model_feature_size"][0] # number of dimensions of node features
        batch_size = model_params["model_batch_size"][0] # batch
        laplacian_size = model_params["model_laplacian"][0] # number of eigenvectors
        noClasses = model_params["model_noClasses"][0]
        #out_node_features = model_params["out_node_features"][0]

        self.n_heads = n_heads # number of attention heads
        self.layer_dropout_rate = model_params["model_layer_dropout_rate"][0]

        self.noClasses = noClasses

        #self.q = torch.nn.Parameter(torch.Tensor([.1, .2, .3, .4, .5, .6, .7, .8, .9]), requires_grad=False)

        if node_embedding_size > attention_size:
            raise ValueError("Attention dimension must be >= node embedding dimension")
        if n_heads < 1 or attention_size % n_heads:
            raise ValueError("Attention dimension must be divisible by number of heads")
        if noClasses < 2:
            raise ValueError("At least two classes are required")

        self.conv_layers = ModuleList([])
        self.transf_layers = ModuleList([])
        self.pooling_layers = ModuleList([])
        self.bn_layers = ModuleList([])

        # Transformation layer

        self.node_encode = nodeEncoder(feature_size,node_embedding_size)
        self.edge_encode = edgeEncoder(edge_dim,edge_model_embedding_size)
        self.conv1 = TransformerConv(int(node_embedding_size),
                                    int(attention_size/n_heads),
                                    heads=n_heads,
                                    dropout=attention_dropout_rate,
                                    edge_dim=edge_model_embedding_size
                                    )

        self.transf1 = Linear(attention_size, attention_size)
        self.bn1 = BatchNorm1d(attention_size)

        # Other layers
        for i in range(self.n_layers):
            self.conv_layers.append(TransformerConv(int(attention_size),
                                                    int(attention_size/n_heads),
                                                    heads=n_heads,
                                                    dropout=attention_dropout_rate,
                                                    edge_dim=edge_model_embedding_size
                                                    ))

            self.transf_layers.append(Linear(attention_size, attention_size))
            self.bn_layers.append(BatchNorm1d(attention_size))
            # if i % self.top_k_every_n == 0:
            #     self.pooling_layers.append(TopKPooling(embedding_size, ratio=top_k_ratio))

        self.edge_decode = edgeDecoder(edge_dim, edge_model_embedding_size)
        # Linear layers

        self.linear0 = Linear(attention_size*9, node_embedding_size*4)
        #self.bn2 = BatchNorm1d(node_embedding_size*4)
        self.linear4_2 = Linear(node_embedding_size*4, node_embedding_size*2)
        #self.bn3 = BatchNorm1d(node_embedding_size*2)
        self.linear1 = Linear(node_embedding_size*2, node_embedding_size)
        #self.bn4 = BatchNorm1d(node_embedding_size)
        self.linear2 = Linear(node_embedding_size, int(node_embedding_size/2))
        #self.bn5 = BatchNorm1d(int(node_embedding_size/2))
        self.linear3 = Linear(int(node_embedding_size/2), int(node_embedding_size/4))
        #self.bn6 = BatchNorm1d(int(node_embedding_size/4))
        if noClasses == 2:
            self.out = Linear(int(node_embedding_size/4), 1)
        elif noClasses > 2:
            self.out = Linear(int(node_embedding_size/4), noClasses)


    def forward(self, x, edge_index,edge_attr, batch_index, device, return_embeddings=False):
        """Return original (nodes, edges, logits), optionally plus pooled features.

        Logits are unnormalized. No state_dict keys or learned dimensions change.
        The optional fourth tensor is immediately after quantile pooling.
        """
        #Initial transformation
        x = self.node_encode(x)
        edge_attr = self.edge_encode(edge_attr)
        x = self.conv1(x, edge_index, edge_attr)
        x = torch.nn.functional.gelu(self.transf1(x))
        x = self.bn1(x)

        # Holds the intermediate graph representations
        global_representation = []

        for i in range(self.n_layers):
            x = self.conv_layers[i](x, edge_index, edge_attr)
            x = torch.nn.functional.gelu(self.transf_layers[i](x))
            x = self.bn_layers[i](x)
            # Always aggregate last layer
            # if i % self.top_k_every_n == 0 or i == self.n_layers:
                # x , edge_index, edge_attr, batch_index, _, _ = self.pooling_layers[int(i/self.top_k_every_n)](
                #     x, edge_index, edge_attr, batch_index
                #     )

        # Add current representation
        #global_representation.append(torch.cat([gmp(x, batch_index), gap(x, batch_index)], dim=1))

        q = [.1, .2, .3, .4, .5, .6, .7, .8, .9]
        quantiles = QuantileAggregation(q).to(device)
        global_representation.append(quantiles(x,batch_index))
        #global_representation.append(gap(x, batch_index))
        #summing over all graphs in batch
        u = sum(global_representation)
        pooled_embedding = u



        # Output block
        # can put batch norm layers after GELU layers
        u = torch.nn.functional.gelu(self.linear0(u))
        #u = self.bn2(u)
        #u = F.dropout(u, p=self.layer_dropout_rate, training=self.training)
        u = torch.nn.functional.gelu(self.linear4_2(u))
        #u = self.bn3(u)
        #u = F.dropout(u, p=self.layer_dropout_rate, training=self.training)
        u = torch.nn.functional.gelu(self.linear1(u))
        #u = self.bn4(u)
        #u = F.dropout(u, p=self.layer_dropout_rate, training=self.training)
        u = torch.nn.functional.gelu(self.linear2(u))
        #u = self.bn5(u)
        #gelu1 = u
        #u = F.dropout(u, p=self.layer_dropout_rate, training=self.training)
        u = torch.nn.functional.gelu(self.linear3(u))
        #u = self.bn6(u)
        #gelu2 = u
        #u = F.dropout(u, p=self.layer_dropout_rate, training=self.training)
        #u = self.linear4(u)
        if self.noClasses == 2:
            u = self.out(u)
        elif self.noClasses > 2:
            u = self.out(u)
        #DC = torch.nn.functional.relu(self.DCOut(u))
        #AP = torch.nn.functional.relu(self.APOut(u))
        #DR = torch.nn.functional.relu(self.DROut(u))
        edge_attr = self.edge_decode(edge_attr)
        outputs = (x, edge_attr, u)
        return outputs + (pooled_embedding,) if return_embeddings else outputs
