import torch
from torch import nn
import torch.nn.functional as F
from gpt1_sublayers import LearnedPositionalEmbedding,MultiHeadSelfAttention,LayerNorm,PositionwiseFeedForwardNeuralNetwork

class GPT1_DecoderLayer(nn.Module):
    def __init__(self,embedding_dim, h, inner_dim,dropout_prob):
        super().__init__()
        # self.lpe = LearnedPositionalEmbedding(vocab_size=vocab_size,max_seq_len=max_seq_len,embedding_dim=embedding_dim,padding_idx=padding_idx)
        self.mhsa = MultiHeadSelfAttention(embedding_dim=embedding_dim,h=h)
        self.norm1_mhsa = LayerNorm(embedding_dim=embedding_dim)
        self.ffn = PositionwiseFeedForwardNeuralNetwork(embedding_dim=embedding_dim,inner_dim=inner_dim)
        self.norm2_ffn = LayerNorm(embedding_dim=embedding_dim)
        self.dropout = nn.Dropout(p=dropout_prob)
    def forward(self,input, mask=None):
        # Dropout is add to the residual
        # Dropout is also added to the attention output
        # residual, embedding, and attention dropouts with a rate of 0.1 for regularization.
        # Thus i have decider to put only 1 dropout layer here to reuse it on all the layers
        # the original paper also dropout the output of each sub layer, I suppose they do it for the GPT1 architecture too

        # Sublayer 1
        mhsa_output = self.mhsa(decoder_input=input,mask=mask)
        norm1_mhsa_input = self.dropout(mhsa_output) + input
        sublayer1_output = self.norm1_mhsa(input=norm1_mhsa_input)

        # Sublayer 2
        ffn_output = self.ffn(input=sublayer1_output)
        norm2_ffn_input = self.dropout(ffn_output) + sublayer1_output
        sublayer2_output = self.norm2_ffn(input=norm2_ffn_input)

        return sublayer2_output
    def kv_forward(self,input, K_cache = None, V_cache = None, mask=None):
        # Dropout is add to the residual
        # Dropout is also added to the attention output
        # residual, embedding, and attention dropouts with a rate of 0.1 for regularization.
        # Thus i have decider to put only 1 dropout layer here to reuse it on all the layers
        # the original paper also dropout the output of each sub layer, I suppose they do it for the GPT1 architecture too

        # Sublayer 1
        mhsa_output,K_cache_output,V_cache_output = self.mhsa.kv_forward(input=input,K_cache=K_cache,V_cache=V_cache,mask=mask)
        norm1_mhsa_input = self.dropout(mhsa_output) + input
        sublayer1_output = self.norm1_mhsa(input=norm1_mhsa_input)

        # Sublayer 2
        ffn_output = self.ffn(input=sublayer1_output)
        norm2_ffn_input = self.dropout(ffn_output) + sublayer1_output
        sublayer2_output = self.norm2_ffn(input=norm2_ffn_input)

        return sublayer2_output,K_cache_output,V_cache_output
