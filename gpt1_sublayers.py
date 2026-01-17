import torch
from torch import nn
import torch.nn.functional as F
from gpt1_utils import scaled_dot_product_attention,create_attention_mask

class LearnedPositionalEmbedding(nn.Module):
    def __init__(self,vocab_size,max_seq_len,embedding_dim,padding_idx):
        super().__init__()
        self.we_tkn_embedding = nn.Embedding(num_embeddings=vocab_size,embedding_dim=embedding_dim,padding_idx=padding_idx)
        self.wp_pos_embedding = nn.Embedding(num_embeddings=max_seq_len,embedding_dim=embedding_dim)
        # self.dropout = nn.Dropout(p=dropout_prob)
    def forward(self,src_input_ids,position_ids):
        # output = self.dropout(self.we_tkn_embedding(src_input_ids) + self.wp_pos_embedding(position_ids))
        # print(self.we_tkn_embedding(src_input_ids))
        # print(self.wp_pos_embedding(position_ids))
        output = self.we_tkn_embedding(src_input_ids) + self.wp_pos_embedding(position_ids)
        return output
    
class MultiHeadSelfAttention(nn.Module):
    def __init__(self,embedding_dim,h):
        super().__init__()
        self.linear_qkv = nn.Linear(embedding_dim,embedding_dim*3)
        self.linear_o = nn.Linear(embedding_dim,embedding_dim)        
        self.h = h
        assert embedding_dim % h == 0, "Embedding not divisible by number of heads"
    def forward(self, decoder_input: torch.Tensor, mask=None):
        QKV = self.linear_qkv(decoder_input)
        Q,K,V = torch.chunk(QKV,3,dim=-1)
        batch_size, max_seq_len, embedding_dim = Q.shape
        Q = Q.reshape(batch_size, max_seq_len, self.h, embedding_dim // self.h).permute(0,2,1,3)
        K = K.reshape(batch_size, max_seq_len, self.h, embedding_dim // self.h).permute(0,2,1,3)
        V = V.reshape(batch_size, max_seq_len, self.h, embedding_dim // self.h).permute(0,2,1,3)
        attention_score,attention_weights = scaled_dot_product_attention(Q,K,V,mask=mask)
        concat_head_mhsa_input = attention_score.permute(0,2,1,3).reshape(batch_size,max_seq_len,embedding_dim)
        mhsa_output = self.linear_o(concat_head_mhsa_input)
        return mhsa_output
    def kv_forward(self,input:torch.Tensor,K_cache:torch.Tensor, V_cache:torch.Tensor, mask=None):
        # Linear Project
        QKV = self.linear_qkv(input)
        Q,K,V = torch.chunk(QKV,3,dim=-1)
        batch_size , max_seq_len , embedding_dim = Q.shape 
        Q = Q.reshape(batch_size,max_seq_len,self.h, embedding_dim // self.h).permute(0,2,1,3)
        K = K.reshape(batch_size,max_seq_len,self.h, embedding_dim // self.h).permute(0,2,1,3)
        V = V.reshape(batch_size,max_seq_len,self.h, embedding_dim // self.h).permute(0,2,1,3)

        # Cache shape
        # batch_size x h x max_seq_len * 2 x embedding // h 
        # we chunk into K = batch_size x h x max_seq_len x embedding //h 

        # I dont know if torch.concat works with empty tensors thus, we just create an empty tensor of the same dimensions
        if K_cache is None:
            K_cache = K.new_empty(batch_size,self.h,0,embedding_dim // self.h)
        if V_cache is None:
            V_cache = V.new_empty(batch_size,self.h,0,embedding_dim // self.h)
        K_cache = torch.concat([K_cache,K],dim=-2)
        V_cache = torch.concat([V_cache,V],dim=-2)
        attention_score, attention_weights = scaled_dot_product_attention(Q=Q,K=K_cache,V=V_cache,mask=mask)
        concat_head_mhsa_input = attention_score.permute(0,2,1,3).reshape(batch_size,max_seq_len,embedding_dim)
        mhsa_output = self.linear_o(concat_head_mhsa_input)
        return mhsa_output,K_cache,V_cache
        
        # return mhsa_output
    
class LayerNorm(nn.Module):
    def __init__(self,embedding_dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1,1,embedding_dim))
        self.beta = nn.Parameter(torch.zeros(1,1,embedding_dim))
        self.eps = 1e-5
    def forward(self,input:torch.Tensor):
        mean = input.mean(dim=-1,keepdim=True)
        var = input.var(dim=-1,keepdim=True)
        standardised_input = (input - mean) / torch.sqrt(var + self.eps)
        output = self.gamma * standardised_input + self.beta
        return output

class PositionwiseFeedForwardNeuralNetwork(nn.Module):
    def __init__(self,embedding_dim,inner_dim):
        super().__init__()
        self.linear1 = nn.Linear(embedding_dim,inner_dim)
        self.linear2 = nn.Linear(inner_dim,embedding_dim)
        self.gelu = nn.GELU()
    def forward(self,input:torch.Tensor):
        linear1_output = self.gelu(self.linear1(input))
        output = self.linear2(linear1_output)
        return output

