import torch
from torch import nn
import torch.nn.functional as F
from typing_extensions import Optional,Union,Tuple
import math

def scaled_dot_product_attention(Q:torch.Tensor,K:torch.Tensor,V:torch.Tensor,mask:Union[torch.Tensor,None]) -> Tuple[torch.Tensor,torch.Tensor]:
    batch_size, h, max_seq_len, embedding_dim = Q.shape
    attention_weights = Q.matmul(K.transpose(-2,-1)) / math.sqrt(embedding_dim)
    if mask is not None:
        attention_weights = attention_weights.masked_fill(mask == 0, float("-1e7"))
    attention_weights = torch.softmax(attention_weights,dim=-1)
    attention_score = attention_weights.matmul(V)
    return (attention_score,attention_weights)

def create_attention_mask(src_input_ids, src_padding_idx) -> torch.Tensor:
    # src_input_ids shape => batch_size x max_seq_len
    # output shape => batch_size x 1 x 1 x max_seq_len
    return (src_input_ids != src_padding_idx).unsqueeze(1).unsqueeze(2).to(device=src_input_ids.device)

def create_causal_mask(attention_mask) -> torch.Tensor:
    _,_,_,seq_len = attention_mask.shape
    return torch.tril(torch.ones(seq_len,seq_len,dtype=torch.long)).unsqueeze(0).unsqueeze(1).to(device=attention_mask.device)

def create_decoder_mask(src_input_ids, src_padding_idx) -> torch.Tensor:
    attention_mask = create_attention_mask(src_input_ids=src_input_ids,src_padding_idx=src_padding_idx)
    causal_mask = create_causal_mask(attention_mask)
    return attention_mask & causal_mask

def create_position_ids(attention_mask):
    position_ids = attention_mask.cumsum(dim=-1) - 1
    position_ids[attention_mask == 0] = 0
    return position_ids