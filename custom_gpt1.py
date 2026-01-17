import torch
from torch import nn
import torch.nn.functional as F
from gpt1_layer import GPT1_DecoderLayer
from gpt1_sublayers import LearnedPositionalEmbedding


# This model is wrong due to no weight tying
# In the original code in tensor flow in this link https://github.com/openai/finetune-transformer-lm/blob/master/train.py, 
# we can see lm_logits = tf.matmul(lm_h, we, transpose_b=True)
# where we is the embedding matrix,
# we confirmed that it is the embedding matrix as it used embed(X,we) where it uses tf.gather which is gather the indice at that position
# we porbabilyt need to return the We
# then logits = final_output @ token_embedding.weight.T

class Custom_GPT1(nn.Module):
    def __init__(self,embedding_dim,vocab_size,h,n,max_seq_len,inner_dim,dropout_prob,padding_idx):
        super().__init__()
        self.gpt1 = nn.ModuleList([GPT1_DecoderLayer(embedding_dim=embedding_dim,h=h,inner_dim=inner_dim,dropout_prob=dropout_prob) for _ in range(n)])
        self.lpe = LearnedPositionalEmbedding(vocab_size=vocab_size,max_seq_len=max_seq_len,embedding_dim=embedding_dim,padding_idx=padding_idx)
        self.dropout = nn.Dropout(p=dropout_prob)
        self.linear = nn.Linear(embedding_dim,vocab_size)
    def forward(self,input,position_ids,mask=None):
        # Get the Embeddings of each token and drop out
        decoder_input = self.lpe(src_input_ids=input,position_ids=position_ids)
        output = self.dropout(decoder_input)
        for layer in self.gpt1:
            output = layer(input=output,mask=mask)
        final_output = self.linear(output)
        return final_output
    
    def kv_forward(self,input,position_ids,K_cache,V_cache,mask=None):
        # Get the Embeddings of each token and drop out
        decoder_input = self.lpe(src_input_ids=input,position_ids=position_ids)
        output = self.dropout(decoder_input)
        for i,layer in enumerate(self.gpt1):
            output,K_cache_i,V_cache_i = layer.kv_forward(input=output,K_cache=K_cache[i],V_cache=V_cache[i],mask=mask)
            K_cache[i] = K_cache_i
            V_cache[i] = V_cache_i
            
        final_output = self.linear(output)
        return final_output,K_cache,V_cache