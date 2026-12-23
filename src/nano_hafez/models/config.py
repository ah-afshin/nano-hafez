from dataclasses import dataclass


@dataclass
class GPTConfig:
    # I do acknowledge that the following settings allow non-standard and unusual GPTs
    # but for the sake of flexibility i decided to keep it this way.
    n_embed: int
    n_heads: int
    block_size: int # context window
    vocab_size: int

    head_size: int # in standard GPTs, d_head is a property s.t. n_embed/n_head
    projection: bool # with a projection, head size can be anything though
    
    # ff_hidden is mlp_ratio*n_embed
    # and the mlp_ratio is 4 in most transformers
    ff_hidden: int
    n_layers: int

    # all the following dropouts are the same in karpathy's nanoGPT
    ff_dropout: float
    embd_dropout: float
    attn_dropout: float
    residual_dropout: float

    block_ln_bias: bool
    final_ln_bias: bool
    qkv_bias: bool # q, k, v matrices can also have weights
    proj_bias: bool|None # in case we had a projection layer in mhsa (std impl does have that btw)
    mlp_bias: bool
    head_bias: bool
