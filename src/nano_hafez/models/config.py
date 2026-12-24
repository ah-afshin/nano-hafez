from dataclasses import dataclass
from typing import Optional



@dataclass(frozen=True) # config shouldn't change
class GPTConfig:
    # I do acknowledge that the following settings allow non-standard and unusual GPTs
    # but for the sake of flexibility i decided to keep it this way.
    n_embed: int
    n_heads: int
    block_size: int # context window
    vocab_size: int
    
    mlp_activ_func: str
    
    # and about the initialization
    # not implmnted yet
    tie_weights: bool
    init_method: str
    init_std: float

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

    negative_slope: Optional[float]=None # for leaky_relu
    ln_eps: Optional[float]=1e-5

    def __post_init__(self):
        # here we only check things that may have been loaded from an incorrect config not everything.
        # things that a future user might enter incorrectly should ideally be validated in the class itself
        # so that the problem is still caught even if loading was not done through this config class.
        positive_fields = {
            'n_embed': self.n_embed,
            'n_heads': self.n_heads,
            'block_size': self.block_size,
            'vocab_size': self.vocab_size,
            'head_size': self.head_size,
            'ff_hidden': self.ff_hidden,
            'n_layers': self.n_layers,
        }
        dropouts = {
            'ff_dropout': self.ff_dropout,
            'embd_dropout': self.embd_dropout,
            'attn_dropout': self.attn_dropout,
            'residual_dropout': self.residual_dropout,
        }

        for k,v in positive_fields.items():
            if v<=0:
                raise ValueError(f'field {k} must be positive')
        for k,v in dropouts.items():
            if v<0 or v>=1:
                raise ValueError(f'wrong dropout wieght for {k}')
        if self.mlp_activ_func == 'leaky_relu':
            if self.negative_slope is None:
                raise ValueError('negative_slope is a required field for leaky_relu')
