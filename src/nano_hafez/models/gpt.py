import torch as pt
from torch import nn
from torch.nn import functional as F

from .config import GPTConfig



class LayerNorm(nn.Module):
    # LayerNorm but with optional bias
    # i saw this on Andrej Karpathy's nanoGPT repo
    def __init__(self, ndim: int, eps:float=1e-5, bias:bool=True):
        # bias is True by default so our interface will be similar to pytorch
        super().__init__()
        self.eps = eps
        # this initialization (w=1, b=0) was implemented in nanoGPT repo
        # and maks sense, so i kept it hardcoded.
        # i think now it's the only thing that can't be modified in config :)
        self.weight = nn.Parameter(pt.ones(ndim))
        self.bias = nn.Parameter(pt.zeros(ndim)) if bias else None

    def forward(self, input: pt.Tensor) -> pt.Tensor:
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, eps=self.eps)


class CausalSelfAttention(nn.Module):
    # this is a single attention head
    def __init__(self, config:GPTConfig):
        # in karpathy's model this was the case that head_size=n_embed/n_heads
        # but that's not always the case, and i wanted to keep my code general.
        super().__init__()
        self.query = nn.Linear(config.n_embed, config.head_size, bias=config.qkv_bias)
        self.key = nn.Linear(config.n_embed, config.head_size, bias=config.qkv_bias)
        self.value = nn.Linear(config.n_embed, config.head_size, bias=config.qkv_bias)

        self.dropout = nn.Dropout(config.attn_dropout)
        self.scale = config.head_size**-0.5 # 1/sqrt(d_k)
        self.register_buffer('tril', pt.tril(pt.ones(config.block_size, config.block_size)), persistent=False)

    def forward(self, x:pt.Tensor) -> pt.Tensor:
        B, T, C = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # out = F.softmax(((q@k.transpose(-2, -1))*self.scale).masked_fill(self.tril[:T,:T]==0,float('-inf')), dim=-1)@v
        att = (q @ k.transpose(-2, -1)) * self.scale
        att = att.masked_fill(
            # we could use block_size instead of T, but then it couldn't get inputs less than block_size
            self.tril[:T, :T]==0,
            float('-inf') # mask feauture tokens with -inf so it doesn't count on sonftmax
        )
        att = self.dropout(F.softmax(att, dim=-1))
        return att @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, config:GPTConfig):
        # assert (config.n_embed % config.n_heads) == 0
        # assert config.head_size == (config.n_embed%config.n_heads)
        # # in karpathy's model this was the case that head_size=n_embed/n_heads
        # # but that's not always the case, and i wanted to keep my code general.
        super().__init__()
        self.heads = nn.ModuleList([CausalSelfAttention(config) for _ in range(config.n_heads)])
        if config.projection:
            self.project = nn.Linear(config.head_size*config.n_heads, config.n_embed, bias=config.proj_bias)
        else:
            assert (config.head_size*config.n_heads) == config.n_embed
            self.project = None
        self.dropout = nn.Dropout(config.residual_dropout)

    def forward(self, x:pt.Tensor) -> pt.Tensor:
        out = pt.cat([h(x) for h in self.heads], dim=-1) # concatenate on embed dim
        if self.project is not None:
            out = self.project(out)
        return self.dropout(out)


class MLP(nn.Module):
    # a fully connected net
    def __init__(self, config:GPTConfig):
        super().__init__()
        ACTIVATION_REGISTRY = {
            'relu': lambda cnfg: nn.ReLU(),
            'gelu': lambda cnfg: nn.GELU(),
            'silu': lambda cnfg: nn.SiLU(),
            'leaky_relu': lambda cnfg: nn.LeakyReLU(cnfg.negative_slope),
        }

        self.net = nn.Sequential(
            nn.Linear(config.n_embed, config.ff_hidden, config.mlp_bias),
            ACTIVATION_REGISTRY[config.mlp_activ_func](config), # activation func
            nn.Linear(config.ff_hidden, config.n_embed, config.mlp_bias),
            nn.Dropout(config.ff_dropout)
        )

    def forward(self, x:pt.Tensor) -> pt.Tensor:
        return self.net(x)


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.layer_norm_1 = LayerNorm(config.n_embed, eps=config.ln_eps, bias=config.block_ln_bias)
        self.self_attention = MultiHeadAttention(config)
        self.layer_norm_2 = LayerNorm(config.n_embed, eps=config.ln_eps, bias=config.block_ln_bias)
        self.feedforward = MLP(config)

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        # we got two layers of normalization and two residual connections here
        # also, i've been told that using inplace addition (meaning +=) is not safe in pytorch
        # as it might not be copetible with Autograd.
        x = x + self.self_attention(self.layer_norm_1(x))
        x = x + self.feedforward(self.layer_norm_2(x))
        return x


class GPT(nn.Module):
    def _init_weights(self, module:nn.Module):
        std = self.config.init_std
        
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

        # else:
        #     # notice that we dont initialize the LayerNorm module here
        #     # as it has its initialization settings built in
        #     # also layers such as activation funcs etc. are not touched by initialization
        #     pass

    def _init_residual_projection(self):
        # only for nanoGPT style initialization
        if self.config.init_method!='nanogpt':
            return

        # standard diviation here is std/sqrt(2*n_layers)
        # in nanoGPT repo std was 0.02 and it was hardcoded
        std = self.config.init_std/((2*self.config.n_layers)**0.5)
        
        for block in self.blocks:
            # attention output projection init
            if block.self_attention.project is not None:
                nn.init.normal_(block.self_attention.project.weight, mean=0.0, std=std)

            # mlp output projection (feedforward last layer)
            mlp_proj = block.feedforward.net[2]
            nn.init.normal_(mlp_proj.weight, mean=0.0, std=std)

    def __init__(self, config:GPTConfig):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.token_embd = nn.Embedding(config.vocab_size, config.n_embed)
        self.position_embd = nn.Embedding(config.block_size, config.n_embed)
        self.dropout = nn.Dropout(config.embd_dropout)

        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layers)])
        self.layer_norm = LayerNorm(config.n_embed, eps=config.ln_eps, bias=config.final_ln_bias)
        self.head = nn.Linear(config.n_embed, config.vocab_size, config.head_bias)

        # now we initialize weights
        # rn, we only have two init methods defined
        # we need to check it here, otherwise the code will treat another init_method
        # the same as normal and we wouldn't even know. ('cuz init funcs just check if it's nanogpt or not)
        # TODO: a better impl of init funcs and methods
        assert config.init_method in ['normal','nanogpt']
        # maybe we should have checked the assertion above in config class, but thatway a feauture user might not get the error.
        self.apply(self._init_weights)
        self._init_residual_projection()
        if config.tie_weights:
            # this is called weight tying, it was not covered in part 7 on the course
            # but it was implemented in nanoGPT
            # what happens is that we have the same weights for encoding tokens to vectors as decoding vectors to tokens
            # i think it exists so we know that token_embed is learning the words right, and we have less parameters.
            self.head.weight = self.token_embd.weight

    def forward(self, x:pt.Tensor) -> pt.Tensor:
        B, T = x.shape
        assert T <= self.config.block_size
        positions = pt.arange(T, device=x.device)
        pos_emb = self.position_embd(positions)

        emb = self.dropout(self.token_embd(x) + pos_emb)
        return self.head(self.layer_norm(self.blocks(emb)))
