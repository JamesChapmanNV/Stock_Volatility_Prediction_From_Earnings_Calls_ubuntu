# volatility_models.py
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------- Symmetric InfoNCE, per-meeting average --------
def dual_info_nce(a_sent: torch.Tensor,
                  t_sent: torch.Tensor,
                  mask: torch.Tensor,
                  temperature: float | torch.Tensor = 0.07) -> torch.Tensor:
    """
    Symmetric InfoNCE over sentence embeddings with per-meeting averaging.

    a_sent, t_sent: (B, T, D)
    mask    : (B, T) bool — True where BOTH modalities are present
    temperature   : float or scalar tensor
    returns       : scalar tensor (mean over B meetings)
    """
    B, T, D = a_sent.shape
    device  = a_sent.device
    dtype   = a_sent.dtype

    idx = mask.to(torch.bool).reshape(-1)
    if idx.sum() == 0:
        return torch.zeros((), device=device, dtype=dtype)

    # L2-normalize before similarity
    a_flat = F.normalize(a_sent.reshape(-1, D)[idx], dim=-1)  # (N, D)
    t_flat = F.normalize(t_sent.reshape(-1, D)[idx], dim=-1)  # (N, D)
    N = a_flat.size(0)

    # temperature -> positive and on correct device/dtype
    tau = temperature if torch.is_tensor(temperature) else torch.tensor(float(temperature))
    tau = tau.to(device=device, dtype=dtype).clamp(min=1e-6)
    logits = (a_flat @ t_flat.T) / tau
    targets = torch.arange(N, device=device, dtype=torch.long)

    # symmetric a->t and t->a
    loss_ab = F.cross_entropy(logits,  targets, reduction="none")
    loss_ba = F.cross_entropy(logits.T, targets, reduction="none")
    sent_loss = 0.5 * (loss_ab + loss_ba)  # (N,)

    # Map sentence losses back to meetings and average per meeting (DIFFERENTIABLE)
    b_ids = torch.arange(B, device=device).unsqueeze(1).expand(B, T).reshape(-1)[idx]  # (N,)

    # sums per meeting
    sum_per_b = sent_loss.new_zeros(B)                  # float, keeps grad wrt sent_loss
    sum_per_b.index_add_(0, b_ids, sent_loss)

    # counts per meeting
    count_per_b = sent_loss.new_zeros(B)
    count_per_b.index_add_(0, b_ids, torch.ones_like(sent_loss))

    mean_per_b = sum_per_b / count_per_b.clamp(min=1)
    return mean_per_b.mean()


class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Parameter(torch.randn(d))
    def forward(self, x, mask):   # x: (B,T+1,d) with CLS at 0
        x = x[:, 1:, :]                # drop CLS for pooling
        w = (x @ self.q) / x.size(-1)**0.5    # (B,T)
        w = w.masked_fill(~mask, -float('inf'))   #, -1e9)
        p = w.softmax(dim=1).unsqueeze(-1)    # (B,T,1)
        return (p * x).sum(dim=1)             # (B,d)

# -------- Positional + CLS --------
class CLSPositionalEncoding(nn.Module):
    def __init__(self, emb_dim: int, max_len: int):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos_emb   = nn.Parameter(torch.randn(1, max_len + 1, emb_dim))  # +1 for CLS
        self.max_len   = max_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, E) -> returns: (B, T+1, E)
        """
        B, T, E = x.shape
        if T > self.max_len:
            raise ValueError(f"Sequence length {T} exceeds max_len {self.max_len}.")
        cls = self.cls_token.expand(B, 1, E)     # (B,1,E)
        x   = torch.cat([cls, x], dim=1)         # (B,T+1,E)
        x   = x + self.pos_emb[:, :T+1, :]
        return x

# Add this class after CLSPositionalEncoding and before DualTowerContrastive
class CrossModalAttention(nn.Module):
    def __init__(self, audio_dim: int, text_dim: int, heads: int = 4):
        super().__init__()
        self.audio_dim = audio_dim
        self.text_dim = text_dim
        
        # Cross-attention: audio queries attend to text keys/values
        self.audio_to_text = nn.MultiheadAttention(
            embed_dim=audio_dim, 
            num_heads=heads, 
            batch_first=True
        )
        
        # Cross-attention: text queries attend to audio keys/values  
        self.text_to_audio = nn.MultiheadAttention(
            embed_dim=text_dim,
            num_heads=heads, 
            batch_first=True
        )
        
        # Layer norms for residual connections
        self.audio_norm = nn.LayerNorm(audio_dim)
        self.text_norm = nn.LayerNorm(text_dim)
    
    def forward(self, audio_tokens, text_tokens, key_padding_mask=None):
        """
        audio_tokens: (B, T+1, audio_dim) - includes CLS at position 0
        text_tokens:  (B, T+1, text_dim)  - includes CLS at position 0
        key_padding_mask:   (B, T+1) - True where to ignore
        """
        # Cross-attention: audio attends to text
        audio_enhanced, _ = self.audio_to_text(
            query=audio_tokens,
            key=text_tokens, 
            value=text_tokens,
            key_padding_mask=key_padding_mask
        )
        # Residual connection
        audio_out = self.audio_norm(audio_tokens + audio_enhanced)
        
        # Cross-attention: text attends to audio
        text_enhanced, _ = self.text_to_audio(
            query=text_tokens,
            key=audio_tokens,
            value=audio_tokens, 
            key_padding_mask=key_padding_mask
        )
        # Residual connection
        text_out = self.text_norm(text_tokens + text_enhanced)
        
        return audio_out, text_out


# -------- Model --------
class DualTowerContrastive(nn.Module):
    """
    Returns (out_a, out_b, contrast_loss) so it plugs straight into your training loop.
    No external model_config required.
    """
    def __init__(self,
                 emb        : int = 1536,
                 seq_length : int = 523,
                 heads      : int = 4,
                 depth      : int = 2,
                 hidden_reg : int = 256,
                 dropout    : float = 0.3,
                 proj_dim   : int = 128,
                 init_tau   : float = 0.07,
                 tau_min    : float = 0.03,
                 tau_max    : float = 0.20,
                 temperature: float = 0.07,
                 learnable_temperature: bool = False,
                 use_cross_attention: bool = True,
                 use_attention_pooling: bool = True):
        super().__init__()
        self.use_cross_attention  = use_cross_attention
        self.use_attention_pooling = use_attention_pooling
        self._tau_min              = tau_min
        self._tau_max              = tau_max
        self._tau_param            = nn.Parameter(torch.log(torch.tensor(init_tau)))
        # split each modality
        self.audio_dim = emb // 2
        self.text_dim  = emb // 2
        # encoders
        def make_layer(d_model: int):
            return nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, batch_first=True)
        self.audio_enc = nn.TransformerEncoder(make_layer(self.audio_dim), depth)
        self.text_enc  = nn.TransformerEncoder(make_layer(self.text_dim),  depth)

        if self.use_cross_attention:
            self.cross_modal_attn = CrossModalAttention(
                audio_dim=self.audio_dim,
                text_dim=self.text_dim, 
                heads=heads
            )
        # positional (with CLS)
        self.audio_pos = CLSPositionalEncoding(self.audio_dim, seq_length)
        self.text_pos  = CLSPositionalEncoding(self.text_dim,  seq_length)
        # Attention pooling
        self.a_attnpool = AttnPool(self.audio_dim)
        self.t_attnpool = AttnPool(self.text_dim)
        # regression head on [a_CLS | t_CLS]
        self.regressor = nn.Sequential(
            nn.LayerNorm(self.audio_dim + self.text_dim),
            nn.Dropout(dropout),
            nn.Linear(self.audio_dim + self.text_dim, hidden_reg),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_reg, 2)
        )
        # projection heads for contrastive loss
        self.a_proj = nn.Sequential(
            nn.Linear(self.audio_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, proj_dim),
            nn.LayerNorm(proj_dim)
        )
        self.t_proj = nn.Sequential(
            nn.Linear(self.text_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, proj_dim),
            nn.LayerNorm(proj_dim)
        )

    def _current_tau(self) -> torch.Tensor:
        tau = torch.exp(self._tau_param)
        return tau.clamp(min=self._tau_min, max=self._tau_max)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        device  = x.device
        B, T, _ = x.shape
        eps     = 1e-8
        # split modalities
        audio_in = x[:, :, :self.audio_dim]
        text_in  = x[:, :, self.audio_dim:]
        # check if mask is valid, if successful I can drop this
        # True if nonzero embeddings
        a_present = (audio_in.abs().sum(dim=-1) ==0 ) # > eps)  # (B,T) bool
        t_present = (text_in.abs().sum(dim=-1)  ==0 ) # > eps)  # (B,T) bool
        valid = a_present & t_present  # (B,T) bool 
        # Check if audio is present and text is not, and vice versa
        a_only = a_present & ~t_present  # (B,T) bool
        t_only = ~a_present & t_present  # (B,T) bool
        if a_only.any():
            print("Audio only present ", a_only.size())
        if t_only.any():
            print("Text only present ", t_only.size())
        # Check if  mask is same as  valid
        if (mask & ~valid).any():
            print("Audio mask differs from valid", (mask & ~valid).sum())
        if (mask & ~valid).any():
            print("Text mask differs from valid", (mask & ~valid).sum())

        # encoder key padding masks (True = ignore)
        cls_pad = torch.zeros((B, 1), dtype=torch.bool, device=device)
        key_padding_mask  = torch.cat([cls_pad, ~mask], dim=1)  # (B,T+1)
        # positional + transformer encoders
        a = self.audio_pos(audio_in)                              # (B,T+1,aD)
        t = self.text_pos(text_in)                                # (B,T+1,tD)
        a = self.audio_enc(a, src_key_padding_mask=key_padding_mask)         # (B,T+1,aD)
        t = self.text_enc(t,  src_key_padding_mask=key_padding_mask)         # (B,T+1,tD)
        # ADD CROSS-MODAL ATTENTION
        if self.use_cross_attention:
            a, t = self.cross_modal_attn(a, t, key_padding_mask=key_padding_mask)
        # Attention pooling vs CLS pooling for regression
        if self.use_attention_pooling:
            a_pool = self.a_attnpool(a, mask=mask)       # (B, aD)
            t_pool = self.t_attnpool(t, mask=mask)       # (B, tD)
            mtg_emb = torch.cat([a_pool, t_pool], dim=-1)           # (B, aD+tD)
        else:
            a_cls = a[:, 0]                                           # (B,aD)
            t_cls = t[:, 0]                                           # (B,tD)
            mtg_emb = torch.cat([a_cls, t_cls], dim=-1)               # (B,aD+tD)
        preds = self.regressor(mtg_emb)                              # (B,2)
        out_a, out_b = preds[:, 0], preds[:, 1]                       # (B,), (B,)
        # CONTRASTIVE 
        a_sent, t_sent = a[:, 1:], t[:, 1:] # drop CLS               # (B,T,aD/tD)
        # Sequential network -> proj_dim
        a_proj = self.a_proj(a_sent)                                  # (B,T,proj_dim)
        t_proj = self.t_proj(t_sent)                                  # (B,T,proj_dim)
        # InfoNCE (symmetric) over valid sentences
        contrast_loss = dual_info_nce(a_proj, t_proj, mask, temperature=self._current_tau())
        return out_a, out_b, contrast_loss







































################################################################################
# RTransformer
# https://github.com/YangLinyi/HTML-Hierarchical-Transformer-based-Multi-task-Learning-for-Volatility-Prediction/blob/master/Model/Sentence-Level-Transformer/transformers/transformers_gpu.py
################################################################################

def mask_(matrices, maskval=0.0, mask_diagonal=True):
    """
    Masks out all values in the given batch of matrices where i <= j holds,
    i < j if mask_diagonal is false

    In place operation

    :param tns:
    :return:
    """

    b, h, w = matrices.size()

    indices = torch.triu_indices(h, w, offset=0 if mask_diagonal else 1)
    matrices[:, indices, indices[1]] = maskval

def contains_nan(tensor):
    return bool((tensor != tensor).sum() > 0)

class SelfAttention(nn.Module):
    def __init__(self, emb, heads=8, mask=False):
        """
        :param emb:
        :param heads:
        :param mask:
        """

        super().__init__()

        self.emb = emb
        self.heads = heads
        self.mask = mask

        self.tokeys = nn.Linear(emb, emb * heads, bias=False)
        self.toqueries = nn.Linear(emb, emb * heads, bias=False)
        self.tovalues = nn.Linear(emb, emb * heads, bias=False)

        self.unifyheads = nn.Linear(heads * emb, emb)

    def forward(self, x):

        b, t, e = x.size()
        h = self.heads
        assert e == self.emb

        keys    = self.tokeys(x)   .view(b, t, h, e)
        queries = self.toqueries(x).view(b, t, h, e)
        values  = self.tovalues(x) .view(b, t, h, e)

        # compute scaled dot-product self-attention

        # - fold heads into the batch dimension
        keys = keys.transpose(1, 2).contiguous().view(b * h, t, e)
        queries = queries.transpose(1, 2).contiguous().view(b * h, t, e)
        values = values.transpose(1, 2).contiguous().view(b * h, t, e)

        queries = queries / (e ** (1/4))
        keys    = keys / (e ** (1/4))
        # - Instead of dividing the dot products by sqrt(e), we scale the keys and values.
        #   This should be more memory efficient

        # - get dot product of queries and keys, and scale
        dot = torch.bmm(queries, keys.transpose(1, 2))

        assert dot.size() == (b*h, t, t)

        if self.mask: # mask out the lower half of the dot matrix,including the diagonal
            mask_(dot, maskval=float('-inf'), mask_diagonal=False)

        dot = F.softmax(dot, dim=2) # dot now has row-wise self-attention probabilities

        ##############################################
        ##############################################
        # assert not util.contains_nan(dot[:, 1:, :]) # only the forst row may contain nan
        assert not contains_nan(dot[:, 1:, :]) # only the forst row may contain nan 
        ##############################################
        ##############################################
        
        if self.mask == 'first':
            dot = dot.clone()
            dot[:, :1, :] = 0.0
            # - The first row of the first attention matrix is entirely masked out, so the softmax operation results
            #   in a division by zero. We set this row to zero by hand to get rid of the NaNs

        # apply the self attention to the values
        out = torch.bmm(dot, values).view(b, h, t, e)

        # swap h, t back, unify heads
        out = out.transpose(1, 2).contiguous().view(b, t, h * e)

        return self.unifyheads(out)

class TransformerBlock(nn.Module):
    def __init__(self, emb, heads, mask, seq_length, ff_hidden_mult=4, dropout=0.0):
        super().__init__()

        self.attention = SelfAttention(emb, heads=heads, mask=mask)
        self.mask = mask

        self.norm1 = nn.LayerNorm(emb)
        self.norm2 = nn.LayerNorm(emb)

        self.ff = nn.Sequential(
            nn.Linear(emb, ff_hidden_mult * emb),
            nn.ReLU(),
            nn.Linear(ff_hidden_mult * emb, emb)
        )

        self.do = nn.Dropout(dropout)

    def forward(self, x):

        attended = self.attention(x)

        x = self.norm1(attended + x)

        x = self.do(x)

        fedforward = self.ff(x)

        x = self.norm2(fedforward + x)

        x = self.do(x)

        return x

class RTransformer(nn.Module):

    """
    Transformer for sequences Regression    
    
    """

    def __init__(self, #emb, heads, depth, seq_length, num_tokens, num_classes, max_pool=True, dropout=0.0):
                 emb: int = 1536, 
                 heads: int = 2, 
                 depth: int = 2, 
                 seq_length: int = 523, 
                 num_tokens: int = 10000, 
                 num_classes: int = 1,
                 max_pool: bool = True, 
                 dropout: float = 0.5
        ):
        """
        emb: Embedding dimension
        heads: nr. of attention heads
        depth: Number of transformer blocks
        seq_length: Expected maximum sequence length
        num_tokens: Number of tokens (usually words) in the vocabulary
        num_classes: Number of classes.
        max_pool: If true, use global max pooling in the last layer. If false, use global
                         average pooling.
        """
        super().__init__()

        self.num_tokens, self.max_pool = num_tokens, max_pool

        #self.token_embedding = nn.Embedding(embedding_dim=emb, num_embeddings=num_tokens)
        self.pos_embedding = nn.Embedding(embedding_dim=emb, num_embeddings=seq_length)

        tblocks = []
        for i in range(depth):
            tblocks.append(
                TransformerBlock(emb=emb, heads=heads, seq_length=seq_length, mask=False, dropout=dropout))

        self.tblocks = nn.Sequential(*tblocks)

        self.toprobs = nn.Linear(emb, num_classes)
        self.toprobs_b = nn.Linear(emb, num_classes)
        self.do = nn.Dropout(dropout)

    def forward(self, x):
        """
        :param x: A batch by sequence length integer tensor of token indices.
        :return: predicted log-probability vectors for each token based on the preceding tokens.
        """
        sentences_emb = x
        b, t, e = x.size()

        ##############################################
        ##############################################
        # swap d() for device
        # positions = self.pos_embedding(torch.arange(t, device=d()))[None, :, :].expand(b, t, e)
        positions = self.pos_embedding(torch.arange(t, device=device))[None, :, :].expand(b, t, e)
        ##############################################
        ##############################################
        #positions = self.pos_embedding(torch.arange(t))[None, :, :].expand(b, t, e)
        #positions = torch.tensor(positions, dtype=torch.float32)
        x = sentences_emb.cuda() + positions
        x = self.do(x)

        x = self.tblocks(x)

        x = x.max(dim=1)[0] if self.max_pool else x.mean(dim=1) # pool over the time dimension
        

        x_a = self.toprobs(x)
        x_b = self.toprobs_b(x)
        x_a = torch.squeeze(x_a)
        x_b = torch.squeeze(x_b)
        #print('x shape: ',x.shape)
        return x_a, x_b, None
    

################################################################################
# Design strategy
# Question	Practical considerations
# How to fuse audio & text?	Early fusion (your current 1 536‑D concat) is simple but treats the two modalities as one big vector. Late/dual‑tower fusion lets each modality keep its own inductive bias, and makes contrastive learning straightforward.
# Do we need sequence modelling?	Yes—intra‑call ordering matters (earnings‑call narrative structure). A light Transformer or Temporal‑Conv stack keeps computation reasonable on 500 steps.
# Where does contrastive loss enter?	Use it as an auxiliary loss during training (multi‑task):
# 1. Predict volatility (primary MSE).
# 2. Contrastive objective (InfoNCE) that pulls matched (audioₛ, textₛ) for the same sentence s together and pushes other pairs apart.
# • This improves modality alignment and regularises the model.
# • Weight it with a hyper‑parameter λ.
# Other helpful tricks	* Sentence‑level masking/augmentation for contrastive views.
# * Sentence‑dropout or stochastic depth to fight overfitting on 4 000 calls.
# * Global attention pooling (CLS token or Learnable pooling) instead of plain mean/max.
# Alternative to contrastive?	• Cross‑modal attention: let audio attend to text and vice‑versa, then pool.
# • Hierarchical pooling: (sentence → section → meeting) to mimic call structure.
# • Temporal convolution: cheaper than full attention, handles long sequences well.
# 
# Putting it together
# Step	What to try
# 1. Baseline	Your existing RTransformer (early fusion) for each of the three embedding sets.
# 2. Model A	Train with λ ∈ {0, 0.1, 0.5, 1.0}. Start with the AudioMAE + RoBERTa pair. Log both MSE and contrastive loss to verify they co‑evolve.
# 3. Model B	Much faster per‑epoch; good sanity‑check for whether temporal locality alone is enough.
# 4. Ensembling	Average predictions from the best checkpoints of the three architectures—they’ll likely be complementary.
# 5. Feature ablations	Run Model A once with only audio or only text branches active (zero out the other) to gauge modality contribution.
# 
# Hyper‑parameters to watch
# Group	Typical range
# Transformer depth	2 – 4 blocks
# Heads	4 – 8
# TCN kernel size	3, 5, 7
# TCN channels	[512, 256], [512, 512, 256]
# Contrastive τ	0.05 – 0.2
# λ (contrast weight)	0.1 – 1.0
# 
# Final thoughts
# Contrastive learning mainly helps when the two modalities are informative but noisy—perfect match for earnings calls where speech energy or textual sentiment alone may not capture volatility.
# 
# Temporal convolutions give you a strong non‑attention baseline that is GPU‑friendly and can be ensembled with Transformers for a diversity boost.
# 
# Feel free to plug either class into your training_loop; only minor tweaks (dual inputs, additional loss term) are needed. Good luck experimenting!
################################################################################




################################################################################
# DualTowerContrastive
#   Dual‑Tower Transformer with Contrastive Auxiliary Loss
#       Two small Transformers (one for the 768‑D audio stream, one for the 768‑D text stream).
#       Each produces a per‑sentence context vector (CLS token).
#       A meeting embedding is formed by mean‑pooling those CLS tokens across all 500 sentences.
#       Concatenate audio + text meeting embeddings → 1 536‑D → 2‑unit regression head.
#       During training only, add an InfoNCE contrastive loss at the sentence level.
################################################################################




# def dual_info_nce(a_sent, t_sent, valid_mask, temperature=0.07):
#     # flatten only valid sentences
#     B, T, E  = a_sent.shape
#     device   = a_sent.device
#     a_flat   = a_sent[valid_mask]  # (N_valid, E)
#     t_flat   = t_sent[valid_mask]

#     # L2-normalise
#     a_flat   = F.normalize(a_flat, dim=1)
#     t_flat   = F.normalize(t_flat, dim=1)
#     N_valid  = a_flat.size(0)
#     if N_valid == 0:
#         return a_sent.new_zeros(())

#     # similarity logits and diagonal targets
#     logits   = a_flat @ t_flat.T / temperature    # (N_valid, N_valid)
#     targets  = torch.arange(N_valid, device=device)
#     # symmetric InfoNCE
#     loss_ab  = F.cross_entropy(logits, targets, reduction="none")
#     loss_ba  = F.cross_entropy(logits.T, targets, reduction="none")
#     sent_loss= 0.5 * (loss_ab + loss_ba)          # (N_valid,)

#     # map each sentence back to its meeting index
#     idx_meeting = torch.nonzero(valid_mask, as_tuple=False)[:, 0]
#     meeting_loss = []
#     for b in range(B):
#         mask_b = idx_meeting == b
#         meeting_loss.append(sent_loss[mask_b].mean() if mask_b.any()
#                             else torch.tensor(0.0, device=device))
#     return torch.stack(meeting_loss).mean()


# def info_nce(a, t, temperature=0.07):
#     logits = a @ t.t() / temperature
#     targets = torch.arange(a.size(0), device=a.device)
#     # symmetric InfoNCE
#     loss_ab  = F.cross_entropy(logits, targets)
#     loss_ba  = F.cross_entropy(logits.T, targets)
#     contrast_loss= 0.5 * (loss_ab + loss_ba)
#     return contrast_loss 

# class CLSPositionalEncoding(nn.Module):
#     def __init__(self, emb_dim, max_len):
#         super().__init__()
#         self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
#         # +1 for CLS
#         self.pos_emb   = nn.Parameter(torch.randn(1, max_len + 1, emb_dim))

#     def forward(self, x):
#         """
#         x : (B, T, E)
#         returns (B, T+1, E) : CLS prepended and positional encoding added
#         """
#         B, T, E = x.size()
#         cls = self.cls_token.expand(B, -1, -1)   # (B, 1, E)
#         x   = torch.cat([cls, x], dim=1)         # (B, T+1, E)
#         x   = x + self.pos_emb[:, :T+1, :]
#         return x

# class DualTowerContrastive(nn.Module):
#     def __init__(self, emb=1536, seq_length=523, heads=4, depth=2,
#                  hidden_reg=256, temperature=0.07):
#         super().__init__()
#         self.temperature = temperature
#         # embedding dimension for each modality
#         self.audio_dim = emb // 2
#         self.text_dim  = emb // 2
#         # shared Transformer encoder layer
#         def make_encoder(d_model):
#             return nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, batch_first=True)
#         self.audio_enc = nn.TransformerEncoder(make_encoder(self.audio_dim), depth)
#         self.text_enc  = nn.TransformerEncoder(make_encoder(self.text_dim),  depth)
#         # positional encoding with CLS for each modality
#         self.audio_pos = CLSPositionalEncoding(self.audio_dim, seq_length)
#         self.text_pos  = CLSPositionalEncoding(self.text_dim, seq_length)
#         self.regressor = nn.Sequential(
#             nn.LayerNorm(self.audio_dim + self.text_dim),
#             nn.Linear(self.audio_dim + self.text_dim, hidden_reg),
#             nn.ReLU(),
#             nn.Linear(hidden_reg, 2)
#         )

#     def forward(self, x):
#         """
#         valid_mask : (B, T) True where sentence has embeddings in both modalities
#         """
#         B, T, E = x.shape
#         # separate modalities
#         audio_in = x[:, :, :self.audio_dim]  # (B, T, audio_dim)
#         text_in  = x[:, :, self.audio_dim:]  # (B, T, text_dim)
#         # identify non-zero rows for audio and text
#         eps = 1e-6
#         a_nonzero = (audio_in.abs().sum(dim=-1) > eps)  # (B, T)
#         t_nonzero = (text_in.abs().sum(dim=-1) > eps)   # (B, T)
#         audio_zero_text_present = (~a_nonzero) & t_nonzero   # audio all-zero, text non-zero
#         text_zero_audio_present = (~t_nonzero) & a_nonzero   # text all-zero, audio non-zero
#         if audio_zero_text_present.any():
#             idx = torch.nonzero(audio_zero_text_present, as_tuple=False).detach().cpu()
#             print(f"[warning] audio all-zero but text present for {idx.size(0)} sentences")
#         if text_zero_audio_present.any():
#             idx_pairs = torch.nonzero(text_zero_audio_present, as_tuple=False)
#             print(f"[warning] text all-zero but audio present for {idx_pairs.size(0)} sentences")

#         # add CLS and positional encoding
#         a = self.audio_pos(audio_in)  # (B, T+1, audio_dim)
#         t = self.text_pos(text_in)    # (B, T+1, text_dim)
#         # encode
#         a = self.audio_enc(a)         # (B, T+1, audio_dim)
#         t = self.text_enc(t)          # (B, T+1, text_dim)
#         # CLS for regression audio_dim + text_dim
#         a_cls = a[:, 0]               # (B, audio_dim)
#         t_cls = t[:, 0]               # (B, text_dim)
#         mtg_emb = torch.cat([a_cls, t_cls], dim=-1)  # (B, audio_dim + text_dim)
#         preds   = self.regressor(mtg_emb)            # (B, 2)
#         out_a = preds[:, 0]
#         out_b = preds[:, 1]
#         c_loss = info_nce(a_cls, t_cls)
#         return out_a, out_b, c_loss
#         # # sentence embeddings (drop CLS)
#         # a_sent = a[:, 1:]  # (B, T, audio_dim)
#         # t_sent = t[:, 1:]  # (B, T, text_dim)
#         # compute contrastive loss
#         # keep only those sentences present in both modalities
#         # valid_mask = a_nonzero & t_nonzero                # (B, T)
#         # c_loss = dual_info_nce(a_sent, t_sent, valid_mask, temperature=self.temperature)
#         # return out_a, out_b, c_loss




# def info_nce(a: torch.Tensor, t: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
#     """
#     a, t: (N, D) normalized features or not (we'll normalize inside)
#     """
#     a = F.normalize(a, dim=-1)
#     t = F.normalize(t, dim=-1)
#     logits  = a @ t.T / temperature                  # (N, N)
#     targets = torch.arange(a.size(0), device=a.device)
#     loss_ab = F.cross_entropy(logits,  targets)
#     loss_ba = F.cross_entropy(logits.T, targets)
#     return 0.5 * (loss_ab + loss_ba)

# def dual_info_nce(a_sent, t_sent, valid_mask, temperature=0.07):
#     B, T, D = a_sent.shape
#     device  = a_sent.device

#     # Flatten only valid sentences (use reshape, not view)
#     idx = valid_mask.reshape(-1)
#     if idx.sum() == 0:
#         print("No valid sentences found in the batch.")
#          #raise ValueError("No valid sentences found in the batch.")
#         return torch.tensor(0.0, device=a_sent.device, dtype=a_sent.dtype)

#     a_flat = F.normalize(a_sent.reshape(-1, D)[idx], dim=-1)  # (N_valid, D)
#     t_flat = F.normalize(t_sent.reshape(-1, D)[idx], dim=-1)

#     N = a_flat.size(0)
#     logits  = a_flat @ t_flat.T / temperature
#     targets = torch.arange(N, device=device)

#     loss_ab = F.cross_entropy(logits,  targets, reduction="none")
#     loss_ba = F.cross_entropy(logits.T, targets, reduction="none")
#     sent_loss = 0.5 * (loss_ab + loss_ba)

#     # Map back to meetings; use reshape here too
#     b_ids = torch.arange(B, device=device).unsqueeze(1).expand(B, T).reshape(-1)[idx]
#     loss_per_b = []
#     for b in range(B):
#         m = (b_ids == b)
#         loss_per_b.append(sent_loss[m].mean() if m.any() else torch.tensor(0.0, device=device))
#     return torch.stack(loss_per_b).mean()







# def dual_info_nce(a_sent: torch.Tensor,
#                   t_sent: torch.Tensor,
#                   valid_mask: torch.Tensor,
#                   temperature: float | torch.Tensor = 0.07) -> torch.Tensor:
#     """
#     Symmetric InfoNCE over sentence embeddings with per-meeting averaging.

#     a_sent, t_sent: (B, T, D)
#     valid_mask    : (B, T) bool — True where BOTH modalities are present
#     temperature   : float or scalar tensor
#     returns       : scalar tensor (mean over B meetings)
#     """
#     B, T, D = a_sent.shape
#     device  = a_sent.device
#     dtype   = a_sent.dtype

#     # Ensure boolean mask and flatten to select valid sentences
#     idx = valid_mask.to(torch.bool).reshape(-1)
#     if idx.sum() == 0:
#         # Graceful no-op when the whole batch is padded
#         return torch.zeros((), device=device, dtype=dtype)

#     # Flatten and L2-normalize only valid sentences
#     a_flat = F.normalize(a_sent.reshape(-1, D)[idx], dim=-1)  # (N, D)
#     t_flat = F.normalize(t_sent.reshape(-1, D)[idx], dim=-1)  # (N, D)
#     N = a_flat.size(0)

#     # Temperature handling (accepts float or tensor); clamp to avoid extreme logits
#     if torch.is_tensor(temperature):
#         tau = temperature.to(device=device, dtype=dtype)
#     else:
#         tau = torch.tensor(float(temperature), device=device, dtype=dtype)
#     tau = tau.clamp(min=1e-6)  # keep strictly positive
#     inv_tau = 1.0 / tau

#     # Similarity logits
#     logits = (a_flat @ t_flat.T) * inv_tau  # (N, N)
#     targets = torch.arange(N, device=device)

#     # Symmetric InfoNCE (a->t and t->a)
#     loss_ab = F.cross_entropy(logits,  targets, reduction="none")
#     loss_ba = F.cross_entropy(logits.T, targets, reduction="none")
#     sent_loss = 0.5 * (loss_ab + loss_ba)  # (N,)

#     # Map sentence losses back to meetings and average per meeting (vectorized)
#     b_ids = torch.arange(B, device=device).unsqueeze(1).expand(B, T).reshape(-1)[idx]  # (N,)
#     sum_per_b   = torch.bincount(b_ids, weights=sent_loss, minlength=B)               # (B,)
#     count_per_b = torch.bincount(b_ids, minlength=B).clamp(min=1)                     # (B,)
#     mean_per_b  = sum_per_b / count_per_b

#     # Final reduction: mean over meetings
#     return mean_per_b.mean()


# # -------- Positional + CLS --------
# class CLSPositionalEncoding(nn.Module):
#     def __init__(self, emb_dim: int, max_len: int):
#         super().__init__()
#         self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
#         self.pos_emb   = nn.Parameter(torch.randn(1, max_len + 1, emb_dim))  # +1 for CLS
#         self.max_len   = max_len

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """
#         x: (B, T, E)
#         returns: (B, T+1, E)
#         """
#         B, T, E = x.shape
#         if T > self.max_len:
#             raise ValueError(f"Sequence length {T} exceeds max_len {self.max_len}.")
#         cls = self.cls_token.expand(B, 1, E)           # (B,1,E)
#         x   = torch.cat([cls, x], dim=1)               # (B,T+1,E)
#         x   = x + self.pos_emb[:, :T+1, :]
#         return x


# # -------- Model --------
# class DualTowerContrastive(nn.Module):
#     def __init__(self, emb=1536, seq_length=523, heads=4, depth=2,
#                  hidden_reg=256, temperature=0.07, dropout=0.2, proj_dim=128, init_tau=0.07):
#         super().__init__()
#         self.temperature = temperature
#         # split dims
#         self.audio_dim = emb // 2
#         self.text_dim  = emb // 2
#         self._tau_param = torch.nn.Parameter(torch.log(torch.tensor(init_tau)))  # log-space

#         # helpful bounds (keeps training sane)
#         self._tau_min = 0.03
#         self._tau_max = 0.20

#         # encoders
#         def make_encoder(d_model):
#             return nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, batch_first=True)

#         self.audio_enc = nn.TransformerEncoder(make_encoder(self.audio_dim), depth)
#         self.text_enc  = nn.TransformerEncoder(make_encoder(self.text_dim),  depth)

#         # positional encoding (with CLS)
#         self.audio_pos = CLSPositionalEncoding(self.audio_dim, seq_length)
#         self.text_pos  = CLSPositionalEncoding(self.text_dim,  seq_length)

#         # regression head on [a_CLS | t_CLS]
#         self.regressor = nn.Sequential(
#             nn.LayerNorm(self.audio_dim + self.text_dim),
#             nn.Dropout(dropout),
#             nn.Linear(self.audio_dim + self.text_dim, hidden_reg),
#             nn.ReLU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_reg, 2)
#         )
#         self.a_proj = nn.Sequential(
#             nn.Linear(self.audio_dim, 256),
#             nn.ReLU(),
#             nn.Dropout(p),
#             nn.Linear(256, proj_dim)
#         )
#         self.t_proj = nn.Sequential(
#             nn.Linear(self.text_dim, 256),
#             nn.ReLU(),
#             nn.Dropout(p),
#             nn.Linear(256, proj_dim)
#         )
#     def _current_tau(self):
#         tau = torch.exp(self._tau_param)                      # keep >0
#         tau = torch.clamp(tau, self._tau_min, self._tau_max)  # bound to [min, max]
#         return tau
#     def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
#         """
#         Args:
#             x    : (B, T, E) where E = audio_dim + text_dim
#             mask : optional (B, T) bool; True where BOTH modalities exist for a sentence.
#                 If None, it is computed as (audio_nonzero & text_nonzero).

#         Returns:
#             out_a : (B,) regression target 1
#             out_b : (B,) regression target 2
#             c_loss: scalar contrastive loss from sentence-level InfoNCE
#         """
#         device = x.device
#         B, T, E = x.shape
#         aD, tD = self.audio_dim, self.text_dim
#         eps = 1e-8

#         # Split modalities
#         audio_in = x[:, :, :aD]          # (B,T,aD)
#         text_in  = x[:, :, aD:]          # (B,T,tD)

#         # Per-modality presence (True where tokens exist / not zero-padded)
#         a_nonzero = (audio_in.abs().sum(dim=-1) > eps)   # (B,T) bool
#         t_nonzero = (text_in.abs().sum(dim=-1)  > eps)   # (B,T) bool

#         # Encoder padding masks (PyTorch: True = ignore)
#         cls_pad = torch.zeros((B, 1), dtype=torch.bool, device=device)
#         a_kpm = torch.cat([cls_pad, ~a_nonzero], dim=1)  # (B,T+1)
#         t_kpm = torch.cat([cls_pad, ~t_nonzero], dim=1)  # (B,T+1)

#         # Positional + encoding (each tower uses its own padding mask)
#         a = self.audio_pos(audio_in)                              # (B,T+1,aD)
#         t = self.text_pos(text_in)                                # (B,T+1,tD)
#         a = self.audio_enc(a, src_key_padding_mask=a_kpm)         # (B,T+1,aD)
#         t = self.text_enc(t,  src_key_padding_mask=t_kpm)         # (B,T+1,tD)

#         # CLS pooling for regression
#         a_cls = a[:, 0]                                           # (B,aD)
#         t_cls = t[:, 0]                                           # (B,tD)
#         mtg_emb = torch.cat([a_cls, t_cls], dim=-1)               # (B,aD+tD)
#         preds = self.regressor(mtg_emb)                           # (B,2)
#         out_a, out_b = preds[:, 0], preds[:, 1]                   # (B,), (B,)

#         # Sentence-level embeddings (drop CLS) for contrastive
#         a_sent, t_sent = a[:, 1:], t[:, 1:]                       # (B,T,aD/tD)

#         # Valid mask for contrastive: intersection of modality presence unless provided
#         valid_mask = (a_nonzero & t_nonzero) if mask is None else mask.to(torch.bool).to(device)

#         # a_sent, t_sent: (B, T, D_a) and (B, T, D_t) sentence-level reps
#         a_sent_proj = F.normalize(self.a_proj(a_sent), dim=-1)  # (B, T, proj_dim)
#         t_sent_proj = F.normalize(self.t_proj(t_sent), dim=-1)

#         # use the *projected* & normalized reps for InfoNCE
#         contrast_loss = dual_info_nce(
#             a_sent_proj, t_sent_proj, valid_mask, temperature=self._current_tau()
#         )

#         # InfoNCE (symmetric) over valid sentences
#         # contrast_loss = dual_info_nce(a_sent, t_sent, valid_mask, temperature=self.temperature)

#         return out_a, out_b, contrast_loss








    # def forward(self, x: torch.Tensor, mask: torch.Tensor):
    #     """
    #     x: (B, T, emb) where emb = audio_dim + text_dim
    #     Returns: out_a (B,), out_b (B,), contrastive_loss (scalar)
    #     """
    #     B, T, E = x.shape
    #     audio_in = x[:, :, :self.audio_dim]   # (B,T,aD)
    #     text_in  = x[:, :, self.audio_dim:]   # (B,T,tD)

    #     # positional + encode WITH masks ?????? src_key_padding_mask ??
    #     a = self.audio_pos(audio_in)                      # (B,T+1,aD)
    #     t = self.text_pos(text_in)                        # (B,T+1,tD)
    #     a = self.audio_enc(a, src_key_padding_mask=a_kpm) # (B,T+1,aD)
    #     t = self.text_enc(t,  src_key_padding_mask=t_kpm) # (B,T+1,tD)

    #     # CLS for regression
    #     a_cls = a[:, 0]                                   # (B,aD)
    #     t_cls = t[:, 0]                                   # (B,tD)
    #     mtg_emb = torch.cat([a_cls, t_cls], dim=-1)       # (B, aD+tD)
    #     preds   = self.regressor(mtg_emb)                 # (B,2)
    #     out_a, out_b = preds[:, 0], preds[:, 1]

    #     # Contrastive: prefer masked sentence-level
    #     a_sent, t_sent = a[:, 1:], t[:, 1:]               # drop CLS
    #     c_loss = dual_info_nce(a_sent, t_sent, mask, temperature=self.temperature)

    #     return out_a, out_b, c_loss


















# def info_nce_loss(a_sent: torch.Tensor,
#                   t_sent: torch.Tensor,
#                   temperature: float = 0.07,
#                   eps: float = 1e-6):
#     """
#     a_sent, t_sent: (B, T, E)  – sentence-level embeddings
#                      zero-padded past each meeting’s real length
#     Returns:
#         scalar loss averaged over valid sentences → averaged over meetings
#     Workflow
#         ① build boolean masks for ‘non-zero’ rows (||x||₁ > eps)
#         ② warn if only one modality is missing
#         ③ gather *valid* rows, L2-normalise, build logits
#         ④ compute loss_ab (audio→text) & loss_ba (text→audio) *per row*
#         ⑤ average over sentences → average over meetings → scalar
#     """

#     B, T, E = a_sent.shape                     # shapes for reference
#     device   = a_sent.device

#     # ---------- ① detect valid rows ----------
#     a_nonzero = (a_sent.abs().sum(dim=-1) > eps)   # (B, T) bool
#     t_nonzero = (t_sent.abs().sum(dim=-1) > eps)
#     both_mask = a_nonzero & t_nonzero              # sentences present in *both* views
#     N_valid   = both_mask.sum().item()

#     # ---------- ② optional diagnostics ----------
#     if (a_nonzero & ~t_nonzero).any():
#         idx = torch.nonzero(a_nonzero & ~t_nonzero, as_tuple=False)
#         print(f"[warning] {idx.size(0)} sentences have audio but *no* text:", idx.tolist())
#     if (t_nonzero & ~a_nonzero).any():
#         idx = torch.nonzero(t_nonzero & ~a_nonzero, as_tuple=False)
#         print(f"[warning] {idx.size(0)} sentences have text but *no* audio:", idx.tolist())

#     if N_valid == 0:          # Nothing to contrast – return 0 so training can continue
#         print("[warning] No valid sentences found for contrastive loss.")
#         return a_sent.new_zeros((), dtype=a_sent.dtype, requires_grad=True)

#     # ---------- ③ gather, normalise ----------
#     a_flat = a_sent[both_mask]                  # (N_valid, E)
#     t_flat = t_sent[both_mask]
#     print(f"a_flat shape: {a_flat.shape}, t_flat shape: {t_flat.shape}")

#     a_flat = F.normalize(a_flat, dim=1)
#     t_flat = F.normalize(t_flat, dim=1)
#     print(f"a_flat norm: {a_flat.norm(dim=1).mean().item():.4f}")

#     logits = a_flat @ t_flat.T / temperature    # (N_valid, N_valid)
#     print(f"logits shape: {logits.shape}")
#     targets = torch.arange(N_valid, device=device)
#     print(f"targets shape: {targets.shape}")

#     # ---------- ④ sentence-wise losses ----------
#     loss_ab = F.cross_entropy(logits, targets, reduction='none')     # (N_valid,)
#     loss_ba = F.cross_entropy(logits.T, targets, reduction='none')
#     print(f"loss_ab shape: {loss_ab.shape}, loss_ba shape: {loss_ba.shape}")    
#     sent_loss = 0.5 * (loss_ab + loss_ba)                            # (N_valid,)
#     print(f"sent_loss shape: {sent_loss.shape}, sent_loss mean: {sent_loss.mean().item():.4f}")

#     # map each row back to its meeting index so we can average per meeting
#     # indices[:,0] = batch (meeting), indices[:,1] = sentence position
#     idx_meeting = torch.nonzero(both_mask, as_tuple=False)[:, 0]     # (N_valid,)
#     print(f"idx_meeting shape: {idx_meeting.shape}")
#     loss_per_meeting = []
#     for b in range(B):
#         mask_b = idx_meeting == b
#         if mask_b.any():
#             loss_per_meeting.append(sent_loss[mask_b].mean())
#         else:                      # meeting had *no* valid sentences
#             loss_per_meeting.append(torch.tensor(0.0, device=device))
#     print(f"loss_per_meeting shape: {len(loss_per_meeting)}")
#     loss_per_meeting = torch.stack(loss_per_meeting)                 # (B,)
#     print(f"loss_per_meeting shape: {loss_per_meeting.shape}")
#     print(f"loss_per_meeting mean shape: {loss_per_meeting.mean().shape}")
#     print(f"loss_per_meeting mean: {loss_per_meeting.mean().item():.4f}")
#     return loss_per_meeting.mean()                                   # scalar



# class CLSPositionalEncoding(nn.Module):
#     def __init__(self, emb, max_len):
#         super().__init__()

#         self.cls_token = nn.Parameter(torch.zeros(1, 1, emb))  # CLS token
#         self.pos_emb   = nn.Parameter(torch.randn(1, max_len+1, emb))  # +1 for CLS

#     def forward(self, x):
#         """
#         x: (B, T, E)
#         """
#         B, T, E = x.size()
#         cls = self.cls_token.expand(B, -1, -1)          # (B,1,E)
#         x = torch.cat([cls, x], dim=1)                   # (B,T+1,E)
#         x = x + self.pos_emb[:, :T+1, :]
#         return x


# class DualTowerContrastive(nn.Module):
#     def __init__(self,
#                  emb, 
#                  seq_length,
#                  heads=4,
#                  depth=2,
#                  hidden_reg=256,
#                  temperature=0.07):
#         super().__init__()
#         self.audio_emb = int(emb / 2)
#         self.text_emb  = int(emb / 2)
#         encoder_layer = lambda: nn.TransformerEncoderLayer(
#                                 d_model=self.audio_emb, nhead=heads, batch_first=True)
#         self.audio_enc = nn.TransformerEncoder(encoder_layer(), depth)
#         self.text_enc  = nn.TransformerEncoder(encoder_layer(), depth)

#         self.audio_pos = CLSPositionalEncoding(self.audio_emb, seq_length)
#         self.text_pos  = CLSPositionalEncoding(self.text_emb, seq_length)

#         self.regressor = nn.Sequential(
#             nn.LayerNorm(self.audio_emb*2),
#             nn.Linear(self.audio_emb*2, hidden_reg),
#             nn.ReLU(),
#             nn.Linear(hidden_reg, 2)           # two volatility targets
#         )
#         self.temperature = temperature

#     def forward(self, x):
#         """
#         audio_in, text_in: (B, T, 768)
#         returns:
#             preds: (B, 2)
#             c_loss (if return_contrastive): scalar
#         """
#         assert x.dim() == 3 and x.size(-1) == self.audio_emb * 2, \
#             f"Expected (B,T,{self.audio_emb*2}), got {tuple(x.size())}"

#         audio_in = x[:, :, :self.audio_emb]     # (B, T, 768)
#         text_in  = x[:, :, self.audio_emb:]     # (B, T, 768)

#         # ----- add CLS and positional enc -----
#         a = self.audio_pos(audio_in)           # (B,T+1,E)
#         t = self.text_pos(text_in)

#         # ----- encode -----
#         a = self.audio_enc(a)                  # (B,T+1,E)
#         t = self.text_enc(t)

#         # CLS is at index 0
#         a_cls = a[:, 0]                        # (B,E)
#         t_cls = t[:, 0]

#         # Meeting representation
#         mtg_emb = torch.cat([a_cls, t_cls], dim=1)  # (B, 2E)
#         preds   = self.regressor(mtg_emb)           # (B,2)

#         # Contrastive loss – use all sentence embeddings except CLS
#         a_sent = a[:, 1:]   # (B*T,E)
#         t_sent = t[:, 1:]

#         c_loss = info_nce_loss(a_sent, t_sent, temperature=self.temperature)
#         return preds[:, 0], preds[:, 1], c_loss # if return_contrastive else None




# def info_nce_loss(a_sent, t_sent, temperature=0.07):
#     """
#        a_sent & t_sent:  should have shape  (batch, sentence Max length, embedding size) [4, 523, 768]
#          currently,this flattens the sentences to (B*T, E) for contrastive loss
#           however, I want to compute the contrastive loss between 
#           text and audio (and audio and text) , FOR each nonzeros sentence!
#           first check if the sentences are nonzero, for both text and audio 
#           (print something if there is  all zeros audio but not text, and vice versa)
          
#     Computes the InfoNCE loss between two sets of sentence embeddings.
#     then there should be loss_ab & loss_ba for each sentence in the meeting (1-523) 
#     (average them, and compute cross entropy)
#     then there will be one value for each sentence,
#      for now just average these to provide a single value for each meeting in the batch

#     """
        
#     # Contrastive loss – use all sentence embeddings except CLS
#     a_sent = a_sent.reshape(-1, a_sent.size(-1))   # (B*T,E)
#     t_sent = t_sent.reshape(-1, t_sent.size(-1))

#     # L2 normalise
#     a_sent = F.normalize(a_sent, dim=1)
#     t_sent = F.normalize(t_sent, dim=1)

#     logits = a_sent @ t_sent.t() / temperature                    # (B*T, B*T)
#     targets = torch.arange(a_sent.size(0), device=a_sent.device)
#     # loss_ab = F.cross_entropy(logits, targets)
#     # loss_ba = F.cross_entropy(logits.t(), targets)
#     # c_loss  = 0.5 * (loss_ab + loss_ba)
#     # return c_loss
#     return F.cross_entropy(logits, targets)



################################################################################
# 
################################################################################

class NumFusionVol(nn.Module):
    def __init__(self, sap_ckpt: str, audio_ckpt: str,
                 fuse_dim=1024, num_heads=8, depth=4):
        super().__init__()

        # ---------- towers -------------------------------------------------
        self.text_enc = AutoModel.from_pretrained(sap_ckpt)       # FinBERT‑SAP
        self.audio_enc = timm.create_model(audio_ckpt, pretrained=True)
        self.audio_enc.reset_classifier(0)                        # 768‑d

        # numeric projection head (128‑d)
        self.num_proj = nn.Linear(32 + 32 + 64, 128)              # cat+sign+log‑mag

        # sentence‑level projector
        self.sent_proj = nn.Linear(768 + 128 + 768, fuse_dim)     # text+num+audio

        # IE Transformer
        enc_layer = nn.TransformerEncoderLayer(fuse_dim, num_heads,
                                               dim_feedforward=4*fuse_dim,
                                               batch_first=True)
        self.ie = nn.TransformerEncoder(enc_layer, depth)

        # pooling
        self.pool_q = nn.Parameter(torch.randn(fuse_dim))

        # Autoformer heads (omitted for brevity)
        self.auto_enc = AutoformerEncoder(fuse_dim)
        self.auto_dec = AutoformerDecoder(fuse_dim, cond_dim=fuse_dim)

        # final regressor
        self.head = nn.Sequential(
            nn.LayerNorm(fuse_dim),
            nn.Linear(fuse_dim, 256),
            nn.GELU(),
            nn.Linear(256, 2)
        )

    # ---------------------------------------------------------------------
    def forward(self, txt_ids, num_feats, audio_feats,
                price_series=None, return_aux=False):

        # 1) text tower with SAP
        txt_out = self.text_enc(txt_ids).last_hidden_state          # (B*T,L,768)
        sent_txt = txt_out[:,0]                                     # [CLS] per sentence

        # 2) numeric sub‑vector
        num_vec = self.num_proj(num_feats)                          # (B*T,128)

        # 3) audio tower
        aud_vec = self.audio_enc.forward_features(audio_feats)      # (B*T,768)

        # 4) build sentence tokens
        sent = torch.cat([sent_txt, num_vec, aud_vec], dim=-1)      # (B*T,1,1664)
        sent = self.sent_proj(sent).view(B, T, -1)                  # (B,T,1024)

        # 5) (optional) append RAG snippets here …

        z = self.ie(sent)                                           # (B,T,1024)

        w = torch.softmax(torch.tanh(z @ self.pool_q), 1).unsqueeze(-1)
        meet = (z * w).sum(1)                                       # (B,1024)

        if price_series is not None:
            trend, seas = self.auto_enc(price_series)
            meet = meet + self.auto_dec((trend, seas), cond=meet)

        preds = self.head(meet)                                     # (B,2)

        if not return_aux:
            return preds

        # sentence‑level contrastive vecs for InfoNCE
        a_proj = F.normalize(aud_vec, dim=-1)
        t_proj = F.normalize(sent_txt, dim=-1)
        return preds, (a_proj, t_proj)


################################################################################
# TCNRegressor
#   Temporal Convolutional Network for time series regression
#   500 tokens × 1 536 dims is long but still small enough for convolutions.
#   Temporal Convolutional Networks (TCN) capture local patterns and are fast.
#   A light Self‑Attention pooling layer at the end lets the model decide which sentences matter.
################################################################################

class Chomp1d(nn.Module):
    # Removes padding added by causal conv to keep length constant
    def __init__(self, chomp):
        super().__init__()
        self.chomp = chomp
    def forward(self, x):
        return x[:, :, :-self.chomp].contiguous()

class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, padding, dropout=0.1):
        super().__init__()
        self.conv1 = nn.utils.weight_norm(
            nn.Conv1d(in_channels, out_channels, kernel_size,
                      stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1  = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.utils.weight_norm(
            nn.Conv1d(out_channels, out_channels, kernel_size,
                      stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2  = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(in_channels, out_channels, 1) \
            if in_channels != out_channels else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        nn.init.normal_(self.conv1.weight, 0, 0.01)
        nn.init.normal_(self.conv2.weight, 0, 0.01)
        if self.downsample is not None:
            nn.init.normal_(self.downsample.weight, 0, 0.01)

    def forward(self, x):
        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.relu1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TCNRegressor(nn.Module):
    """
    Input: (B, 500, 1536)  -> reshape to (B, 1536, 500) for Conv1d
    Output: (B, 2)
    """
    def __init__(self,
                 num_inputs=1536,
                 num_channels=[512, 512, 256],
                 kernel_size=5,
                 dropout=0.1):
        super().__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation = 2 ** i
            in_ch  = num_inputs if i == 0 else num_channels[i-1]
            out_ch = num_channels[i]
            layers += [TemporalBlock(in_ch, out_ch, kernel_size, stride=1,
                                     dilation=dilation,
                                     padding=(kernel_size-1)*dilation,
                                     dropout=dropout)]
        self.network = nn.Sequential(*layers)

        # Self‑attention pooling
        self.attn_vector = nn.Parameter(torch.randn(out_ch))
        self.fc = nn.Sequential(
            nn.LayerNorm(out_ch),
            nn.Linear(out_ch, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        # x: (B,T=500,E=1536)
        x = x.transpose(1, 2)           # (B,E,T) for Conv1d
        feats = self.network(x)         # (B,C,T)
        feats = feats.transpose(1, 2)   # (B,T,C)

        # Attention pooling (softmax over time)
        scores = torch.tanh(feats @ self.attn_vector)      # (B,T)
        α = F.softmax(scores, dim=1).unsqueeze(-1)         # (B,T,1)
        pooled = (feats * α).sum(dim=1)                    # (B,C)

        out = self.fc(pooled)                              # (B,2)
        return out


################################################################################
# DualTowerVolatility
# 
# preds, (a_norm, t_norm) = model(a_batch, t_batch, return_contrastive=True)
# 
# # regression (primary)
# mse = F.mse_loss(preds, y_batch)
# 
# # contrastive aux
# logits = (a_norm @ t_norm.T) / τ
# targets = torch.arange(a_norm.size(0), device=logits.device)
# nce = (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2
# 
# loss = mse + λ * nce
################################################################################

class DualTowerVolatility(nn.Module):
    def __init__(self, emb=768, heads=8, depth=2, seq_len=523):
        super().__init__()

        # === sentence‑level encoders =====================================
        self.audio_enc = torch.hub.load('facebookresearch/audiomae', 
                                        'mae_vit_base_patch16_audio')  # pre‑trained
        self.text_enc  = torch.hub.load('pytorch/fairseq', 'roberta.base') 

        # replace MLM mask with causal attention
        for layer in self.text_enc.model.encoder.layers:
            layer.self_attn = nn.MultiheadAttention(emb, heads, batch_first=True)

        # === positional + CLS tokens ====================================
        self.cls_audio = nn.Parameter(torch.zeros(1, 1, emb))
        self.cls_text  = nn.Parameter(torch.zeros(1, 1, emb))
        self.pos_audio = nn.Parameter(torch.randn(1, seq_len+1, emb))
        self.pos_text  = nn.Parameter(torch.randn(1, seq_len+1, emb))

        # === cross‑modal fusion transformer =============================
        encoder_layer = nn.TransformerEncoderLayer(d_model=emb, nhead=heads, batch_first=True)
        self.fusion = nn.TransformerEncoder(encoder_layer, depth)

        # attention pooler
        self.attn_vec = nn.Parameter(torch.randn(emb))

        # regression head
        self.head = nn.Sequential(
            nn.LayerNorm(emb*2),
            nn.Linear(emb*2, 256),
            nn.GELU(),
            nn.Linear(256, 2)
        )

    # -------- helpers ----------------------------------------------------
    def _add_cls_pos(self, x, cls_tok, pos):
        B, T, E = x.size()
        cls = cls_tok.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        return x + pos[:, :T+1, :]

    def attn_pool(self, feats):
        # feats: (B, T, E)
        α = torch.softmax(torch.tanh(feats @ self.attn_vec), dim=1).unsqueeze(-1)
        return (feats * α).sum(dim=1)        # (B,E)

    # --------------------------------------------------------------------
    def forward(self, audio_sent, text_sent, return_contrastive=False):
        """
        audio_sent, text_sent: (B, T, 768)
        """
        a = self.audio_enc(audio_sent)        # (B,T,E)
        t = self.text_enc.model(text_sent).last_hidden_state  # (B,T,E)

        a = self._add_cls_pos(a, self.cls_audio, self.pos_audio)
        t = self._add_cls_pos(t, self.cls_text,  self.pos_text)

        # CLS tokens for contrastive loss
        a_cls, t_cls = a[:, 0], t[:, 0]       # (B,E) each

        # Optionally cross‑modal fusion at sentence level
        fused = self.fusion(torch.cat([a[:,1:], t[:,1:]], dim=1))  # drop individual CLS

        meet_emb = torch.cat([self.attn_pool(fused[:, :a.size(1)-1]),
                              self.attn_pool(fused[:, a.size(1)-1:])], dim=-1)  # (B,2E)

        preds = self.head(meet_emb)           # (B,2)

        if not return_contrastive:
            return preds

        # L2‑norm for InfoNCE
        a_norm = F.normalize(a_cls, dim=-1)
        t_norm = F.normalize(t_cls, dim=-1)
        return preds, (a_norm, t_norm)



################################################################################
# MetaFusionRTransformer
################################################################################

class MetaFusionRTransformer(nn.Module):
    def __init__(self,
                 sent_dim=1536,      # audio+text concat
                 meta_cat_dims={'sector': 12, 'role': 5},
                 meta_cont_dim=4,    # e.g. hist vol, mkt‑cap, …
                 emb=768, heads=8, depth=3, seq_len=523):
        super().__init__()

        # ---- sentence positional + dropout ----
        self.pos = nn.Embedding(seq_len + 1, sent_dim)
        self.drop = nn.Dropout(0.1)

        # ---- metadata encoder ----
        cat_embs = []
        for k, n in meta_cat_dims.items():
            cat_embs.append(nn.Embedding(n, 32))
        self.cat_embs = nn.ModuleList(cat_embs)
        self.cont_mlp = nn.Sequential(
            nn.Linear(meta_cont_dim, 64), nn.ReLU(),
            nn.Linear(64, 128))

        self.meta_proj = nn.Linear(32*len(meta_cat_dims) + 128, sent_dim)

        # ---- fusion transformer ----
        encoder_layer = nn.TransformerEncoderLayer(d_model=sent_dim,
                                                   nhead=heads,
                                                   batch_first=True)
        self.fuser = nn.TransformerEncoder(encoder_layer, depth)

        # ---- regressor ----
        self.head = nn.Sequential(
            nn.LayerNorm(sent_dim),
            nn.Linear(sent_dim, 256),
            nn.GELU(),
            nn.Linear(256, 2))

    def forward(self, sent_feats, meta_cat, meta_cont):
        """
        sent_feats : (B,T,1536)
        meta_cat   : list of (B,) tensors matching meta_cat_dims keys
        meta_cont  : (B, meta_cont_dim) float
        """
        B, T, _ = sent_feats.size()

        # build metadata token
        cat_vecs = [emb(c) for emb, c in zip(self.cat_embs, meta_cat)]
        meta_vec = torch.cat(cat_vecs + [self.cont_mlp(meta_cont)], dim=-1)
        meta_tok = self.meta_proj(meta_vec).unsqueeze(1)           # (B,1,E)

        # prepend [META] and add pos‑enc
        x = torch.cat([meta_tok, sent_feats], dim=1)               # (B,T+1,E)
        pos = self.pos(torch.arange(T+1, device=x.device))
        x = self.drop(x + pos)

        # fuse
        fused = self.fuser(x)[:, 0]                                # take [META] token
        return self.head(fused)                                    # (B,2)


################################################################################
# GUIR
################################################################################

class GUIR(nn.Module):
    def __init__(self, proj_dim=512, trans_dim=1024, heads=8, depth=2):
        super().__init__()
        # encoders (frozen or lightly tuneable)
        self.audio_enc = DashengBase()          # 768‑d
        self.text_enc  = RobertaModel.from_pretrained('roberta-base')  # 768‑d
        for p in (*self.audio_enc.parameters(), *self.text_enc.parameters()):
            p.requires_grad_(False)

        # projection heads
        self.proj_a = nn.Sequential(nn.Linear(768, proj_dim), nn.GELU(), nn.LayerNorm(proj_dim))
        self.proj_t = nn.Sequential(nn.Linear(768, proj_dim), nn.GELU(), nn.LayerNorm(proj_dim))

        # fusion + regression
        enc_layer = nn.TransformerEncoderLayer(d_model=trans_dim, nhead=heads, batch_first=True)
        self.fuser = nn.TransformerEncoder(enc_layer, depth)
        self.attn_vec = nn.Parameter(torch.randn(trans_dim))
        self.reg_head = nn.Sequential(
            nn.LayerNorm(trans_dim),
            nn.Linear(trans_dim, 256), nn.GELU(),
            nn.Linear(256, 2)
        )

        # learnable SigLip temperature / bias
        self.tau  = nn.Parameter(torch.tensor(0.07))
        self.beta = nn.Parameter(torch.tensor(-10.0))

    def forward(self, audio_sent, text_sent, labels=None):
        B, T, _ = audio_sent.size()
        # encoders
        a_feat = self.audio_enc(audio_sent)              # (B,T,768)
        t_feat = self.text_enc(text_sent).last_hidden_state

        # projections for contrastive
        a_proj = F.normalize(self.proj_a(a_feat.reshape(-1,768)), dim=-1)
        t_proj = F.normalize(self.proj_t(t_feat.reshape(-1,768)), dim=-1)

        # sentence concat -> Transformer
        sent_fused = torch.cat([a_feat, t_feat], dim=-1)  # (B,T,1536)
        sent_fused = self.fuser(sent_fused)               # (B,T,1024)

        # attention pooling
        α = torch.softmax(torch.tanh(sent_fused @ self.attn_vec), dim=1).unsqueeze(-1)
        meeting_emb = (sent_fused * α).sum(dim=1)        # (B,1024)

        preds = self.reg_head(meeting_emb)               # (B,2)

        if labels is None:
            return preds

        # Sigmoid contrastive loss
        score = torch.sigmoid((a_proj @ t_proj.T) / self.tau + self.beta)
        diag  = torch.eye(score.size(0), device=score.device).bool()
        L_pos = -torch.log(score[diag]).mean()
        L_neg = -torch.log(1 - score[~diag]).mean()
        L_sig = (L_pos + L_neg) / 2

        L_mse = F.mse_loss(preds, labels)
        return preds, L_mse + 0.1 * L_sig


################################################################################
# EarningsM2D2
################################################################################

class EarningsM2D2(nn.Module):
    def __init__(self, meta_dim=64, sent_emb=768, proj=512, fuse_dim=1024):
        super().__init__()
        # --- towers ------------------------------------------------------
        self.audio_enc = AudioViT_M2D_Base()      # 768‑d
        self.text_enc  = AutoModel.from_pretrained('ProsusAI/finbert')  # 768‑d

        # --- projectors (learnable during stage‑1/2) ---------------------
        self.proj_a = nn.Sequential(nn.Linear(768, proj), nn.GELU(), nn.LayerNorm(proj))
        self.proj_t = nn.Sequential(nn.Linear(768, proj), nn.GELU(), nn.LayerNorm(proj))

        # --- fusion -------------------------------------------------------
        enc_layer = nn.TransformerEncoderLayer(d_model=fuse_dim, nhead=8, batch_first=True)
        self.fuser = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.pos   = nn.Parameter(torch.randn(1, 501, fuse_dim))

        # metadata token
        self.meta_proj = nn.Linear(meta_dim, fuse_dim)

        # attention pooling
        self.query = nn.Parameter(torch.randn(fuse_dim))
        # regressor
        self.head = nn.Sequential(
            nn.LayerNorm(fuse_dim),
            nn.Linear(fuse_dim, 256), nn.GELU(),
            nn.Linear(256, 2)
        )

    def forward(self, a_sent, t_ids, meta):
        """
        a_sent : (B,T,Mel,Time) spectrogram tensor
        t_ids  : token ids for transcripts (B,T,L)
        meta   : (B, meta_dim)
        """
        B,T,*_ = a_sent.shape
        # towers
        a_feat = self.audio_enc(a_sent.reshape(-1,*a_sent.shape[2:])) \
                     .view(B,T,-1)                 # (B,T,768)
        t_feat = self.text_enc(t_ids.reshape(-1,t_ids.size(-1))).last_hidden_state[:,0] \
                     .view(B,T,-1)                 # [CLS] per sentence

        # project & contrastive vectors
        a_proj = F.normalize(self.proj_a(a_feat.reshape(-1,768)), dim=-1)
        t_proj = F.normalize(self.proj_t(t_feat.reshape(-1,768)), dim=-1)

        # late fusion for regression
        sent_fused = torch.cat([a_feat, t_feat], dim=-1)  # (B,T,1536)
        sent_fused = torch.cat([self.meta_proj(meta).unsqueeze(1), sent_fused], 1)
        sent_fused = sent_fused + self.pos[:,:sent_fused.size(1),:]

        z = self.fuser(sent_fused)                       # (B,T+1,1024)

        # attention pooling
        w = torch.softmax(torch.tanh(z @ self.query), dim=1).unsqueeze(-1)
        meeting = (z * w).sum(1)

        return meeting, a_proj, t_proj


################################################################################
# KRAMVol
################################################################################

class KRAMVol(nn.Module):
    def __init__(self, sent_dim=1536, rag_dim=256, heads=8, depth=4,
                 fuse_dim=1024, price_len=20, n_prices=1):
        super().__init__()

        # --- retrieval encoder frozen; here mocked as identity --------------
        self.rag_store = PreEncodedFMStore(rag_dim)   # returns (B,T,k,rag_dim)

        # --- IE transformer -------------------------------------------------
        encoder_layer = nn.TransformerEncoderLayer(d_model=fuse_dim,
                                                   nhead=heads,
                                                   batch_first=True)
        self.ie = nn.TransformerEncoder(encoder_layer, depth)
        self.proj_in = nn.Linear(sent_dim + rag_dim, fuse_dim)

        # attention pooling
        self.q = nn.Parameter(torch.randn(fuse_dim))

        # --- Autoformer for price -------------------------------------------
        self.auto_enc = AutoformerEncoder(fuse_dim, layers=2)
        self.auto_dec = ConditionalAutoDecoder(fuse_dim, cond_dim=fuse_dim)

        # --- heads ----------------------------------------------------------
        self.head = nn.Sequential(
            nn.LayerNorm(fuse_dim),
            nn.Linear(fuse_dim, 256), nn.GELU(),
            nn.Linear(256, 2)
        )

    def forward(self, sent_emb, price_series):
        """
        sent_emb    : (B,T,1536)  audio+text concatenated
        price_series: (B, price_len)
        """
        rag = self.rag_store(sent_emb)                 # (B,T,k,rag_dim)
        rag = rag.flatten(2)                           # concat k slots
        x   = torch.cat([sent_emb, rag], dim=-1)
        x   = self.proj_in(x)

        z   = self.ie(x)                               # (B,T,fuse_dim)
        w   = torch.softmax(torch.tanh(z @ self.q), 1).unsqueeze(-1)
        meet = (z * w).sum(1)                         # (B,fuse_dim)

        # price conditioning
        trend, seas = self.auto_enc(price_series)
        pred_price  = self.auto_dec((trend, seas), cond=meet)

        # combine meeting embedding + decoder context
        out = self.head(meet + pred_price)
        return out


################################################################################
# KRAMVol
################################################################################

class NumFusionVol(nn.Module):
    def __init__(self, sap_ckpt: str, audio_ckpt: str,
                 fuse_dim=1024, num_heads=8, depth=4):
        super().__init__()

        # ---------- towers -------------------------------------------------
        self.text_enc = AutoModel.from_pretrained(sap_ckpt)       # FinBERT‑SAP
        self.audio_enc = timm.create_model(audio_ckpt, pretrained=True)
        self.audio_enc.reset_classifier(0)                        # 768‑d

        # numeric projection head (128‑d)
        self.num_proj = nn.Linear(32 + 32 + 64, 128)              # cat+sign+log‑mag

        # sentence‑level projector
        self.sent_proj = nn.Linear(768 + 128 + 768, fuse_dim)     # text+num+audio

        # IE Transformer
        enc_layer = nn.TransformerEncoderLayer(fuse_dim, num_heads,
                                               dim_feedforward=4*fuse_dim,
                                               batch_first=True)
        self.ie = nn.TransformerEncoder(enc_layer, depth)

        # pooling
        self.pool_q = nn.Parameter(torch.randn(fuse_dim))

        # Autoformer heads (omitted for brevity)
        self.auto_enc = AutoformerEncoder(fuse_dim)
        self.auto_dec = AutoformerDecoder(fuse_dim, cond_dim=fuse_dim)

        # final regressor
        self.head = nn.Sequential(
            nn.LayerNorm(fuse_dim),
            nn.Linear(fuse_dim, 256),
            nn.GELU(),
            nn.Linear(256, 2)
        )

    # ---------------------------------------------------------------------
    def forward(self, txt_ids, num_feats, audio_feats,
                price_series=None, return_aux=False):

        # 1) text tower with SAP
        txt_out = self.text_enc(txt_ids).last_hidden_state          # (B*T,L,768)
        sent_txt = txt_out[:,0]                                     # [CLS] per sentence

        # 2) numeric sub‑vector
        num_vec = self.num_proj(num_feats)                          # (B*T,128)

        # 3) audio tower
        aud_vec = self.audio_enc.forward_features(audio_feats)      # (B*T,768)

        # 4) build sentence tokens
        sent = torch.cat([sent_txt, num_vec, aud_vec], dim=-1)      # (B*T,1,1664)
        sent = self.sent_proj(sent).view(B, T, -1)                  # (B,T,1024)

        # 5) (optional) append RAG snippets here …

        z = self.ie(sent)                                           # (B,T,1024)

        w = torch.softmax(torch.tanh(z @ self.pool_q), 1).unsqueeze(-1)
        meet = (z * w).sum(1)                                       # (B,1024)

        if price_series is not None:
            trend, seas = self.auto_enc(price_series)
            meet = meet + self.auto_dec((trend, seas), cond=meet)

        preds = self.head(meet)                                     # (B,2)

        if not return_aux:
            return preds

        # sentence‑level contrastive vecs for InfoNCE
        a_proj = F.normalize(aud_vec, dim=-1)
        t_proj = F.normalize(sent_txt, dim=-1)
        return preds, (a_proj, t_proj)


################################################################################
# NexTVol
################################################################################

class NexTVol(nn.Module):
    """
    Unified numeric‑aware, knowledge‑augmented, cross‑modal model
    for 2‑horizon volatility regression.
    """

    def __init__(self,
                 k_rag=2,         # snippets per sentence
                 sent_dim=768,
                 num_dim=128,
                 rag_dim=256,
                 fuse_dim=1024,
                 heads=8,
                 depth=4):
        super().__init__()

        # ==== PRE‑TRAINED ENCODERS (frozen) ===============================
        self.audio_enc = AudioMAE_Base()             # (B*T,768)
        self.text_enc  = FinBERT_SAP()               # (B*T,768)
        for p in (*self.audio_enc.parameters(),
                  *self.text_enc.parameters()):
            p.requires_grad_(False)

        # numeric vector already produced by SAP head
        self.num_dim = num_dim                       # (B*T,128) comes in forward

        # ==== RAG STORE (frozen) =========================================
        self.rag = PreEncodedFMStore(dim=rag_dim)    # returns (B,T,k,rag_dim)
        self.k_rag = k_rag

        # === Sentence → fuse_dim =========================================
        in_dim = sent_dim*2 + num_dim + rag_dim*k_rag
        self.proj_in = nn.Linear(in_dim, fuse_dim)

        # === Cross‑Modal IE Transformer ==================================
        enc_layer = nn.TransformerEncoderLayer(d_model=fuse_dim,
                                               nhead=heads,
                                               batch_first=True,
                                               dim_feedforward=fuse_dim*4,
                                               dropout=0.1)
        self.ie = nn.TransformerEncoder(enc_layer, num_layers=depth)

        # pooling
        self.pool_q = nn.Parameter(torch.randn(fuse_dim))

        # ===== Autoformer price head =====================================
        self.auto_enc = AutoformerEncoder(fuse_dim, layers=2)
        self.auto_dec = ConditionalAutoDecoder(fuse_dim, cond_dim=fuse_dim)

        # ===== Regressor ==================================================
        self.head = nn.Sequential(
            nn.LayerNorm(fuse_dim),
            nn.Linear(fuse_dim, 256), nn.GELU(),
            nn.Linear(256, 2)
        )

        # ===== Contrastive projection heads ==============================
        proj_dim = 512
        self.proj_a = nn.Linear(sent_dim, proj_dim)
        self.proj_t = nn.Linear(sent_dim, proj_dim)
        self.tau  = nn.Parameter(torch.tensor(0.07))
        self.beta = nn.Parameter(torch.tensor(-10.0))

        # log‑σ² parameters for uncertainty weighting (learned)
        self.log_sigma_mse   = nn.Parameter(torch.zeros(1))
        self.log_sigma_nce   = nn.Parameter(torch.zeros(1))
        self.log_sigma_sap   = nn.Parameter(torch.zeros(1))  # numeric aux

    # ------------------------------------------------------------------ #
    def forward(self, aud_in, txt_ids, num_feats, prices,
                return_loss=False, targets=None, sap_aux=None):
        """
        aud_in : (B,T,Mel,Time)    - spectrogram patches
        txt_ids: (B,T,L)           - token ids per sentence
        num_feats: (B,T,128)       - SAP numeric tensor
        prices : (B, 20)           - past 20‑d log returns
        """
        B,T = num_feats.size(0), num_feats.size(1)

        # --- encoders --------------------------------------------------
        a = self.audio_enc(aud_in.view(-1,*aud_in.shape[2:])).view(B,T,-1)
        txt_outputs = self.text_enc(txt_ids.view(-1, txt_ids.size(-1)))
        t = txt_outputs.last_hidden_state[:,0].view(B,T,-1)  # [CLS]

        # numeric vector already prepared: num_feats

        # --- RAG -------------------------------------------------------
        rag = self.rag(t)                       # (B,T,k,rag_dim)
        rag = rag.flatten(2)                    # (B,T,k*rag_dim)

        # --- build sentence tokens ------------------------------------
        sent = torch.cat([a, t, num_feats, rag], dim=-1)
        sent = self.proj_in(sent)               # (B,T,fuse_dim)

        # --- IE Transformer ------------------------------------------
        z = self.ie(sent)                       # (B,T,fuse_dim)

        # --- pooling --------------------------------------------------
        α = torch.softmax(torch.tanh(z @ self.pool_q), 1).unsqueeze(-1)
        meet = (z * α).sum(1)                   # (B,fuse_dim)

        # --- price conditioning --------------------------------------
        trend, seas = self.auto_enc(prices)     # (B,fuse_dim),(B,fuse_dim)
        price_ctx   = self.auto_dec((trend, seas), cond=meet)
        meet = meet + price_ctx

        preds = self.head(meet)                 # (B,2)

        if not return_loss:
            return preds

        # ===== losses =================================================
        # 1) volatility MSE
        mse = F.mse_loss(preds, targets)

        # 2) sentence‑level sigmoid contrastive
        a_proj = F.normalize(self.proj_a(a.reshape(-1,a.size(-1))), dim=-1)
        t_proj = F.normalize(self.proj_t(t.reshape(-1,t.size(-1))), dim=-1)
        score = torch.sigmoid((a_proj @ t_proj.T) / self.tau + self.beta)
        diag  = torch.eye(score.size(0), device=score.device).bool()
        nce_pos = -torch.log(score[diag]).mean()
        nce_neg = -torch.log(1-score[~diag]).mean()
        nce = 0.5*(nce_pos + nce_neg)

        # 3) SAP numeric aux (masked‑number reconstruction)
        sap_loss = sap_aux     # assume pre‑computed scalar

        # Uncertainty weighting
        loss = (torch.exp(-self.log_sigma_mse)*mse + self.log_sigma_mse) \
             + (torch.exp(-self.log_sigma_nce)*nce + self.log_sigma_nce) \
             + (torch.exp(-self.log_sigma_sap)*sap_loss + self.log_sigma_sap)

        return preds, loss, {'mse': mse.item(),
                             'nce': nce.item(),
                             'sap': sap_loss.item()}



