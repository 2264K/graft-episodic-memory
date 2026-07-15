# -*- coding: utf-8 -*-
"""
E2.5c -- unsupervised score-based key selector (ScoreKeyMemory)
==================================================================
write: value position = token surprisal top-k (unsupervised, confirmed in E2.5: AUC 0.97).
       key = a soft (softmax) selection over candidate preceding-token positions,
             score = w . [attention mass from a fixed set of probe heads (@vp-1),
                          surprisal, recency]
             -> only w (feature weights), temp, Wk/Wv/out, alpha are learned.
             No positional supervision is used.
query: query-side surprisal top-1 position as key (unsupervised, symmetric with write)
       -> memory lookup -> residual injection at the read position.
loss : recall cross-entropy only. Oracle positions are used for diagnostics only,
       never for training.

This module is included in the release because e2_6b_natural_span.py (the main
model) and the P0 baseline/diagnostic scripts import ScoreKeyMemory,
token_surprisal, build_feats, and parse_kv from it. The original development
version of this file also had its own standalone CLI training entry point
(`main()`), which built its training episodes on top of a templated
multi-relation harness (NatEpisodeMaker) from an earlier prototype script not
included in this release. That standalone entry point has been removed here
-- this file now only exposes the reusable library components that the
released scripts actually depend on.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_kv(argv, key, default):
    """Tiny sys.argv key-value CLI parser: `--key value` -> value, else default."""
    return argv[argv.index(key) + 1] if key in argv else default


class ScoreKeyMemory(nn.Module):
    def __init__(self, d, n_heads_feat=3, w_init=0.0, temp_init=1.0, alpha_init=0.3,
                 key_dim=0, key_mlp=0, dpfp_nu=0, key_softmax=0.0):
        super().__init__()
        D = key_dim if key_dim > 0 else d   # key space dimensionality (default: d, matches original behavior)
        self.dpfp_nu = dpfp_nu              # >0: DPFP nonlinear projection (output 2*D*nu -- Schlag+21)
        self.key_softmax = key_softmax      # >0: sparsify key via feature-axis softmax(k/tau) (tau->0 = hashing approx.)
        self.key_out_dim = 2 * D * dpfp_nu if dpfp_nu > 0 else D
        if key_mlp:
            self.Wk = nn.Sequential(nn.Linear(d, D, bias=False), nn.GELU(),
                                    nn.Linear(D, D, bias=False))
        else:
            self.Wk = nn.Linear(d, D, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.w = nn.Parameter(torch.full((n_heads_feat + 2,), float(w_init)))  # [heads..., surp, recency]
        self.log_temp = nn.Parameter(torch.log(torch.tensor([float(temp_init)])))

    def kappa(self, h):
        k = self.Wk(h.float())
        if self.dpfp_nu > 0:
            r = F.relu(torch.cat([k, -k], dim=-1))
            k = torch.cat([r * torch.roll(r, -v, dims=-1) for v in range(1, self.dpfp_nu + 1)], dim=-1)
        if self.key_softmax > 0:
            return (k / self.key_softmax).softmax(-1)   # sparse key (quasi one-hot, soft slot addressing)
        return k / (k.norm(dim=-1, keepdim=True) + 1e-6)

    def write_episode(self, h, feats_list, value_pos, hk=None):
        """h:[n,d] hidden states at the target layer. feats_list[i]: candidate features
        [vp-1, F] for write position vp. Returns M (differentiable delta-rule matrix)."""
        d = h.shape[-1]
        if hk is None:
            hk = h
        M = torch.zeros(d, self.key_out_dim, device=h.device)
        ks = []
        for vp, feats in zip(value_pos, feats_list):
            if feats is None:
                continue
            score = feats @ self.w / torch.exp(self.log_temp).clamp(0.1, 10)
            sel = score.softmax(-1)                       # [vp-1]
            key_h = sel @ hk[:feats.shape[0]].float()     # soft key hidden state (key layer)
            k = self.kappa(key_h)
            v = self.Wv(h[vp].float())
            delta = v - M @ k                             # write-time residual (what S hasn't captured yet)
            M = M + torch.outer(delta, k)                 # delta-rule (differentiable)
            ks.append((vp, k, key_h.detach(), v, delta))
        return M, ks


def token_surprisal(logits, ids, n):
    ce = F.cross_entropy(logits[:n-1].float(), ids[1:n], reduction="none")
    s = torch.zeros(n, device=logits.device); s[1:] = ce
    return s


def build_feats(att_rows, surp, vp):
    """Candidate features for k in [0, vp-1): [head1..3 attention mass @ row vp-1, surp(k)/10, recency]."""
    q = vp - 1
    if q < 1:
        return None
    cols = [r[q, :q] for r in att_rows]                   # each [q]
    rec = torch.exp(-(q - torch.arange(q, device=surp.device).float()) / 8.0)
    return torch.stack(cols + [surp[:q] / 10.0, rec], dim=-1)  # [q, F]
