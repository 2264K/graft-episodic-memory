# GRAFT — Companion Code

Companion code for the paper:

> **GRAFT: Learning LM-Native Latent Addressing for Episode-Scoped Memory in Frozen Transformers**

GRAFT (Gated Retrofit of Associative memory onto Frozen Transformers) is a post-hoc adapter that
lets a frozen transformer persist episode-scoped information across independent forward passes
without updating the backbone. It addresses writes and queries with a differentiable score over
the frozen model's own surprisal, recency, and attention signals, learned from next-token
supervision alone — no dedicated addressing network and no per-episode position labels. Storage
is itemized key-value slots (not a superposed matrix), read by softmax competition.

---

## Requirements

```
python>=3.10
torch>=2.1
transformers>=4.38
numpy>=1.24
scipy>=1.10      # optional: scripts/p2_paired_stats.py falls back to a pure-Python
                  # exact binomial test if scipy is unavailable
matplotlib>=3.7   # only needed for scripts/fig*.py
```

Install with:

```bash
pip install -r requirements.txt
```

All experiments in the paper use GPT-2 (`gpt2`, via `transformers`) and run on CPU or a single
GPU — nothing here requires multi-GPU or distributed training. Scripts load the tokenizer/model
with `local_files_only=True`; run once without that restriction (or `huggingface-cli download
gpt2`) to populate your local cache first.

---

## Layout

```
graft-episode-memory/
├── LICENSE                        # Apache-2.0
├── NOTICE
├── README.md
├── requirements.txt
├── scripts/
│   ├── e2_6b_natural_span.py      # GRAFT model: write/query/chain-link logic, training + eval loop
│   ├── e2_5c_score_key_selector.py  # ScoreKeyMemory module (write/read core, imported by the above)
│   ├── e2_4_naturalization.py     # entity-sampling helpers imported by the two files above
│   ├── p1_make_manifest.py        # deterministic dev/final/alias_dev manifest generator
│   ├── p2_make_nfacts_manifests.py  # deterministic n_facts in {4,16,32} manifest generator
│   ├── p0_baselines.py            # symbolic / robust-symbolic / oracle-KV / frozen-kNN baselines
│   ├── p0_chain_diag.py           # oracle-prefix rollout + conditional hop-survival diagnostic
│   ├── p2_paired_stats.py         # exact McNemar test + paired bootstrap CI
│   ├── fig1_overview.py           # Figure 1 (write/read schematic, no numeric data)
│   ├── fig2_chain.py              # Figure 2 (chain-addressing schematic, no numeric data)
│   └── fig3_load_scaling.py       # Figure 3 (memory-load scaling curve, numbers hardcoded from the paper)
└── results/
    └── p1_manifests/              # sealed, hash-verified evaluation manifests (see below)
```

---

## Quick start

All commands below pin `PYTHONHASHSEED=0` for deterministic episode generation (`p1_make_manifest.py`
and `p2_make_nfacts_manifests.py` assert this at import time). On Windows `cmd.exe`, use
`set PYTHONHASHSEED=0 && python ...` instead of the `VAR=val cmd` prefix shown here.

**1. Generate the sealed evaluation manifests** (dev/final/alias_dev; ~8 MB, already included
under `results/p1_manifests/` — re-run only to verify reproducibility or regenerate from scratch):

```bash
PYTHONHASHSEED=0 python scripts/p1_make_manifest.py
```

**2. Train GRAFT at the paper's headline "32k" configuration** (32,000 steps; itemized slots,
softmax-competitive read, surprisal rising-edge write gate, content-addressed chain links for
multi-token spans):

```bash
PYTHONHASHSEED=0 python scripts/e2_6b_natural_span.py --tag graft_32k_s6001 --seed 6001 \
  --steps 32000 --layer 6 --key_hs 1 --heads 3:6,1:2,0:4 \
  --tau_start 2.0 --chain 1 --tau_chain 2.0 --span_cap 8 --read_mode soft --tau_read 0.1
```

**3. Evaluate a trained checkpoint on the sealed final manifest:**

```bash
PYTHONHASHSEED=0 python scripts/e2_6b_natural_span.py --tag graft_32k_s6001_eval --steps 0 \
  --layer 6 --key_hs 1 --heads 3:6,1:2,0:4 --tau_start 2.0 --chain 1 --tau_chain 2.0 --span_cap 8 \
  --read_mode soft --tau_read 0.1 --load_mem results/e2_6/graft_32k_s6001_mem.pt \
  --manifest results/p1_manifests/final.jsonl --dump_eval results/e2_6/dump_graft_final.jsonl
```

**4. Score the training-free baselines** (symbolic / robust-symbolic / oracle-KV / frozen-kNN ×3)
on the same manifest:

```bash
PYTHONHASHSEED=0 python scripts/p0_baselines.py --manifest results/p1_manifests/final.jsonl \
  --graft 0 --dump_per_episode results/p0/dump_baselines_final.jsonl
```

(`--graft 0` skips re-scoring GRAFT itself here since this repo does not ship a pretrained
checkpoint; pass `--graft 1` once you have trained one and edited `GRAFT_MEM_PATH` in
`scripts/p0_baselines.py`, or point `--load_mem` at it in step 3 above instead.)

**5. Paired significance test** (exact McNemar + bootstrap CI) between two per-episode dumps
from steps 3/4:

```bash
PYTHONHASHSEED=0 python scripts/p2_paired_stats.py \
  --a results/e2_6/dump_graft_final.jsonl --a_col acc_full \
  --b results/p0/dump_baselines_final.jsonl --b_col knn \
  --n_boot 10000 --seed 0
```

For the memory-load scan (`n_facts` ∈ {4, 16, 32}), first run
`PYTHONHASHSEED=0 python scripts/p2_make_nfacts_manifests.py`, then repeat steps 3–5 against
`results/p1_manifests/nfacts{4,16,32}.jsonl`. For the chain-derailment diagnostic (exposure-bias
decomposition, conditional hop survival, write/read key-alignment), run
`PYTHONHASHSEED=0 python scripts/p0_chain_diag.py --manifest results/p1_manifests/final.jsonl --load_mem <ckpt>`.

---

## Results

Full-answer accuracy (`acc_full`) on the sealed 1,000-episode final manifest
(`results/p1_manifests/final.jsonl`, seeds 4001–4005, `PYTHONHASHSEED=0`):

| Method | acc_full | Notes |
| --- | --- | --- |
| **GRAFT, 32k steps (3-seed mean ± std)** | **0.740 ± 0.050** | headline result |
| Frozen kNN (semi-oracle: gold query position) | 0.685 | strongest training-free baseline |
| Symbolic string match | 0.250 | hand-coded floor |
| Oracle lexical KV | 1.000 | gold-span lookup, upper bound (not a competing method) |

GRAFT's advantage over the semi-oracle kNN baseline is load-dependent: kNN wins at 4 facts per
episode, but GRAFT's lead grows to +0.170 (mean) at 16 facts before both degrade at 32
(`scripts/fig3_load_scaling.py`). See the paper for the full table set (write-gate ablation,
read-mode decomposition, chain-derailment diagnostics, anti-triviality controls).

---

## Citation

```
Raen2264. GRAFT: Learning LM-Native Latent Addressing for Episode-Scoped Memory
in Frozen Transformers. Zenodo, 2026. https://doi.org/10.5281/zenodo.21367960
```

Paper (preprint, v1): https://doi.org/10.5281/zenodo.21367960

The author name **Raen2264** is a pseudonym; please retain it exactly as written.

---

## Licensing

- **Code**: Apache-2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Retain the copyright
  line and attribution clause (pseudonym `Raen2264`).
- **Paper**: CC BY 4.0. Reuse/adapt with credit to `Raen2264`.
