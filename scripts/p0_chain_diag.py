# -*- coding: utf-8 -*-
"""
P0-D — 사슬 탈선 원인 분리 진단 (oracle-prefix rollout, 조건부 홉 생존율, key 정합 실측)
  A. oracle-prefix rollout: 매 스텝 gold 접두사를 강제하고 그 스텝의 토큰만 생성
     → free-running과의 갭 = exposure bias(생성 접두사 분포 이탈)의 몫
  B. 조건부 홉 생존율: P(hop t 정답 | hops <t 전부 정답), free-running 기준
  C. write/read key 정합: 같은 스팬 토큰에 대해 주입 문맥의 chain key와
     (gold-prefix) 읽기 문맥의 chain key의 cosine — "context-invariance 가정"의 실측
대상: soft read 32k 구성 (사슬 탈선 28%가 관측된 그 모델), heldout.

고정 manifest 지원(--manifest <path> [--limit N] [--load_mem <ckpt>]):
  지정 시 A/B(free-running vs oracle-prefix acc_full)를 자체 생성(신선한 시드 7777) 대신
  고정 manifest(results/p1_manifests/{dev,final,alias_dev}.jsonl)의 에피소드에서 채점한다
  (1,000판 규모 재현·분리용). C(key 정합)도 manifest 배치로 그대로 동작한다(로직 무변경,
  입력 배치 dict의 출처만 바뀜 — e2_6b_natural_span.py의 manifest_batches()와 동일 변환).
  --load_mem은 --mem의 별칭(우선순위 높음) — e2_6b_natural_span.py 관례(--load_mem)와
  이름을 맞추기 위함, 기존 --mem 호출도 그대로 동작한다.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from e2_5c_score_key_selector import ScoreKeyMemory, token_surprisal, build_feats, parse_kv  # noqa: E402
from e2_6b_natural_span import NaturalSpanMaker  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MEM = parse_kv(sys.argv, "--load_mem", parse_kv(sys.argv, "--mem", "results/e2_6/e2_8b_soft_32k_mem.pt"))
N_EP = int(parse_kv(sys.argv, "--episodes", "96"))
MANIFEST = parse_kv(sys.argv, "--manifest", "")   # 지정 시 에피소드를 이 jsonl에서 로드(자체 생성 대신)
LIMIT = int(parse_kv(sys.argv, "--limit", "0"))   # manifest 앞 N판만(스모크용). 0=전체
TAU_START, TAU_CHAIN, SPAN_CAP, TAU_READ = 2.0, 2.0, 8, 0.1
L_HID, KEY_HS = 6, 1
HEADS = [(3, 6), (1, 2), (0, 4)]
MAXH = 6  # 보고할 최대 홉

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True,
                                             attn_implementation="eager").to(dev).eval()
d = model.config.n_embd
mem = ScoreKeyMemory(d, n_heads_feat=3).to(dev)
mem.load_state_dict(torch.load(MEM, map_location=dev))
mem.eval()
layer_module = model.transformer.h[L_HID]
kmod = model.transformer.h[KEY_HS - 1]
NaturalSpanMaker.nat_mode = "heldout_forms"
mk = None if MANIFEST else NaturalSpanMaker(tok, dev, 7777)  # 신선한 스트림 (manifest 모드에선 미사용)


def manifest_batch(device, r):
    """e2_6b_natural_span.py의 manifest_batches()/p0_baselines.py의 manifest_batch()와 동일한
    변환 — 표준 batch dict(prepare()/rollout()/key_alignment()가 기대하는 형식) 재현."""
    iid = torch.tensor(r["inject_ids"], device=device).unsqueeze(0)
    qid = torch.tensor(r["query_ids"], device=device).unsqueeze(0)
    return {"inject_ids": iid, "inject_mask": torch.ones_like(iid),
            "query_ids": qid, "query_mask": torch.ones_like(qid),
            "target_token_ids": r["target_ids"],
            "inject_value_pos": torch.tensor([r["value_pos"]], device=device),
            "inject_key_pos": torch.tensor([r["key_pos"]], device=device),
            "query_key_pos": r["query_key_pos"]}


def load_manifest_records(path, limit=0):
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    if limit and limit > 0:
        recs = recs[:limit]
    return recs


@torch.no_grad()
def prepare(b):
    """write 수행 → (K,V 슬롯, inject hk, 질의 q_sel/kq 준비물) 반환"""
    ids = b["inject_ids"][0]; n = int(b["inject_mask"][0].sum())
    out = model(ids[:n].unsqueeze(0), output_hidden_states=True, output_attentions=True, use_cache=False)
    h = out.hidden_states[L_HID + 1][0, :n]
    hk = out.hidden_states[KEY_HS][0, :n]
    surp = token_surprisal(out.logits[0], ids, n)
    att = [out.attentions[L][0, H, :n, :n] for (L, H) in HEADS]
    vps = [i for i in range(1, n) if float(surp[i]) > TAU_START and (i == 1 or float(surp[i]) > float(surp[i - 1]))]
    feats = [build_feats(att, surp, vp) for vp in vps]
    _, wks = mem.write_episode(h, feats, vps, hk=hk)
    slot_k = [k for _, k, *_ in wks]
    slot_v = [t[3] for t in wks]
    for st in vps:
        for pos in range(st + 1, min(st + SPAN_CAP + 1, n)):
            if surp[pos] > TAU_CHAIN:
                slot_k.append(mem.kappa(hk[pos - 1].float()))
                slot_v.append(mem.Wv(h[pos].float()))
    K = torch.stack(slot_k); V = torch.stack(slot_v)
    q_ids = b["query_ids"][0]; qn = int(b["query_mask"][0].sum())
    qo = model(q_ids[:qn].unsqueeze(0), output_attentions=True, use_cache=False)
    qs = token_surprisal(qo.logits[0], q_ids, qn)
    fq = build_feats([qo.attentions[L][0, H, :qn, :qn] for (L, H) in HEADS], qs, qn)
    q_sel = (fq @ mem.w / torch.exp(mem.log_temp).clamp(0.1, 10)).softmax(-1) if fq is not None else None
    return K, V, hk, ids, n, q_ids, qn, q_sel


@torch.no_grad()
def rollout(K, V, q_ids, qn, q_sel, tgt, oracle_prefix):
    """oracle_prefix=True면 매 스텝 gold 접두사 강제. 홉별 정답 여부 리스트 반환."""
    state, pos_state = {}, {"positions": []}

    def hook_key(m, i, o):
        hh = o[0] if isinstance(o, tuple) else o
        state["hk_row"] = hh[0].float()
        state["kq"] = mem.kappa(q_sel @ hh[0, :q_sel.shape[0]].float()) if q_sel is not None else mem.kappa(hh[0, qn-1])

    def hook(m, i, o):
        hh = o[0] if isinstance(o, tuple) else o
        h2 = hh.clone()
        for p in pos_state["positions"]:
            kq = mem.kappa(state["hk_row"][p]) if p > qn - 1 else state["kq"]
            a = ((K @ kq) / TAU_READ).softmax(-1)
            h2[0, p] = h2[0, p] + (mem.alpha * mem.out(a @ V)).to(hh.dtype)
        return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2

    hds = [kmod.register_forward_hook(hook_key), layer_module.register_forward_hook(hook)]
    correct = []
    cur = q_ids[:qn].clone()
    try:
        for i in range(len(tgt)):
            pos_state["positions"] = list(range(qn - 1, cur.shape[0]))
            o2 = model(cur.unsqueeze(0), use_cache=False)
            nxt = int(o2.logits[0, -1].argmax())
            correct.append(int(nxt == tgt[i]))
            feed = tgt[i] if oracle_prefix else nxt   # oracle: gold 접두사 강제
            cur = torch.cat([cur, torch.tensor([feed], device=dev)])
    finally:
        for hd in hds:
            hd.remove()
    return correct


@torch.no_grad()
def key_alignment(hk_inj, ids, n, b, q_ids, qn, tgt):
    """홉 i≥1: 주입 문맥 chain key vs gold-prefix 읽기 문맥 chain key의 cos (같은 토큰)"""
    ovps = b["inject_value_pos"][0].tolist()
    ti_vp = next((vp for vp in ovps if vp < n and int(ids[vp]) == tgt[0]), None)
    if ti_vp is None:
        return []
    cos = []
    for i in range(1, min(len(tgt), MAXH)):
        inj_pos = ti_vp + i - 1                      # write 시 chain key 위치 = 직전 토큰
        if inj_pos >= n or int(ids[inj_pos + 1] if inj_pos + 1 < n else -1) != tgt[i]:
            cos.append(None); continue
        cur = torch.cat([q_ids[:qn], torch.tensor(tgt[:i], device=dev)])
        out = model(cur.unsqueeze(0), output_hidden_states=True, use_cache=False)
        hk_read = out.hidden_states[KEY_HS][0, -1]   # gold 접두사 끝 = 토큰 i-1
        a = mem.kappa(hk_inj[inj_pos].float()); bb = mem.kappa(hk_read.float())
        cos.append(float((a @ bb).item()))
    return [c for c in cos if c is not None]


if MANIFEST:
    episode_records = load_manifest_records(MANIFEST, limit=LIMIT)
    N_EP = len(episode_records)

    def next_batch(idx):
        return manifest_batch(dev, episode_records[idx])
else:
    def next_batch(idx):
        return mk.make_batch(n_facts=8)

free_hop = [[0, 0] for _ in range(MAXH)]   # [정답수, 조건부시행수]
orac_hop = [[0, 0] for _ in range(MAXH)]
aligns = []
free_full = orac_full = 0
for ep in range(N_EP):
    b = next_batch(ep)
    K, V, hk_inj, ids, n, q_ids, qn, q_sel = prepare(b)
    tgt = b["target_token_ids"]
    fr = rollout(K, V, q_ids, qn, q_sel, tgt, oracle_prefix=False)
    orc = rollout(K, V, q_ids, qn, q_sel, tgt, oracle_prefix=True)
    free_full += int(all(fr)); orac_full += int(all(orc))
    alive = True
    for i in range(min(len(tgt), MAXH)):
        if alive:
            free_hop[i][1] += 1; free_hop[i][0] += fr[i]
            alive = bool(fr[i])
        orac_hop[i][1] += 1; orac_hop[i][0] += orc[i]
    aligns.extend(key_alignment(hk_inj, ids, n, b, q_ids, qn, tgt))

_src_desc = f"manifest {MANIFEST}({N_EP}판)" if MANIFEST else f"heldout {N_EP}판, 신선한 시드"
print(f"== P0-D 사슬 진단 ({MEM}, {_src_desc}) ==")
print(f"acc_full: free-running {free_full/N_EP:.3f} | oracle-prefix {orac_full/N_EP:.3f}"
      f"   ← 갭 = exposure bias의 몫")
print(f"{'hop':>4} {'free 조건부생존':>16} {'oracle-prefix':>14}")
for i in range(MAXH):
    f = f"{free_hop[i][0]/free_hop[i][1]:.2f} ({free_hop[i][1]})" if free_hop[i][1] else "-"
    o = f"{orac_hop[i][0]/orac_hop[i][1]:.2f} ({orac_hop[i][1]})" if orac_hop[i][1] else "-"
    print(f"{i:>4} {f:>16} {o:>14}")
if aligns:
    t = torch.tensor(aligns)
    print(f"write/read chain-key cos (같은 토큰, 두 문맥): mean {t.mean():.3f} / min {t.min():.3f} / n={len(aligns)}")
