# -*- coding: utf-8 -*-
"""
E2.6b — 자연 영어 스팬 recall (E2.6a 연쇄주소지정 recipe를 자연문 value로 확장)
==================================================================
E2.6a에서 value를 "무작위 단일토큰 단어 나열"로 검증했던 연쇄 주소지정
(chain=1: 스팬 첫 토큰=entity key로 소프트주소, 이후 토큰=직전 토큰 어휘층
hidden으로 연쇄주소) 설계를, value가 "자연 영어 구(스팬)"인 경우로 확장한다.

예) inject: "Fact: Alice had pepperoni pizza and fried chicken for dinner yesterday."
    query : "Recall: Alice had"
    target: "pepperoni pizza and fried chicken" (greedy로 스팬 전체 복원)

E2.6a와의 핵심 차이 (MTP식 분업):
  - value 길이가 가변(스팬마다 다름) — value_len CLI 제거, 매 에피소드 target
    토큰 수만큼 teacher forcing / greedy 스텝을 돈다.
  - 연쇄 write가 "연속 선택 위치"가 아니라 "surprisal 게이트"로 링크 여부를
    결정한다: 시작점 st 이후 st+1..st+span_cap 범위를 훑되, 그 위치의
    surprisal이 --tau_chain을 넘는 경우만 링크를 쓴다. "and"/"for" 같은
    저-surprisal 연결어는 스킵 — 얼어붙은 LM이 스스로 채울 수 있다고 보고
    그 부분의 연상 학습은 담당하지 않는다(memory와 LM의 division of labor).
    스킵된 위치를 건너뛰어도 다음 고-surprisal 위치의 key는 "직전 토큰"
    (스킵 여부 무관, 시퀀스상 바로 앞 토큰)의 어휘층 hidden을 그대로 쓴다.

write   : value 시작 위치 = 토큰 surprisal top-k(--k_sel, 무감독, E2.5 확정 그대로).
          key = 어휘층(hidden_states[key_hs]) 소프트 혼합(점수제, w 공유, e2_6a와 동일).
          연쇄 링크는 위 tau_chain 게이트로 결정, span_cap개 위치까지만 본다.
query   : teacher forcing 학습 — q_full = 질의 토큰 + 정답 스팬 토큰들(가변 길이).
          kq는 질의 부분만의 pass1(soft 점수제)에서 한 번 고정 계산.
          pass2(q_full) 포워드 훅에서 read를 스팬 전 위치에 가산(첫 위치는 entity
          key, 이후 위치는 직전 토큰의 연쇄 key — e2_6a와 동일한 훅 구조).
eval    : teacher forcing 금지. target 길이만큼(채점자만 아는 길이, 생성기에는
          비공개) 자기회귀 greedy. 지표: acc_tok1 / acc_full / token_f1(멀티셋 F1)
          / no_mem_full(M 주입 없이 동일 greedy — 문형만으로 맞히는 베이스라인,
          낮아야 과제가 유효함을 보여줌).
학습 파라미터는 ScoreKeyMemory(mem) 뿐. 나머지(GPT-2)는 전부 동결.
"""
import sys, json, random
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from e2_5c_score_key_selector import ScoreKeyMemory, token_surprisal, build_feats, parse_kv  # noqa: E402
from e2_4_naturalization import REAL_ENTITIES, sample_entity  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


# ---- 자연 스팬 뱅크 ----
FOODS = [
    "pepperoni pizza", "fried chicken", "seafood pasta", "onion soup", "apple pie",
    "grilled salmon", "beef stew", "potato salad", "mushroom risotto", "chicken curry",
    "tomato soup", "beef tacos", "shrimp scampi", "vegetable stir-fry",
]
ACTIVITIES = [
    "a long walk in the park", "a movie at the cinema", "a game of chess",
    "a trip to the museum", "a swim at the beach", "a hike in the mountains",
    "a picnic by the lake", "a run around the block", "a visit to the library",
    "a ride on the ferris wheel",
]

# ---- 이벤트 문형 뱅크 ----
# 형식: (order, prefix, mid, suffix, span_type). 문장 = prefix+" "+E+mid+" "+SPAN+suffix (EV형만).
# E/SPAN 위치는 e2_6a와 동일한 누적 인코딩 트릭(s0/s1/s2/s3 encode-length)으로 계산.
TRAIN_EVENT_FORMS = [
    ("EV", "Fact:", " had", " for dinner yesterday.", "food"),
    ("EV", "", " enjoyed", " last night.", "food"),
    ("EV", "Report:", " was seen having", " at noon.", "food"),
    ("EV", "Yesterday,", " ate", " for lunch.", "food"),
    ("EV", "According to the diary,", " had", " for breakfast.", "food"),
    ("EV", "At the party,", " tried", ".", "food"),
    ("EV", "The chef noted that", " ordered", ".", "food"),
    ("EV", "Yesterday,", " went for", ".", "activity"),
    ("EV", "", " spent the afternoon on", ".", "activity"),
    ("EV", "It is said that", " went on", " over the weekend.", "activity"),
    ("EV", "Diary entry:", " went for", " after work.", "activity"),
    ("EV", "Last week,", " took part in", ".", "activity"),
]
HELDOUT_EVENT_FORMS = [  # 학습에 절대 미사용 — 문형 일반화 측정
    ("EV", "Word is that", " had", " this evening.", "food"),
    ("EV", "", " was spotted eating", " downtown.", "food"),
    ("EV", "The notes mention that", " indulged in", " before bed.", "food"),
    ("EV", "Later on,", " decided to go for", ".", "activity"),
    ("EV", "People say", " loved", " that day.", "activity"),
]
# 질의 문형: (qp, qm, span_type). q_str0 = qp+" "+E, q_str = q_str0+qm. target(스팬)이
# q_str 바로 뒤에 이어지도록 qm을 설계 — span_type이 맞는 것만 샘플.
QUERY_EVENT_FORMS = [
    ("Recall:", " had", "food"),
    ("So", " had", "food"),
    ("Q: what did", " eat? A:", "food"),
    ("Answer:", " went for", "activity"),
    ("So", " went for", "activity"),
    ("Recall:", " spent the day on", "activity"),
]


class NaturalSpanMaker:
    """이벤트 문형 + 자연 스팬(FOODS/ACTIVITIES) 조합으로 멀티팩트 에피소드를 만든다.
    e2_6a의 MultiTokValueMaker와 동일한 구조(단순 dict 배치)를 쓰되, value가
    단일토큰 단어 나열이 아니라 가변 길이 자연 스팬이다."""
    nat_mode = "train_forms"  # train_forms | heldout_forms

    def __init__(self, tok, device, seed):
        self.tok = tok
        self.device = device
        self.rng = random.Random(seed)

    def _forms(self):
        return {"train_forms": TRAIN_EVENT_FORMS, "heldout_forms": HELDOUT_EVENT_FORMS}[type(self).nat_mode]

    def _forms_by_type(self, span_type):
        return [f for f in self._forms() if f[4] == span_type]

    def _pad(self, id_rows):
        pad_id = self.tok.pad_token_id
        max_len = max(len(r) for r in id_rows)
        ids = torch.full((len(id_rows), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((len(id_rows), max_len), dtype=torch.long)
        for i, row in enumerate(id_rows):
            ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
            mask[i, :len(row)] = 1
        return ids.to(self.device), mask.to(self.device)

    def _sample_entities(self, n_facts):
        # 결정적: set(해시 순서 의존) 대신 순서보존 dedup — PYTHONHASHSEED 무관 재현성
        ents = []
        while len(ents) < n_facts:
            cand = sample_entity(self.rng)
            if cand not in ents:
                ents.append(cand)
        return ents

    def _make_span(self, span_type):
        if span_type == "food":
            if self.rng.random() < 0.5:
                f1, f2 = self.rng.sample(FOODS, 2)
                return f"{f1} and {f2}"
            return self.rng.choice(FOODS)
        return self.rng.choice(ACTIVITIES)

    def _inject_for_facts(self, entities, span_types):
        """e2_6a/e2_4의 누적 인코딩 트릭을 그대로 따른다(EV형만 사용).
        value_pos = 스팬의 '첫' 토큰 위치 = len(encode(prefix+E+mid))."""
        key_pos, value_pos, target_lists = [], [], []
        acc = ""
        for i, (entity, stype) in enumerate(zip(entities, span_types)):
            order, prefix, mid, suffix, _ = self.rng.choice(self._forms_by_type(stype))
            assert order == "EV"
            span_text = self._make_span(stype)
            lead = "" if i == 0 else " "
            E = " " + entity
            V = " " + span_text
            s0 = acc + lead + prefix
            s1 = s0 + E
            s2 = s1 + mid
            s3 = s2 + V
            acc = s3 + suffix
            key_pos.append(len(self.tok.encode(s1, add_special_tokens=False)) - 1)
            value_pos.append(len(self.tok.encode(s2, add_special_tokens=False)))
            target_lists.append(self.tok.encode(V, add_special_tokens=False))
        full_ids = self.tok.encode(acc, add_special_tokens=False)
        return full_ids, key_pos, value_pos, target_lists

    def make_batch(self, n_facts=8):
        entities = self._sample_entities(n_facts)
        span_types = [self.rng.choice(("food", "activity")) for _ in range(n_facts)]
        inj_ids, kp, vp, target_lists = self._inject_for_facts(entities, span_types)

        ti = self.rng.randrange(n_facts)
        stype = span_types[ti]
        qp, qm, _ = self.rng.choice([f for f in QUERY_EVENT_FORMS if f[2] == stype])
        q_str0 = qp + " " + entities[ti]
        q_str = q_str0 + qm
        q_ids = self.tok.encode(q_str, add_special_tokens=False)
        qk = len(self.tok.encode(q_str0, add_special_tokens=False)) - 1
        target_token_ids = target_lists[ti]

        inject_ids, inject_mask = self._pad([inj_ids])
        query_ids, query_mask = self._pad([q_ids])
        return {
            "inject_ids": inject_ids, "inject_mask": inject_mask,
            "query_ids": query_ids, "query_mask": query_mask,
            "target_token_ids": target_token_ids,
            "inject_value_pos": torch.tensor([vp], device=self.device),
            "inject_key_pos": torch.tensor([kp], device=self.device),
            "query_key_pos": qk,
        }


def token_f1(gen, target):
    """gen/target: 토큰 id 리스트. 멀티셋(Counter) 기준 F1."""
    if not gen or not target:
        return 0.0
    cg, ct = Counter(gen), Counter(target)
    inter = sum((cg & ct).values())
    if inter == 0:
        return 0.0
    p = inter / len(gen)
    r = inter / len(target)
    return 2 * p * r / (p + r)


def main():
    argv = sys.argv
    model_name = parse_kv(argv, "--model", "gpt2")
    heads = [(int(a.split(":")[0]), int(a.split(":")[1])) for a in parse_kv(argv, "--heads", "3:6,1:2,0:4").split(",")]
    steps = int(parse_kv(argv, "--steps", "8000"))
    n_facts = int(parse_kv(argv, "--n_facts", "8"))
    key_hs = int(parse_kv(argv, "--key_hs", "1"))
    w_init = float(parse_kv(argv, "--w_init", "1.0"))
    temp_init = float(parse_kv(argv, "--temp_init", "0.3"))
    alpha_init0 = float(parse_kv(argv, "--alpha_init0", "1.0"))
    lr = float(parse_kv(argv, "--lr", "1e-3"))
    tag = parse_kv(argv, "--tag", "e2_6b")
    seed = int(parse_kv(argv, "--seed", "0"))
    eval_eps = int(parse_kv(argv, "--eval_episodes", "48"))
    load_mem = parse_kv(argv, "--load_mem", "")
    L_hid = int(parse_kv(argv, "--layer", "6"))
    k_sel_arg = int(parse_kv(argv, "--k_sel", "48"))       # 0 = n_facts fallback (e2_6a 관례 유지)
    span_merge = int(parse_kv(argv, "--span_merge", "0"))  # 1 = 연속 선택 위치는 시작점만 write
    chain = int(parse_kv(argv, "--chain", "0"))            # 1 = 연쇄 key(스팬 후속 토큰) 사용
    tau_chain = float(parse_kv(argv, "--tau_chain", "2.0"))  # 연쇄 링크 surprisal 게이트
    span_cap = int(parse_kv(argv, "--span_cap", "8"))         # 연쇄 링크 후보 범위(st+1..st+span_cap)
    tau_start = float(parse_kv(argv, "--tau_start", "0.0"))
    gate_mode = parse_kv(argv, "--gate_mode", "edge")  # edge | all | random | topk (0-B)
    manifest = parse_kv(argv, "--manifest", "")        # 고정 평가 manifest(jsonl) — 지정 시 eval은 파일에서
    dump_eval = parse_kv(argv, "--dump_eval", "")      # 지정 시 manifest eval 에피소드별 0/1 채점을 jsonl로 기록
    demo = int(parse_kv(argv, "--demo", "0"))
    read_mode = parse_kv(argv, "--read_mode", "mat")   # mat | soft | hybrid(슬롯N+evict→delta압축 융합)
    tau_read = float(parse_kv(argv, "--tau_read", "0.1"))
    n_slots = int(parse_kv(argv, "--n_slots", "0"))    # >0: 슬롯 예산 (hybrid=초과분 M압축, soft=그냥 폐기)
    slot_store = parse_kv(argv, "--slot_store", "v")   # dual 모드 슬롯 내용물: v(full) | delta(잔차)
    key_softmax = float(parse_kv(argv, "--key_softmax", "0.0"))  # >0: feature축 softmax(k/τ) 희소 key
    dpfp = int(parse_kv(argv, "--dpfp", "0"))  # >0: DPFP nu (비선형 준직교화 — softread와 첫 조합)
    replay = int(parse_kv(argv, "--replay", "0"))          # >0: M을 replay sweep으로 재구축 (consolidation)
    consol_rule = parse_kv(argv, "--consol_rule", "oja")   # oja | delta (replay 시 규칙)  # >0: eval 처음 N판의 inject/query/target/생성문 출력   # >0이면 top-k 대신 surprisal 문턱으로 시작점 선택
    feat_mask_arg = parse_kv(argv, "--feat_mask", "1,1,1,1,1")  # 특징 절제: [head1,head2,head3,surp,recency] 순서.
    # 0으로 마스크된 특징은 write/query 양쪽 build_feats 출력에서 그 자리를 0으로 고정 →
    # score=feats@w에 기여 0 → 해당 w 성분의 gradient도 항상 0(무효화). 기본 "1,1,1,1,1" = 무변화(하위호환).
    outdir = Path("results/e2_6"); outdir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed); random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat_mask_vals = [float(x) for x in feat_mask_arg.split(",")]
    assert len(feat_mask_vals) == len(heads) + 2, (
        f"--feat_mask 길이({len(feat_mask_vals)})가 특징 수(len(heads)+2={len(heads) + 2})와 다릅니다")
    feat_mask_t = torch.tensor(feat_mask_vals, device=device)

    def apply_feat_mask(feats):
        """build_feats() 출력 [q, F]의 마지막 축(특징)을 feat_mask_t로 마스킹. None은 그대로 통과."""
        return feats * feat_mask_t if feats is not None else None

    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, local_files_only=True, trust_remote_code=True,
                                                 attn_implementation="eager").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    d = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.n_embd
    layer_module = model.transformer.h[L_hid] if hasattr(model, "transformer") else model.model.layers[L_hid]

    mem = ScoreKeyMemory(d, n_heads_feat=len(heads), w_init=w_init, temp_init=temp_init,
                         alpha_init=alpha_init0, key_softmax=key_softmax, dpfp_nu=dpfp).to(device)
    if read_mode in ("hybrid", "dual"):
        import torch.nn as _nn
        mem.fuse = _nn.Parameter(torch.tensor(-1.0, device=device))  # sigmoid(-1)≈0.27 시작
    if load_mem:
        mem.load_state_dict(torch.load(load_mem, map_location=device))
    opt = torch.optim.Adam(mem.parameters(), lr=lr)

    sep_key_layer = key_hs >= 0 and key_hs != L_hid + 1
    if sep_key_layer:
        assert key_hs <= L_hid, "key_hs must be <= L_hid (인과 순서)"
        kmod = (model.transformer.h[key_hs - 1] if hasattr(model, "transformer")
                else model.model.layers[key_hs - 1]) if key_hs >= 1 else (
                model.transformer.drop if hasattr(model, "transformer") else model.model.embed_tokens)
    else:
        kmod = None

    def episode_forward(ids_row, mask_row, need_grad=False):
        n = int(mask_row.sum())
        ctx = torch.enable_grad() if need_grad else torch.no_grad()
        with ctx:
            out = model(ids_row[:n].unsqueeze(0), output_hidden_states=True, output_attentions=True, use_cache=False)
        h = out.hidden_states[L_hid + 1][0, :n]
        hk = out.hidden_states[key_hs][0, :n] if key_hs >= 0 else h
        surp = token_surprisal(out.logits[0], ids_row, n)
        att_rows = [out.attentions[L][0, H, :n, :n] for (L, H) in heads]
        return h, hk, surp, att_rows, n

    def write_episode(b, train):
        ids = b["inject_ids"][0]; mask = b["inject_mask"][0]
        h, hk, surp, att_rows, n = episode_forward(ids, mask, need_grad=train)
        if tau_start > 0:
            # 문턱 + rising-edge: 직전보다 surprisal이 '상승'하는 지점만 시작 후보
            # (자연문에서 엔티티→동사→스팬 run 융합으로 merge가 스팬 시작을 삼키는 문제 대응)
            vps_all = [i for i in range(1, n)
                       if float(surp[i]) > tau_start and (i == 1 or float(surp[i]) > float(surp[i - 1]))]
            if gate_mode != "edge":
                n_sel = max(1, len(vps_all))            # write 수 매칭 (0-B: 게이트 정체성 절제)
                if gate_mode == "all":
                    vps_all = list(range(1, n))
                elif gate_mode == "random":
                    import random as _r
                    vps_all = sorted(_r.Random(int(surp.sum() * 1000)).sample(range(1, n), min(n_sel, n - 1)))
                elif gate_mode == "topk":
                    vps_all = sorted(torch.topk(surp[1:], min(n_sel, n - 2)).indices.add(1).tolist())
        else:
            k_sel = min(k_sel_arg if k_sel_arg > 0 else n_facts, max(1, n - 2))
            vps_all = sorted(torch.topk(surp[1:], k_sel).indices.add(1).tolist())
        sel_set = set(vps_all)
        vps = [vp for vp in vps_all if vp - 1 not in sel_set] if span_merge else vps_all
        feats = [apply_feat_mask(build_feats(att_rows, surp, vp)) for vp in vps]
        h_use = h.detach() if not train else h
        hk_use = hk.detach() if not train else hk
        M, wks = mem.write_episode(h_use, feats, vps, hk=hk_use)
        slot_k = [k for _, k, *_ in wks]
        slot_v = [t[3] for t in wks]
        slot_s = [float(surp[vp]) for vp, *_ in wks]   # eviction score = write 시점 surprise
        slot_d = [t[4] for t in wks]                    # write-시점 잔차 (dual/resid용)
        n_links = 0
        if chain:
            # surprisal 게이트: st+1..st+span_cap 범위를 순회하며 surp(pos) > tau_chain인
            # 위치만 링크 write. 선택집합(sel_set) 무관 — 저-surprisal 연결어는 그냥 스킵.
            for st in vps:
                end = min(st + span_cap + 1, n)
                for pos in range(st + 1, end):
                    if surp[pos] > tau_chain:
                        kc = mem.kappa(hk_use[pos - 1].float())
                        vc = mem.Wv(h_use[pos].float())
                        dc = vc - M @ kc
                        M = M + torch.outer(dc, kc)
                        slot_k.append(kc); slot_v.append(vc); slot_s.append(float(surp[pos])); slot_d.append(dc)
                        n_links += 1
        vset = set(b["inject_value_pos"][0].tolist())
        v_hit = len(vset & set(vps)) / max(1, len(vset))
        avg_links = n_links / max(1, len(vps))
        if replay > 0 and slot_k:
            # consolidation: 단일 패스 delta 대신, 판 내 write 전체를 replay sweep으로 M 재구축
            # (E2.10 토이 확정: Oja 저속 replay = exact 유지 + 근사질의 강건성 천장)
            M = torch.zeros(h.shape[-1], mem.key_out_dim, device=h.device)
            for _ in range(replay):
                for kk, vv in zip(slot_k, slot_v):
                    if consol_rule == "oja":
                        vn = vv / (vv.norm() + 1e-6)   # 감쇠는 단위벡터로 (β·‖v‖² 폭발 방지 — 토이는 v가 단위였음)
                        M = M + 0.5 * (torch.outer(vv, kk) - torch.outer(vn, vn) @ M)
                    else:
                        M = M + torch.outer(vv - M @ kk, kk)
        if read_mode == "dual" and slot_k:
            # S=주기억(전체 delta 누적 유지), 슬롯=보정기. eviction = ‖δ‖ 낮은 순
            # (S가 잘 외운 것부터 버림 — 충돌로 뭉개진 항목이 자동으로 슬롯 보호를 받음)
            payload = slot_d if slot_store == "delta" else slot_v
            if n_slots > 0 and len(slot_k) > n_slots:
                order = sorted(range(len(slot_k)), key=lambda i: float(slot_d[i].norm()))
                keep = set(order[len(slot_k) - n_slots:])
                slot_k = [slot_k[i] for i in range(len(slot_k)) if i in keep]
                payload = [payload[i] for i in range(len(payload)) if i in keep]
            KV = (torch.stack(slot_k), torch.stack(payload))
            return (M, KV), v_hit, avg_links
        if read_mode in ("soft", "itemlin") and n_slots > 0 and len(slot_k) > n_slots:
            # 대조군: 예산 초과분을 압축 없이 그냥 폐기 (저-surprise 우선)
            order = sorted(range(len(slot_k)), key=lambda i: (slot_s[i], i))
            keep = set(order[len(slot_k) - n_slots:])
            slot_k = [slot_k[i] for i in range(len(slot_k)) if i in keep]
            slot_v = [slot_v[i] for i in range(len(slot_v)) if i in keep]
        if read_mode == "hybrid" and slot_k:
            # 선택 B: 버리는 대신 굳힌다 — 초과분(저-surprise 우선, 동점시 오래된 것)을 delta-rule로 M_h에 압축
            order = sorted(range(len(slot_k)), key=lambda i: (slot_s[i], i))
            n_evict = max(0, len(slot_k) - n_slots)
            M_h = torch.zeros(h.shape[-1], mem.key_out_dim, device=h.device)
            keep = set(order[n_evict:])
            for i in order[:n_evict]:
                ke, ve = slot_k[i], slot_v[i]
                M_h = M_h + torch.outer(ve - M_h @ ke, ke)
            slot_k = [slot_k[i] for i in range(len(slot_k)) if i in keep]
            slot_v = [slot_v[i] for i in range(len(slot_v)) if i in keep]
            M = M_h  # hybrid의 M = 압축(evicted)분만
        KV = (torch.stack(slot_k), torch.stack(slot_v)) if slot_k else None
        return (M, KV), v_hit, avg_links

    def query_pass1(b):
        """질의 부분(q_ids[:qn])만으로 soft 점수제 q_sel 계산 (타깃 누출 방지)."""
        q_ids = b["query_ids"][0]; q_mask = b["query_mask"][0]
        qn = int(q_mask.sum())
        with torch.no_grad():
            qo = model(q_ids[:qn].unsqueeze(0), output_attentions=True, use_cache=False)
            qsurp = token_surprisal(qo.logits[0], q_ids, qn)
            q_att = [qo.attentions[L][0, H, :qn, :qn] for (L, H) in heads]
            fq = apply_feat_mask(build_feats(q_att, qsurp, qn))
        q_sel = None
        if fq is not None:
            q_score = fq @ mem.w / torch.exp(mem.log_temp).clamp(0.1, 10)  # w에 질의 gradient 개방
            q_sel = q_score.softmax(-1)
        return q_ids, qn, q_sel

    def make_hooks(MKV, q_sel, qn, pos_state):
        M, KV = MKV

        def read_of(kq):
            if read_mode == "soft" and KV is not None:
                Km, Vm = KV
                a = ((Km @ kq) / tau_read).softmax(-1)   # 슬롯 축 softmax — 경쟁적 검색
                return mem.out(a @ Vm)
            if read_mode == "itemlin" and KV is not None:
                Km, Vm = KV
                a = Km @ kq                              # 비정규 원값 가중 — softmax 정규화 효과 분리용
                return mem.out(a @ Vm)
            if read_mode == "dual" and KV is not None:
                Km, Vm = KV
                a = ((Km @ kq) / tau_read).softmax(-1)
                g = torch.sigmoid(mem.fuse)
                return mem.out(M @ kq + g * (a @ Vm))    # S 주기억 + softmax 보정 (full-V 또는 잔차)
            if read_mode == "hybrid" and KV is not None:
                Km, Vm = KV
                a = ((Km @ kq) / tau_read).softmax(-1)
                g = torch.sigmoid(mem.fuse)              # 압축 기억의 기여 게이트 (학습)
                return mem.out(a @ Vm + g * (M @ kq))
            return mem.out(M @ kq)
        """hook_key(선택, key_hs 분리층) + hook(주입층, pos_state['positions'] 위치들에 read 가산)."""
        state = {}

        def hook_key(module, inp, out_):
            hh = out_[0] if isinstance(out_, tuple) else out_
            state["hk_row"] = hh[0].float()  # 전 위치 key층 hidden (연쇄 key용)
            if q_sel is not None:
                state["kq"] = mem.kappa(q_sel @ hh[0, :q_sel.shape[0]].float())
            else:
                state["kq"] = mem.kappa(hh[0, qn - 1])

        def hook(module, inp, out_):
            hh = out_[0] if isinstance(out_, tuple) else out_
            if not sep_key_layer:
                state["hk_row"] = hh[0].float()
                if q_sel is not None:
                    state["kq"] = mem.kappa(q_sel @ hh[0, :q_sel.shape[0]].float())
                else:
                    state["kq"] = mem.kappa(hh[0, qn - 1])
            h2 = hh.clone()
            for p in pos_state["positions"]:
                if chain and p > qn - 1:
                    kq_p = mem.kappa(state["hk_row"][p])  # 직전 생성/정답 토큰(위치 p)로 연쇄 조회
                else:
                    kq_p = state["kq"]
                read = read_of(kq_p)
                h2[0, p] = h2[0, p] + (mem.alpha * read).to(hh.dtype)
            return (h2,) + tuple(out_[1:]) if isinstance(out_, tuple) else h2

        return hook_key, hook

    def run_episode(b, train=False):
        """train: teacher forcing으로 target 길이(가변)만큼 위치 CE 합산."""
        M, v_hit, avg_links = write_episode(b, train)
        q_ids, qn, q_sel = query_pass1(b)
        target_ids = b["target_token_ids"]
        tgt = torch.tensor(target_ids, device=q_ids.device, dtype=torch.long)
        vl = len(target_ids)

        pos_state = {"positions": list(range(qn - 1, qn - 1 + vl))}
        hook_key, hook = make_hooks(M, q_sel, qn, pos_state)
        handles = [layer_module.register_forward_hook(hook)]
        if sep_key_layer:
            handles.insert(0, kmod.register_forward_hook(hook_key))

        q_full = torch.cat([q_ids[:qn], tgt])
        try:
            ctx = torch.enable_grad() if train else torch.no_grad()
            with ctx:
                o2 = model(q_full.unsqueeze(0), use_cache=False)
        finally:
            for hd_ in handles:
                hd_.remove()

        logits = o2.logits[0, qn - 1: qn - 1 + vl].float()  # [vl, vocab]
        loss_ce = F.cross_entropy(logits, tgt, reduction="sum")
        pred = logits.argmax(-1)
        acc1 = int(int(pred[0]) == int(tgt[0]))
        acc_full = int(bool((pred == tgt).all()))
        return loss_ce, acc1, acc_full, v_hit, avg_links

    @torch.no_grad()
    def run_episode_eval(b, use_mem=True):
        """teacher forcing 금지. target 길이(채점자만 아는 값)만큼 자기회귀 greedy 생성.
        use_mem=False: 훅 없이(M 미주입) 동일 greedy — no_mem_full 베이스라인용."""
        target_ids = b["target_token_ids"]
        vl = len(target_ids)
        q_ids, qn, q_sel = query_pass1(b)

        handles = []
        pos_state = {"positions": []}
        n_slots_written = 0  # write 완료 후 메모리에 쌓인 (k,v) 슬롯 수 (앵커+연쇄 링크 전부)
        if use_mem:
            MKV, v_hit, avg_links = write_episode(b, train=False)
            _, KV = MKV
            n_slots_written = int(KV[0].shape[0]) if KV is not None else 0
            hook_key, hook = make_hooks(MKV, q_sel, qn, pos_state)
            handles = [layer_module.register_forward_hook(hook)]
            if sep_key_layer:
                handles.insert(0, kmod.register_forward_hook(hook_key))
        else:
            v_hit, avg_links = 0.0, 0.0

        cur = q_ids[:qn].clone()
        gen = []
        try:
            for _ in range(vl):
                if use_mem:
                    # train(전 스팬 위치 동시 주입)과 분포 일치: qn-1부터 현재 끝까지 전부 주입
                    pos_state["positions"] = list(range(qn - 1, cur.shape[0]))
                out = model(cur.unsqueeze(0), use_cache=False)
                nxt = int(out.logits[0, -1].argmax())
                gen.append(nxt)
                cur = torch.cat([cur, torch.tensor([nxt], device=cur.device)])
        finally:
            for hd_ in handles:
                hd_.remove()

        acc1 = int(gen[0] == target_ids[0])
        acc_full = int(gen == target_ids)
        f1 = token_f1(gen, target_ids)
        return acc1, acc_full, f1, v_hit, avg_links, gen, n_slots_written

    # ---- train ----
    NaturalSpanMaker.nat_mode = "train_forms"
    maker = NaturalSpanMaker(tok, device, seed + 77)
    logp = open(outdir / f"log_{tag}_train.jsonl", "w")
    accum, ACC = 0, 4
    opt.zero_grad()
    for step in range(steps + 1):
        b = maker.make_batch(n_facts=n_facts)
        loss_ce, acc1, acc_full, v_hit, avg_links = run_episode(b, train=True)
        loss = loss_ce / ACC
        loss.backward()
        accum += 1
        if accum == ACC:
            torch.nn.utils.clip_grad_norm_(mem.parameters(), 1.0)
            opt.step(); opt.zero_grad(); accum = 0
        if step % 200 == 0:
            rec = {"step": step, "loss": round(float(loss_ce), 3),
                   "acc1": acc1, "acc_full": acc_full, "v_hit": round(v_hit, 2),
                   "n_links": round(avg_links, 2),
                   "alpha": round(float(mem.alpha), 3), "w": [round(float(x), 2) for x in mem.w]}
            logp.write(json.dumps(rec) + "\n"); logp.flush()
            print("[e2_6b]", json.dumps(rec), flush=True)
    logp.close()

    # ---- eval ----
    def manifest_batches(path):
        import json as _j
        for line in open(path, encoding="utf-8"):
            r = _j.loads(line)
            iid = torch.tensor(r["inject_ids"], device=device).unsqueeze(0)
            qid = torch.tensor(r["query_ids"], device=device).unsqueeze(0)
            yield {"inject_ids": iid, "inject_mask": torch.ones_like(iid),
                   "query_ids": qid, "query_mask": torch.ones_like(qid),
                   "target_token_ids": r["target_ids"],
                   "inject_value_pos": torch.tensor([r["value_pos"]], device=device),
                   "inject_key_pos": torch.tensor([r["key_pos"]], device=device),
                   "query_key_pos": r["query_key_pos"]}

    results = {}
    if manifest:
        a1s, afs, f1s, nomem_afs, slots_list = [], [], [], [], []
        dump_f = open(dump_eval, "w", encoding="utf-8") if dump_eval else None
        for idx, b in enumerate(manifest_batches(manifest)):
            # 주의: 변수명을 n_slots로 받으면 CLI n_slots(eviction 예산)를 가려서
            # write 경로를 오염시킨다(2번째 에피소드부터 슬롯 eviction 발동) — ep_slots로 분리.
            a1, af, f1, _, _, gen, ep_slots = run_episode_eval(b, use_mem=True)
            _, nomem_af, _, _, _, _, _ = run_episode_eval(b, use_mem=False)
            a1s.append(a1); afs.append(af); f1s.append(f1); nomem_afs.append(nomem_af)
            slots_list.append(ep_slots)
            if dump_f is not None:
                dump_f.write(json.dumps({"idx": idx, "acc_full": af, "acc_tok1": a1, "n_slots": ep_slots}) + "\n")
        if dump_f is not None:
            dump_f.close()
        results["manifest"] = {"acc_tok1": round(sum(a1s)/len(a1s), 4),
                               "acc_full": round(sum(afs)/len(afs), 4),
                               "token_f1": round(sum(f1s)/len(f1s), 4),
                               "no_mem_full": round(sum(nomem_afs)/len(nomem_afs), 4),
                               "slots_mean": round(sum(slots_list)/len(slots_list), 3),
                               "slots_min": min(slots_list), "slots_max": max(slots_list),
                               "n": len(afs), "path": manifest}
        print(f"[e2_6b eval] manifest: {results['manifest']}", flush=True)
    for mode in (() if manifest else ("train_forms", "heldout_forms")):
        NaturalSpanMaker.nat_mode = mode
        mk = NaturalSpanMaker(tok, device, seed + 991)
        a1s, afs, f1s, nomem_afs = [], [], [], []
        for _i in range(eval_eps):
            b = mk.make_batch(n_facts=n_facts)
            a1, af, f1, _, _, gen, _ = run_episode_eval(b, use_mem=True)
            _, nomem_af, _, _, _, _, _ = run_episode_eval(b, use_mem=False)
            if demo and _i < demo:
                print(f"[demo {mode} {'O' if af else 'X'}] Q: {tok.decode(b['query_ids'][0][:int(b['query_mask'][0].sum())])!r}")
                print(f"   TARGET: {tok.decode(b['target_token_ids'])!r}  GEN: {tok.decode(gen)!r}", flush=True)
            a1s.append(a1); afs.append(af); f1s.append(f1); nomem_afs.append(nomem_af)
        results[mode] = {"acc_tok1": round(sum(a1s) / len(a1s), 3),
                          "acc_full": round(sum(afs) / len(afs), 3),
                          "token_f1": round(sum(f1s) / len(f1s), 3),
                          "no_mem_full": round(sum(nomem_afs) / len(nomem_afs), 3)}
        print(f"[e2_6b eval] {mode}: {results[mode]}", flush=True)

    summary = {"action": "natural_span", "tag": tag, "model": model_name, "heads": str(heads),
               "steps": steps, "n_facts": n_facts, "layer": L_hid, "key_hs": key_hs,
               "w_init": w_init, "temp_init": temp_init, "alpha_init0": alpha_init0, "lr": lr,
               "k_sel": k_sel_arg, "span_merge": span_merge, "chain": chain,
               "tau_chain": tau_chain, "span_cap": span_cap, "tau_start": tau_start, "gate_mode": gate_mode, "read_mode": read_mode, "tau_read": tau_read, "n_slots": n_slots, "slot_store": slot_store, "key_softmax": key_softmax, "dpfp": dpfp, "replay": replay, "consol_rule": consol_rule, "feat_mask": feat_mask_arg, "dump_eval": dump_eval or None,
               "w_final": [round(float(x), 3) for x in mem.w], "alpha": round(float(mem.alpha), 3),
               "results": results}
    torch.save(mem.state_dict(), outdir / f"{tag}_mem.pt")
    (outdir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
