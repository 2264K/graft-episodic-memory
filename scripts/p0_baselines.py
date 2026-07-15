# -*- coding: utf-8 -*-
"""
P0-C — 무학습 베이스라인 3종 (task-specific symbolic KV / oracle lexical KV / frozen hidden-state kNN)
==================================================================
GRAFT(soft-read 챔피언, results/e2_6/e2_8b_soft_32k_mem.pt)와 비교하기 위한 "학습 없는" 참조점 3종.
NaturalSpanMaker(e2_6b_natural_span)의 heldout_forms 96 에피소드(seed=991)에 대해
exact span match(acc_full: 예측 토큰열 == gold target_token_ids)로 채점한다. 전부 무학습
(파라미터 학습 0) — symbolic/oracle은 순수 파이썬 규칙, kNN은 GPT-2 forward(eval)만 사용.

1. Task-specific symbolic KV
   질의 템플릿(QUERY_EVENT_FORMS)으로 질의 문자열에서 entity 슬롯을 순수 문자열 규칙
   (startswith(qp)/endswith(qm))으로 파싱한다 → inject 원문에서 그 entity 문자열을 exact
   substring 매치로 찾고, 그 뒤에 known mid(동사구) 뱅크의 문형이 바로 이어지는지 본다 → mid
   뒤부터 다음 "."(문장 끝) 전까지를 스팬으로 반환한다. gold 위치 정보(inject_key_pos/
   inject_value_pos) 미사용 — 순수 문자열 규칙만 쓴다.
   구현상 결정: mid 뱅크는 TRAIN+HELDOUT 문형 전체를 안다(이 포맷을 손코딩한 엔지니어가 알고
   있을 법한 지식이라 보고, 학습/held-out 구분을 symbolic 규칙에는 적용하지 않았다). 이 규칙은
   suffix가 "."뿐인 문형(예: "The chef noted that X ordered Y.")에서는 정확하지만, V 뒤에
   묘사어가 더 붙는 문형(예: "Fact: X had Y for dinner yesterday.")에서는 "for dinner
   yesterday"까지 스팬에 끌려들어가 실패한다 — 이는 태스크 설계 그대로의 의도된 한계다.

2. Oracle lexical KV
   entity 파싱은 1과 완전히 동일(순수 문자열 규칙, 동일 함수 재사용)하되, 스팬은 그 에피소드
   생성에 실제 쓰인 gold entity→target_lists 사전에서 조회한다 — 상한선.
   symbolic과의 유일한 차이가 "스팬 경계 결정 방식"뿐이므로, 둘의 격차는 곧 symbolic의 구두점
   휴리스틱이 만드는 손실을 그대로 분리해서 보여준다(엔티티 식별 실패는 두 방법이 공유).
   구현상 결정: 표준 batch dict에는 질의된 사실(ti) 하나의 target_token_ids만 노출되므로,
   전체 사전을 만들기 위해 ExtendedSpanMaker가 NaturalSpanMaker.make_batch()의 로직을
   그대로 복제하면서 각 사실의 entities/target_lists(모두 생성 시점의 gold 데이터)를
   extra dict로 추가 노출한다 — 이것도 "gold 필드"의 연장일 뿐 새 정보를 만들어내지 않는다.

3. Frozen hidden-state kNN
   GPT-2 forward(inject)로 각 토큰 hidden(hs1 = hidden_states[1], GRAFT의 kl1 key층과 동일
   층)을 저장하고, 질의의 entity 위치(gold query_key_pos 사용 — "표현력만" 측정하는 것이 목적이므로
   주소 자체는 공짜로 준다) hidden과 코사인 최근접인 inject 토큰을 찾는다. 최근접 토큰이 속한
   "문장"(구두점 "."으로 분리된 세그먼트, 각 사실=문장 1개와 1:1 대응)의 gold 스팬을 그대로
   반환한다(문장 내 위치 자체는 greedy 서브스트링 복원 대신 gold 스팬으로 단순화 — 표현력 진단이
   목적이라 생성 디코딩 잡음을 배제).

무학습(no training) — 전부 --episodes개(기본 96) heldout 에피소드에 대한 GPU eval 패스만 수행한다.

4. Robust symbolic KV (--baseline 확장)
   1의 강화판. entity/mid 매칭을 대소문자 무시 + 구두점 제거 + 공백 정규화(단어 단위 정규화 비교,
   원본 텍스트에서 그대로 슬라이스)로 수행한다. alias_dev.jsonl(질의 소문자화 변형)에서 순수
   symbolic(1)이 항상 0으로 무너지는 것은 "과제가 어려워서"가 아니라 "매칭 규칙이 대소문자에
   깨지기 때문"인 자명한 실패를 분리하기 위한 것 — alias에서도 0이 아닌 정직한 심볼릭 상한을 만든다.

5. Non-oracle frozen kNN (--baseline 확장)
   3(frozen kNN)은 질의 벡터로 gold query_key_pos(엔티티 위치, 준-oracle 주소)를 쓴다. 여기 2종은
   "질의에서 주소를 스스로 찾는" non-oracle 변형이다(저장 측=inject의 key_pos hidden→value 매핑은
   3과 동일, 차이는 오직 질의 벡터 선택뿐):
     (a) knn_last   : 질의 마지막 토큰 hidden.
     (b) knn_maxsurp: 질의 내 토큰 surprisal이 최대인 위치의 hidden(무감독 주소 후보, E2.5 계열의
         "surprisal→value" 신호를 주소 쪽에 적용).

고정 manifest 지원(--manifest)
   results/p1_manifests/{dev,final,alias_dev}.jsonl 같은 고정 파일에서 에피소드를 로드해 위 5종
   전부(+옵션 GRAFT)를 그 고정 집합에서 채점한다. manifest 레코드에는 질의된 사실 하나의
   target_ids만 있고(다른 fact들의 gold span 텍스트는 없음) — oracle(2)/kNN(3,5) 채점에 필요한
   "다른 fact가 어떤 값인지"는 알 수 없으므로, 질의 대상이 아닌 fact로 주소가 빗나간 경우는
   보수적으로 항상 오답 처리한다(진짜 값을 몰라 우연히 일치할 가능성은 무시 — 드물게 kNN을
   과소평가할 수 있는 근사, 자세한 근거는 manifest_extra() 참조). oracle(2)은 entity 파싱이
   성공하면 (엔티티가 에피소드 내에서 유일하다는 생성기 불변식상) 그 fact가 곧 질의된 fact이므로
   target_ids 자체가 상한이다 — entities 딕셔너리가 없어도 동일한 값이 재현된다.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # GPU 재현성(argmax/kNN 근접 동률 흔들림 방지)

import sys, json, bisect, re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from e2_6b_natural_span import (  # noqa: E402
    NaturalSpanMaker, TRAIN_EVENT_FORMS, HELDOUT_EVENT_FORMS, QUERY_EVENT_FORMS,
)
from e2_5c_score_key_selector import ScoreKeyMemory, token_surprisal, build_feats, parse_kv  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

# ---- known mid(동사구) 뱅크 — symbolic KV 규칙이 "알고 있는" 문형 어휘 ----
MID_BANK = sorted({f[2] for f in TRAIN_EVENT_FORMS} | {f[2] for f in HELDOUT_EVENT_FORMS},
                   key=len, reverse=True)

GRAFT_MEM_PATH = "results/e2_6/e2_8b_soft_32k_mem.pt"
GRAFT_CFG = dict(L_HID=6, KEY_HS=1, HEADS=[(3, 6), (1, 2), (0, 4)],
                  TAU_START=2.0, TAU_CHAIN=2.0, SPAN_CAP=8, TAU_READ=0.1)


class ExtendedSpanMaker(NaturalSpanMaker):
    """NaturalSpanMaker.make_batch()와 완전히 동일한 rng 소비 순서를 유지하면서, 베이스라인이
    필요로 하는 부가 정보(entities, per-fact gold span, ti 등)를 extra dict로 추가 노출한다.
    표준 batch dict(GRAFT eval 입력 형식)는 원본과 100% 동일하게 반환 — 두 스크립트가 동일 시드로
    생성한 에피소드는 원본 e2_6b_natural_span.NaturalSpanMaker.make_batch()와 완전히 동일하다."""

    def make_batch_ext(self, n_facts=8):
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
        batch = {
            "inject_ids": inject_ids, "inject_mask": inject_mask,
            "query_ids": query_ids, "query_mask": query_mask,
            "target_token_ids": target_token_ids,
            "inject_value_pos": torch.tensor([vp], device=self.device),
            "inject_key_pos": torch.tensor([kp], device=self.device),
            "query_key_pos": qk,
        }
        extra = {
            "entities": entities, "span_types": span_types, "value_pos": vp, "key_pos": kp,
            "target_lists": target_lists, "ti": ti, "qp": qp, "qm": qm,
            "q_str0": q_str0, "q_str": q_str,
        }
        return batch, extra


# ---------------------------------------------------------------------------
# 베이스라인 1+2 공용: entity 파싱 (순수 문자열 규칙)
# ---------------------------------------------------------------------------
def symbolic_parse_entity(query_text):
    """질의 텍스트에서 QUERY_EVENT_FORMS 템플릿(qp/qm)으로 entity 슬롯을 잘라낸다.
    gold 위치 정보 미사용 — startswith/endswith 문자열 규칙만."""
    for qp, qm, _stype in QUERY_EVENT_FORMS:
        if len(query_text) >= len(qp) + len(qm) and query_text.startswith(qp) and query_text.endswith(qm):
            core = query_text[len(qp): len(query_text) - len(qm)].strip()
            if core:
                return core
    return None


def symbolic_predict_span(inject_text, entity):
    """베이스라인 1: entity exact substring 매치 → known mid 뱅크 매치 → 다음 '.' 전까지."""
    idx = inject_text.find(entity)
    if idx < 0:
        return None
    pos = idx + len(entity)
    mid = next((m for m in MID_BANK if inject_text.startswith(m, pos)), None)
    if mid is None:
        return None
    start = pos + len(mid)
    end = inject_text.find(".", start)
    if end < 0:
        end = len(inject_text)
    return inject_text[start:end]


def oracle_predict_span(entity, extra):
    """베이스라인 2: gold entity→target_lists 사전 조회 (상한선)."""
    try:
        i = extra["entities"].index(entity)
    except ValueError:
        return None
    return extra["target_lists"][i]


# ---------------------------------------------------------------------------
# 베이스라인 4: robust symbolic (대소문자/구두점/공백 무시 매칭)
# ---------------------------------------------------------------------------
def _norm_word(w):
    return re.sub(r"[^\w]", "", w).lower()


def robust_symbolic_parse_entity(query_text):
    """symbolic_parse_entity의 강화판: 단어 단위로 정규화(소문자+구두점 제거) 후 템플릿(qp/qm)
    매치, 반환은 원본 텍스트에서 그대로 재구성한(대소문자 보존) entity 슬라이스.
    공백 정규화는 str.split()이 임의 개수 공백을 단어 경계로 흡수하는 것으로 처리."""
    orig_tokens = query_text.split()
    norm_tokens = [_norm_word(w) for w in orig_tokens]
    for qp, qm, _stype in QUERY_EVENT_FORMS:
        p_tokens = [_norm_word(w) for w in qp.split()]
        m_tokens = [_norm_word(w) for w in qm.split()]
        np_, nm_ = len(p_tokens), len(m_tokens)
        if len(norm_tokens) < np_ + nm_:
            continue
        if norm_tokens[:np_] != p_tokens:
            continue
        if nm_ and norm_tokens[len(norm_tokens) - nm_:] != m_tokens:
            continue
        core_tokens = orig_tokens[np_: len(orig_tokens) - nm_] if nm_ else orig_tokens[np_:]
        core = " ".join(core_tokens).strip(" .,!?:;\"'")
        if core:
            return core
    return None


def robust_symbolic_predict_span(inject_text, entity):
    """symbolic_predict_span의 강화판: entity/mid 매칭을 대소문자 무시로 수행하되, 반환 스팬은
    원본 inject_text에서 그대로 슬라이스(target_token_ids와의 정확 토큰 비교를 위해 원본 보존)."""
    if not entity:
        return None
    ni = inject_text.lower()
    ne = entity.lower()
    idx = ni.find(ne)
    if idx < 0:
        return None
    pos = idx + len(entity)
    mid = next((m for m in MID_BANK if ni.startswith(m.lower(), pos)), None)
    if mid is None:
        return None
    start = pos + len(mid)
    end = inject_text.find(".", start)
    if end < 0:
        end = len(inject_text)
    return inject_text[start:end]


def knn_predict_span(model, device, b, extra, period_id, key_hs=1, mode="oracle"):
    """베이스라인 3(+5): hs1 코사인 최근접 inject 토큰 → 그 토큰이 속한 문장의 gold 스팬.
    mode: oracle(기존, gold query_key_pos 질의 벡터) | last(질의 마지막 토큰, non-oracle) |
          surprisal(질의 내 surprisal 최대 위치, non-oracle) — 저장 측(inject hs1)은 3종 공통."""
    ids = b["inject_ids"][0]; n = int(b["inject_mask"][0].sum())
    q_ids = b["query_ids"][0]; qn = int(b["query_mask"][0].sum())
    qk = b["query_key_pos"]
    with torch.no_grad():
        out_i = model(ids[:n].unsqueeze(0), output_hidden_states=True, use_cache=False)
        hs_inj = out_i.hidden_states[key_hs][0, :n].float()
        out_q = model(q_ids[:qn].unsqueeze(0), output_hidden_states=True, use_cache=False)
        hs_q = out_q.hidden_states[key_hs][0].float()
        if mode == "oracle":
            qpos = qk
        elif mode == "last":
            qpos = qn - 1
        elif mode == "surprisal":
            if qn < 2:
                qpos = qn - 1
            else:
                surp_q = token_surprisal(out_q.logits[0], q_ids[:qn], qn)
                qpos = int(torch.argmax(surp_q[1:]).item()) + 1  # surp[0]은 정의상 0(첫 토큰) 제외
        else:
            raise ValueError(f"unknown knn mode: {mode}")
        qvec = hs_q[qpos]
        sims = torch.nn.functional.cosine_similarity(hs_inj, qvec.unsqueeze(0), dim=-1)
        nn_pos = int(sims.argmax())
    period_positions = [i for i in range(n) if int(ids[i]) == period_id]
    sent_nn = bisect.bisect_right(period_positions, nn_pos)
    fact_sent = [bisect.bisect_right(period_positions, vp) for vp in extra["value_pos"]]
    matches = [i for i, s in enumerate(fact_sent) if s == sent_nn]
    if not matches:
        return None
    return extra["target_lists"][matches[0]]


# ---------------------------------------------------------------------------
# P1 manifest 로딩 (results/p1_manifests/{dev,final,alias_dev}.jsonl)
# ---------------------------------------------------------------------------
def manifest_batch(device, r):
    """e2_6b_natural_span.py의 manifest_batches()와 동일한 변환 — 표준 batch dict 재현."""
    iid = torch.tensor(r["inject_ids"], device=device).unsqueeze(0)
    qid = torch.tensor(r["query_ids"], device=device).unsqueeze(0)
    return {"inject_ids": iid, "inject_mask": torch.ones_like(iid),
            "query_ids": qid, "query_mask": torch.ones_like(qid),
            "target_token_ids": r["target_ids"],
            "inject_value_pos": torch.tensor([r["value_pos"]], device=device),
            "inject_key_pos": torch.tensor([r["key_pos"]], device=device),
            "query_key_pos": r["query_key_pos"]}


def manifest_extra(r, target, entity):
    """ExtendedSpanMaker.make_batch_ext()가 주는 extra dict를 manifest 레코드만으로 재구성.
    manifest에는 질의된 fact(ti) 하나의 target만 있고 다른 fact들의 gold span 텍스트는 없다 —
    그래서 target_lists는 ti 위치만 채우고 나머지는 None(=미지, kNN이 그 fact를 가리키면 오답
    처리)으로 둔다. ti는 "target 토큰열이 inject_ids의 어느 value_pos에서 시작하는가"로 역산한다
    (생성기가 target=inject_ids[value_pos[ti]: value_pos[ti]+len(target)]로 만들었으므로 결정적).
    entities는 oracle_predict_span()을 그대로 재사용하기 위한 자리표시자 — entities[ti]=entity로
    설정해두면 entities.index(entity)가 ti로 resolve되어 원본 oracle 로직과 100% 동일하게 동작한다."""
    value_pos = r["value_pos"]
    inject_ids = r["inject_ids"]
    L = len(target)
    ti = next((i for i, vp in enumerate(value_pos) if inject_ids[vp:vp + L] == target), None)
    n_facts = len(value_pos)
    entities = [f"__unk_{i}__" for i in range(n_facts)]
    target_lists = [None] * n_facts
    if ti is not None:
        target_lists[ti] = target
        if entity is not None:
            entities[ti] = entity
    return {"value_pos": value_pos, "target_lists": target_lists, "entities": entities, "ti": ti}


def load_manifest(path, limit=0):
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    if limit and limit > 0:
        recs = recs[:limit]
    return recs


# ---------------------------------------------------------------------------
# GRAFT 챔피언 eval 재현 (분류 제거한 e2_11b_soft_autopsy.episode()의 최소 버전)
# ---------------------------------------------------------------------------
def load_graft_mem(device, d, heads=GRAFT_CFG["HEADS"], path=GRAFT_MEM_PATH):
    mem = ScoreKeyMemory(d, n_heads_feat=len(heads)).to(device)
    mem.load_state_dict(torch.load(path, map_location=device))
    mem.eval()
    return mem


@torch.no_grad()
def graft_eval_episode(b, model, mem, layer_module, kmod, device, cfg=GRAFT_CFG):
    ids = b["inject_ids"][0]; n = int(b["inject_mask"][0].sum())
    out = model(ids[:n].unsqueeze(0), output_hidden_states=True, output_attentions=True, use_cache=False)
    h = out.hidden_states[cfg["L_HID"] + 1][0, :n]
    hk = out.hidden_states[cfg["KEY_HS"]][0, :n]
    surp = token_surprisal(out.logits[0], ids, n)
    att = [out.attentions[L][0, H, :n, :n] for (L, H) in cfg["HEADS"]]
    vps = [i for i in range(1, n) if float(surp[i]) > cfg["TAU_START"]
           and (i == 1 or float(surp[i]) > float(surp[i - 1]))]
    feats = [build_feats(att, surp, vp) for vp in vps]
    M, wks = mem.write_episode(h, feats, vps, hk=hk)
    slot_k = [k for _, k, *_ in wks]
    slot_v = [t[3] for t in wks]
    for st in vps:
        for pos in range(st + 1, min(st + cfg["SPAN_CAP"] + 1, n)):
            if surp[pos] > cfg["TAU_CHAIN"]:
                kc = mem.kappa(hk[pos - 1].float())
                vc = mem.Wv(h[pos].float())
                M = M + torch.outer(vc - M @ kc, kc)
                slot_k.append(kc); slot_v.append(vc)
    target = b["target_token_ids"]
    if not slot_k:
        return [], target
    K = torch.stack(slot_k); V = torch.stack(slot_v)

    q_ids = b["query_ids"][0]; qn = int(b["query_mask"][0].sum())
    qo = model(q_ids[:qn].unsqueeze(0), output_attentions=True, use_cache=False)
    qs = token_surprisal(qo.logits[0], q_ids, qn)
    fq = build_feats([qo.attentions[L][0, H, :qn, :qn] for (L, H) in cfg["HEADS"]], qs, qn)
    q_sel = (fq @ mem.w / torch.exp(mem.log_temp).clamp(0.1, 10)).softmax(-1) if fq is not None else None

    state, pos_state = {}, {"positions": []}

    def hook_key(m, i, o):
        hh = o[0] if isinstance(o, tuple) else o
        state["hk_row"] = hh[0].float()
        state["kq"] = (mem.kappa(q_sel @ hh[0, :q_sel.shape[0]].float()) if q_sel is not None
                       else mem.kappa(hh[0, qn - 1]))

    def hook(m, i, o):
        hh = o[0] if isinstance(o, tuple) else o
        h2 = hh.clone()
        for p in pos_state["positions"]:
            kq = mem.kappa(state["hk_row"][p]) if p > qn - 1 else state["kq"]
            a = ((K @ kq) / cfg["TAU_READ"]).softmax(-1)
            h2[0, p] = h2[0, p] + (mem.alpha * mem.out(a @ V)).to(hh.dtype)
        return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2

    hds = [kmod.register_forward_hook(hook_key), layer_module.register_forward_hook(hook)]
    cur, gen = q_ids[:qn].clone(), []
    try:
        for _ in range(len(target)):
            pos_state["positions"] = list(range(qn - 1, cur.shape[0]))
            o2 = model(cur.unsqueeze(0), use_cache=False)
            nxt = int(o2.logits[0, -1].argmax())
            gen.append(nxt)
            cur = torch.cat([cur, torch.tensor([nxt], device=device)])
    finally:
        for hd in hds:
            hd.remove()
    return gen, target


# ---------------------------------------------------------------------------
def score_episode(tok, model, period_id, b, extra, query_text, inject_text, target, counts):
    """symbolic/robust symbolic/oracle/kNN(oracle,last,maxsurp) 5종을 한 에피소드에 채점해
    counts dict(in-place)에 누적. 생성 경로/manifest 경로 공용. return: (parse_fail, per_ep dict)
    — parse_fail: entity가 None이면 parse 실패로 취급(parse_fail 카운트는 호출부에서).
    per_ep: --dump_per_episode용 0/1 채점 dict (oracle 제외, 덤프 스펙에 맞춤)."""
    device = b["inject_ids"].device
    entity = symbolic_parse_entity(query_text)
    entity_r = robust_symbolic_parse_entity(query_text)

    sym_span = symbolic_predict_span(inject_text, entity) if entity is not None else None
    sym_ids = tok.encode(sym_span, add_special_tokens=False) if sym_span else []
    sym_ok = int(sym_ids == target)
    counts["symbolic"] += sym_ok

    rsym_span = robust_symbolic_predict_span(inject_text, entity_r) if entity_r is not None else None
    rsym_ids = tok.encode(rsym_span, add_special_tokens=False) if rsym_span else []
    rsym_ok = int(rsym_ids == target)
    counts["symbolic_robust"] += rsym_ok

    oracle_ids = oracle_predict_span(entity, extra) if entity is not None else None
    oracle_ok = int(oracle_ids == target) if oracle_ids is not None else 0
    counts["oracle"] += oracle_ok

    knn_ids = knn_predict_span(model, device, b, extra, period_id, mode="oracle")
    knn_ok = int(knn_ids == target) if knn_ids is not None else 0
    counts["knn"] += knn_ok
    knn_last_ids = knn_predict_span(model, device, b, extra, period_id, mode="last")
    knn_last_ok = int(knn_last_ids == target) if knn_last_ids is not None else 0
    counts["knn_last"] += knn_last_ok
    knn_surp_ids = knn_predict_span(model, device, b, extra, period_id, mode="surprisal")
    knn_maxsurp_ok = int(knn_surp_ids == target) if knn_surp_ids is not None else 0
    counts["knn_maxsurp"] += knn_maxsurp_ok

    per_ep = {"symbolic": sym_ok, "symbolic_robust": rsym_ok, "knn": knn_ok,
              "knn_last": knn_last_ok, "knn_maxsurp": knn_maxsurp_ok}
    return entity is None, per_ep


def main():
    argv = sys.argv
    n_eval = int(parse_kv(argv, "--episodes", "96"))
    seed = int(parse_kv(argv, "--seed", "991"))
    n_facts = int(parse_kv(argv, "--n_facts", "8"))
    include_graft = parse_kv(argv, "--graft", "1") != "0"
    tag = parse_kv(argv, "--tag", "baselines")
    manifest = parse_kv(argv, "--manifest", "")  # 지정 시 에피소드를 이 jsonl에서 로드(자체 생성 대신)
    limit = int(parse_kv(argv, "--limit", "0"))  # manifest 앞 N판만(스모크용). 0=전체
    dump_per_episode = parse_kv(argv, "--dump_per_episode", "")  # 지정 시 에피소드별 0/1 채점을 jsonl로 기록
    outdir = Path("results/p0"); outdir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    tok.pad_token = tok.eos_token
    period_id = tok.encode(".", add_special_tokens=False)[-1]

    model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True,
                                                 attn_implementation="eager").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    mem = layer_module = kmod = None
    if include_graft:
        mem = load_graft_mem(device, model.config.n_embd)
        layer_module = model.transformer.h[GRAFT_CFG["L_HID"]]
        kmod = model.transformer.h[GRAFT_CFG["KEY_HS"] - 1]

    counts = {"symbolic": 0, "symbolic_robust": 0, "oracle": 0, "knn": 0, "knn_last": 0, "knn_maxsurp": 0}
    if include_graft:
        counts["graft"] = 0
    parse_fail = 0
    n_total = 0
    dump_f = open(dump_per_episode, "w", encoding="utf-8") if dump_per_episode else None

    if manifest:
        # ---- P1 고정 manifest에서 로드 (자체 생성 대신) ----
        records = load_manifest(manifest, limit=limit)
        for idx, r in enumerate(records):
            b = manifest_batch(device, r)
            n_inj = int(b["inject_mask"][0].sum()); n_q = int(b["query_mask"][0].sum())
            query_text = tok.decode(b["query_ids"][0][:n_q])
            inject_text = tok.decode(b["inject_ids"][0][:n_inj])
            target = b["target_token_ids"]

            entity_for_extra = symbolic_parse_entity(query_text)
            if entity_for_extra is None:
                parse_fail += 1
            extra = manifest_extra(r, target, entity_for_extra)

            _, per_ep = score_episode(tok, model, period_id, b, extra, query_text, inject_text, target, counts)

            if include_graft:
                gen, tgt = graft_eval_episode(b, model, mem, layer_module, kmod, device)
                graft_ok = int(gen == tgt)
                counts["graft"] += graft_ok
                per_ep["graft"] = graft_ok

            if dump_f is not None:
                dump_f.write(json.dumps({"idx": idx, **per_ep}) + "\n")

            n_total += 1
    else:
        # ---- 기존 자체 생성 경로 (heldout_forms, 시드 고정) ----
        NaturalSpanMaker.nat_mode = "heldout_forms"
        mk = ExtendedSpanMaker(tok, device, seed)

        for _i in range(n_eval):
            b, extra = mk.make_batch_ext(n_facts=n_facts)
            n_inj = int(b["inject_mask"][0].sum()); n_q = int(b["query_mask"][0].sum())
            query_text = tok.decode(b["query_ids"][0][:n_q])
            inject_text = tok.decode(b["inject_ids"][0][:n_inj])
            target = b["target_token_ids"]

            pf, per_ep = score_episode(tok, model, period_id, b, extra, query_text, inject_text, target, counts)
            if pf:
                parse_fail += 1

            if include_graft:
                gen, tgt = graft_eval_episode(b, model, mem, layer_module, kmod, device)
                graft_ok = int(gen == tgt)
                counts["graft"] += graft_ok
                per_ep["graft"] = graft_ok

            if dump_f is not None:
                dump_f.write(json.dumps({"idx": _i, **per_ep}) + "\n")

            n_total += 1

    if dump_f is not None:
        dump_f.close()

    results = {k: round(v / n_total, 3) for k, v in counts.items()}
    results["parse_fail_rate"] = round(parse_fail / n_total, 3)
    summary = {
        "action": "p0_baselines", "tag": tag, "episodes": n_total,
        "seed": seed if not manifest else None, "n_facts": n_facts if not manifest else None,
        "manifest": manifest or None, "limit": limit if manifest else None,
        "nat_mode": "heldout_forms" if not manifest else None,
        "graft_mem": GRAFT_MEM_PATH if include_graft else None,
        "dump_per_episode": dump_per_episode or None,
        "results": results,
    }
    (outdir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
