# -*- coding: utf-8 -*-
"""
P2 — n_facts 스케일링 평가 manifest 생성
==================================================================
n_facts ∈ {4, 16, 32} 각각에 대해 시드 3101~3105 × 200판 = 1,000판 manifest 생성:
  results/p1_manifests/nfacts4.jsonl
  results/p1_manifests/nfacts16.jsonl
  results/p1_manifests/nfacts32.jsonl
mode는 p1_make_manifest.py의 dev.jsonl과 동일 "heldout_forms". 시드 범위(3101~3105)는
dev(3001~3005)/final(4001~4005)과 겹치지 않는 별도 대역 — n_facts 스케일링 전용.

NaturalSpanMaker.make_batch(n_facts=N) 지원 범위 (실측):
  n_facts=4  -> 최대 시퀀스 77 토큰
  n_facts=16 -> 최대 시퀀스 302 토큰
  n_facts=32 -> 최대 시퀀스 554 토큰
  (참고, n_facts=48 -> 827 토큰도 문제없이 생성됨 — GPT-2 컨텍스트 1024 한도 내 여유)
entity 풀은 make_entity()의 절차적 랜덤 생성(zq+5글자+4자리 숫자)이 절반, REAL_ENTITIES(50개)
고정 풀이 절반이며 에피소드 내 순서보존 dedup만 요구되므로(NaturalSpanMaker._sample_entities)
n_facts=32에서도 고갈되지 않는다. FOODS(14)/ACTIVITIES(10) 스팬 뱅크는 애초에 에피소드 간·내
중복이 허용되는 설계라 제약이 되지 않는다. 결론: n_facts=4/16/32 모두 별도 상한 없이 그대로
생성 가능 — "최대 가능한 N까지만" 축소가 필요하지 않았다.

전제: PYTHONHASHSEED=0 + 순서보존 dedup 생성기 (결정성 이중 보장, p1_make_manifest.py와 동일).
"""
import os, sys, json, hashlib
assert os.environ.get("PYTHONHASHSEED") == "0", "PYTHONHASHSEED=0 필수"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from e2_6b_natural_span import NaturalSpanMaker  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
tok.pad_token = tok.eos_token
OUT = Path("results/p1_manifests"); OUT.mkdir(parents=True, exist_ok=True)
GEN_VERSION = "e2_6b_natural_span.py@deterministic-dedup-20260713"
SEEDS = range(3101, 3106)   # dev(3001-3005)/final(4001-4005)과 겹치지 않는 전용 대역
N_FACTS_LIST = [4, 16, 32]
PER_SEED = 200
MODE = "heldout_forms"      # dev.jsonl과 동일 (p1_make_manifest.py 참고)


def episodes(seeds, per, n_facts, mode=MODE):
    NaturalSpanMaker.nat_mode = mode
    for sd in seeds:
        mk = NaturalSpanMaker(tok, "cpu", sd)
        for i in range(per):
            b = mk.make_batch(n_facts=n_facts)
            n = int(b["inject_mask"][0].sum()); qn = int(b["query_mask"][0].sum())
            yield {
                "seed": sd, "idx": i, "n_facts": n_facts,
                "inject_ids": b["inject_ids"][0][:n].tolist(),
                "query_ids": b["query_ids"][0][:qn].tolist(),
                "target_ids": list(b["target_token_ids"]),
                "key_pos": b["inject_key_pos"][0].tolist(),
                "value_pos": b["inject_value_pos"][0].tolist(),
                "query_key_pos": int(b["query_key_pos"]),
            }


def write_manifest(name, records):
    path = OUT / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, h, sum(1 for _ in open(path, encoding="utf-8"))


def main():
    info_path = OUT / "MANIFEST_INFO.md"
    existing = info_path.read_text(encoding="utf-8") if info_path.exists() else ""
    lines = [f"\n# P2 n_facts 스케일링 manifest (생성기: {GEN_VERSION}, PYTHONHASHSEED=0, "
             f"시드 {SEEDS.start}-{SEEDS.stop - 1} x {PER_SEED}, mode={MODE})\n"]
    for nf in N_FACTS_LIST:
        name = f"nfacts{nf}"
        p, h, c = write_manifest(name, episodes(SEEDS, PER_SEED, nf))
        line = f"- {name}.jsonl: {c}판, n_facts={nf}, sha256 {h}"
        lines.append(line)
        print(line, flush=True)
    info_path.write_text(existing + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
