# -*- coding: utf-8 -*-
"""
P1 — 고정 평가 manifest 생성 (리뷰어 요구: dev/final 분리, 파일 해시, 생성기 버전 기록)
  dev.jsonl    : 1,000판 (시드 3001~3005 × 200) — ablation·진단·베이스라인 전용
  final.jsonl  : 1,000판 (시드 4001~4005 × 200) — 전 설계 확정 후 헤드라인에 1회만 사용
  alias.jsonl  : dev와 동일 에피소드의 질의 소문자화 변형 (anti-triviality)
전제: PYTHONHASHSEED=0 + 순서보존 dedup 생성기 (결정성 이중 보장).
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


def episodes(seeds, per, mode="heldout_forms"):
    NaturalSpanMaker.nat_mode = mode
    for sd in seeds:
        mk = NaturalSpanMaker(tok, "cpu", sd)
        for i in range(per):
            b = mk.make_batch(n_facts=8)
            n = int(b["inject_mask"][0].sum()); qn = int(b["query_mask"][0].sum())
            yield {
                "seed": sd, "idx": i,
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


def lowercase_query(rec):
    # 질의만 소문자화 재토큰화 (anti-triviality: 표면형 overlap 파괴)
    q_text = tok.decode(rec["query_ids"]).lower()
    new_q = tok.encode(q_text, add_special_tokens=False)
    r = dict(rec)
    r["query_ids"] = new_q
    r["query_key_pos"] = -1  # 위치 라벨 무효화 (표면형 변형으로 이동)
    return r


info = [f"# P1 평가 manifest (생성기: {GEN_VERSION}, PYTHONHASHSEED=0)\n"]
dev = list(episodes(range(3001, 3006), 200))
p, h, c = write_manifest("dev", dev)
info.append(f"- dev.jsonl: {c}판, sha256 {h}")
p, h, c = write_manifest("final", episodes(range(4001, 4006), 200))
info.append(f"- final.jsonl: {c}판, sha256 {h}  ★설계 확정 후 1회만 사용★")
p, h, c = write_manifest("alias_dev", (lowercase_query(r) for r in dev))
info.append(f"- alias_dev.jsonl: {c}판 (질의 소문자화), sha256 {h}")
(OUT / "MANIFEST_INFO.md").write_text("\n".join(info) + "\n", encoding="utf-8")
print("\n".join(info))
