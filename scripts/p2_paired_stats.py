# -*- coding: utf-8 -*-
"""
P2 — paired 통계 (McNemar exact test + paired bootstrap CI)
==================================================================
두 모델(A/B)의 per-episode 0/1 채점 덤프(jsonl)를 idx로 짝지어
  1) 분할표 (A만 정답 / B만 정답 / 둘다 정답 / 둘다 오답)
  2) exact McNemar p-value (양측) — scipy.stats.binomtest 있으면 사용,
     없으면 math.comb로 직접 이항검정 구현(둘 다 "불일치쌍 n=n10+n01에 대한
     이항검정 H0: p=0.5"라는 동일 정의를 쓰므로 결과가 일치한다)
  3) paired 정확도 차이(acc_A - acc_B)의 bootstrap 95% CI (10,000 resample, numpy)
를 출력한다.

입력 포맷: p0_baselines.py --dump_per_episode / e2_6b_natural_span.py --dump_eval이
만드는 {"idx": int, <col>: 0/1, ...} 형식 jsonl. idx는 두 덤프가 "같은 manifest를
같은 순서로 채점했다"는 전제하에만 의미가 있다(내부적으로 파일 내 등장 순서 0-based를
idx로 씀 — p1_make_manifest.py류 manifest의 "idx" 필드와는 별개). 두 덤프의 idx
교집합만 사용하고, 한쪽에만 있는 idx는 짝지을 수 없으므로 제외한다(개수는 보고).

CLI 예:
  python scripts/p2_paired_stats.py --a graft_dump.jsonl --a_col acc_full --b baselines_dump.jsonl --b_col knn
"""
import sys, json, math

import numpy as np


def parse_kv(argv, key, default):
    return argv[argv.index(key) + 1] if key in argv else default


def load_dump(path, col):
    """jsonl -> {idx: 0/1} dict."""
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if col not in r:
            raise KeyError(f"{path}: 컬럼 '{col}'이 레코드에 없습니다 (키: {sorted(r.keys())})")
        out[int(r["idx"])] = int(r[col])
    return out


def exact_binom_two_sided(k, n, p=0.5):
    """math.comb 기반 양측 정확 이항검정 p-value (scipy 없을 때 폴백).
    표준 정의: 관측 P(X=k) 이하의 확률을 갖는 모든 X=i의 pmf를 합산."""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(n + 1)]
    pk = pmf[k]
    eps = 1e-12
    return min(1.0, sum(pi for pi in pmf if pi <= pk + eps))


def mcnemar_exact(n10, n01):
    """n10: A만 정답(A=1,B=0), n01: B만 정답(A=0,B=1). 불일치쌍 n=n10+n01에 대한
    양측 이항검정(H0: p=0.5, k=min(n10,n01))이 McNemar exact test와 동일하다."""
    n = n10 + n01
    if n == 0:
        return None
    k = min(n10, n01)
    try:
        from scipy.stats import binomtest
        return float(binomtest(k, n, 0.5, alternative="two-sided").pvalue), "scipy.stats.binomtest"
    except ImportError:
        return exact_binom_two_sided(k, n, 0.5), "manual math.comb"


def bootstrap_ci(a_vals, b_vals, n_boot=10000, seed=0, alpha=0.05):
    """paired 정확도차(mean(a)-mean(b))의 bootstrap CI. a_vals/b_vals: 동일 idx 순서 0/1 배열."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    n = len(a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = a[idx].mean() - b[idx].mean()
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), float(diffs.mean())


def main():
    argv = sys.argv
    a_path = parse_kv(argv, "--a", None)
    a_col = parse_kv(argv, "--a_col", None)
    b_path = parse_kv(argv, "--b", None)
    b_col = parse_kv(argv, "--b_col", None)
    n_boot = int(parse_kv(argv, "--n_boot", "10000"))
    seed = int(parse_kv(argv, "--seed", "0"))
    if not all([a_path, a_col, b_path, b_col]):
        print("사용법: python scripts/p2_paired_stats.py --a <dump.jsonl> --a_col <col> "
              "--b <dump.jsonl> --b_col <col> [--n_boot 10000] [--seed 0]")
        sys.exit(1)

    a_map = load_dump(a_path, a_col)
    b_map = load_dump(b_path, b_col)
    common = sorted(set(a_map) & set(b_map))
    if not common:
        print("경고: 두 덤프의 idx 교집합이 비어 있습니다 — 같은 manifest/순서로 생성했는지 확인하세요.",
              file=sys.stderr)
        sys.exit(1)
    only_a = len(a_map) - len(common)
    only_b = len(b_map) - len(common)

    a_vals = [a_map[i] for i in common]
    b_vals = [b_map[i] for i in common]
    n = len(common)

    n11 = sum(1 for x, y in zip(a_vals, b_vals) if x == 1 and y == 1)
    n10 = sum(1 for x, y in zip(a_vals, b_vals) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a_vals, b_vals) if x == 0 and y == 1)
    n00 = sum(1 for x, y in zip(a_vals, b_vals) if x == 0 and y == 0)

    mc = mcnemar_exact(n10, n01)
    p_mcnemar, mc_method = mc if mc is not None else (None, None)
    lo, hi, mean_diff = bootstrap_ci(a_vals, b_vals, n_boot=n_boot, seed=seed)

    acc_a = sum(a_vals) / n
    acc_b = sum(b_vals) / n

    print("=" * 64)
    print(f"A = {a_path} [{a_col}]")
    print(f"B = {b_path} [{b_col}]")
    print(f"짝지어진 에피소드: {n}  (A전용 idx {only_a}개, B전용 idx {only_b}개는 idx 불일치로 제외)")
    print("-" * 64)
    print("분할표 (행=A, 열=B):")
    print(f"                 B=1(정답)   B=0(오답)")
    print(f"  A=1(정답)      {n11:>6d}      {n10:>6d}")
    print(f"  A=0(오답)      {n01:>6d}      {n00:>6d}")
    print("-" * 64)
    print(f"acc_A = {acc_a:.4f} ({sum(a_vals)}/{n})   acc_B = {acc_b:.4f} ({sum(b_vals)}/{n})")
    print(f"불일치쌍: A만정답(n10)={n10}, B만정답(n01)={n01}, 총={n10 + n01}")
    if p_mcnemar is None:
        print("McNemar exact p-value (two-sided) = N/A (불일치쌍 0 — A/B가 완전히 동일하게 채점됨)")
    else:
        print(f"McNemar exact p-value (two-sided) = {p_mcnemar:.6g}  [{mc_method}]")
    print(f"paired acc 차이(A-B) bootstrap 95% CI [{n_boot} resample, seed={seed}]: "
          f"point={acc_a - acc_b:.4f}, resample_mean={mean_diff:.4f}, CI=[{lo:.4f}, {hi:.4f}]")
    print("=" * 64)


if __name__ == "__main__":
    main()
