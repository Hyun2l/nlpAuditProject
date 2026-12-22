# -*- coding: utf-8 -*-
"""Q3에서 리랭커 점수 대신 연도 한정 검색의 순위로 상위 k개만 남긴다. 직접 투입은 하지 않는다.

1. 2025년으로 한정해 검색하고 상위 k개를 근거로 삼아 저장본과 비교한다.
   순위는 RRF(지금의 합치기), Dense만, BM25만 세 가지로 본다.
2. k가 2025년에만 맞는 값인지 보려고, 다른 해를 각각 최신 연도로 가정하고
   시장위험 네 구역(환율, 이자율, 주가, 재무위험관리 서문)이 몇 위 안에 다 들어오는지 센다.
3. 이웃 창과 주석 개요까지 붙인 최종 근거에 해마다 네 구역이 다 있는지 확인한다.

시점을 묻는 Q1, Q2에는 이 방법을 쓰지 않는다. 리랭커와 답 생성은 실행하지 않고, cache/는 읽기만 한다.

실행 (작업 디렉터리는 프로젝트 폴더)
  python experiments/search_rank_topk.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import latest_year_search as ly  # noqa: E402

import numpy as np  # noqa: E402

nf, ar, rc = ly.nf, ly.ar, ly.rc
KS = range(3, 11)


def is_target(chunk) -> str | None:
    """시장위험 네 구역이면 그 이름을 돌려준다. 자본위험도 subkey가 서문이라 경로로 구분한다."""
    if "재무위험관리" not in chunk.path:
        return None
    if chunk.subkey in {"환율", "이자율", "주가"}:
        return chunk.subkey
    return "서문" if chunk.subkey == "서문" and " | " not in chunk.path else None


def main() -> None:
    query = ar.QUERIES["Q3"]
    assert nf.scope(query) == "latest"
    chunks, vectors = nf.load_chunks()
    years = sorted({c.year for c in chunks})
    bm25 = ar.KiwiBM25()
    bm25.fit([c.search_text for c in chunks])
    full_model = bm25.model
    orders = {}
    with tempfile.TemporaryDirectory() as tmp:
        nf.use_temp_db(tmp)
        client = ar.build_milvus(chunks, vectors)
        embedder = nf.load_embedder()
        qvec = nf.encode(embedder, query)
        for year in years:
            dense = ly.dense_ids(client, qvec, year)
            bm25.model = ly.YearMasked(full_model, np.array([c.year == year for c in chunks]))
            sparse = bm25.diverse_topk(query, chunks, k=24)
            orders[year] = {"RRF": [i for i, _ in ar.rrf_fuse([dense, sparse])], "Dense": dense, "BM25": sparse}
        client.close()

    latest = years[-1]
    saved = json.loads((rc.CACHE / "generation_job.json").read_text(encoding="utf-8"))["Q3"]["sources"]
    before = {(s["year"], s["path"], s["preview"]) for s in saved}
    print(f"\n######## 1. {latest}년 한정 검색 순위 상위 10개 (RRF)")
    for n, i in enumerate(orders[latest]["RRF"][:10], 1):
        c = chunks[i]
        print(f"  {n:2d}위 {'★' if is_target(c) else ' '} {c.path[:75]}")
    for name in ("RRF", "Dense", "BM25"):
        print(f"\n[{name}] 상위 k개만 남긴 최종 근거")
        for k in KS:
            selected = nf.finish([chunks[i] for i in orders[latest][name][:k]], chunks)
            now = {(c.year, c.path, c.body[:180]) for c in selected}
            print(f"  k={k:2d}: 근거 {len(selected):2d}개 | 저장본과 같음 {now == before}"
                  f" (빠짐 {len(before - now)}, 추가 {len(now - before)}) | 점검 {ar.retrieval_audit('Q3', selected) or '통과'}")

    print("\n######## 2. 각 해를 최신 연도로 가정했을 때 네 구역의 순위")
    for name in ("RRF", "Dense", "BM25"):
        print(f"\n[{name}]")
        for year in years:
            place = {}
            for n, i in enumerate(orders[year][name], 1):
                topic = is_target(chunks[i])
                if topic:
                    place.setdefault(topic, n)
            exists = {is_target(c) for c in chunks if c.year == year} - {None}
            missing = sorted(exists - set(place))
            need = "불가(검색에서 빠짐)" if missing else f"k={max(place.values())}"
            print(f"  {year}: {({t: place.get(t, '-') for t in nf.MARKET_KEYS if t in exists})} | 다 담으려면 {need}"
                  f"{' | 원문에 없음: ' + ', '.join(sorted(set(nf.MARKET_KEYS) - exists)) if len(exists) < 4 else ''}")

    print("\n######## 3. 해마다 RRF 상위 k개 + 이웃 창·주석 개요를 붙인 최종 근거")
    for k in (3, 4, 5):
        print(f"\n[k={k}]")
        for year in years:
            selected = nf.finish([chunks[i] for i in orders[year]["RRF"][:k]], chunks)
            exists = {is_target(c) for c in chunks if c.year == year} - {None}
            missing = sorted(exists - {is_target(c) for c in selected})
            others = sorted({c.path[:45] for c in selected if not is_target(c)})
            print(f"  {year}: 근거 {len(selected)}개 | 빠진 구역 {missing or '없음'} | 무관한 구역 {others or '없음'}")


if __name__ == "__main__":
    main()
