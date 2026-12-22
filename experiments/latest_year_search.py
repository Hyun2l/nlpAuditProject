# -*- coding: utf-8 -*-
"""질문 형태가 "최신 연도"면 검색 자체를 최신 연도 조각으로 한정한다. 직접 투입은 하지 않는다.

- Dense: Milvus 검색에 `year == 최신 연도` 필터를 건다.
- BM25: 점수(IDF 포함)는 전체 조각으로 계산하고, 다른 연도의 점수를 0으로 만들어 뺀다.
- 시점을 묻는 질문(noforce.scope가 "all")은 지금처럼 모든 연도에서 검색한다.

최종 근거를 cache/generation_job.json의 출처와 비교하고 근거 점검을 돌린다.
audit_rag.py는 불러다 쓰기만 하고 답은 생성하지 않는다. cache/는 읽기만 한다.

실행 (작업 디렉터리는 프로젝트 폴더)
  python experiments/latest_year_search.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import noforce as nf  # noqa: E402

import numpy as np  # noqa: E402

ar, rc = nf.ar, nf.rc


class YearMasked:
    """BM25 점수에서 정해진 연도 밖의 조각을 0점으로 만든다. topk 계열은 0점 조각을 고르지 않는다."""

    def __init__(self, model, mask: np.ndarray):
        self.model, self.mask = model, mask

    def get_scores(self, tokens):
        return np.where(self.mask, self.model.get_scores(tokens), 0.0)


def dense_ids(client, qvec, year: int | None) -> list[int]:
    if year is None:
        return ar.dense_search(client, qvec, ar.EACH_K)
    hits = client.search(
        collection_name="audit", data=[qvec.tolist()], limit=ar.EACH_K,
        filter=f"year == {year}", output_fields=["year"],
    )[0]
    return [int(hit["id"]) for hit in hits]


def search(chunks, vectors) -> dict:
    latest = max(c.year for c in chunks)
    bm25 = ar.KiwiBM25()
    bm25.fit([c.search_text for c in chunks])
    full_model = bm25.model
    mask = np.array([c.year == latest for c in chunks])
    packs = {}
    with tempfile.TemporaryDirectory() as tmp:
        nf.use_temp_db(tmp)
        client = ar.build_milvus(chunks, vectors)
        embedder = nf.load_embedder()
        for qid, query in ar.QUERIES.items():
            year = latest if nf.scope(query) == "latest" else None
            dense = dense_ids(client, nf.encode(embedder, query), year)
            bm25.model = YearMasked(full_model, mask) if year else full_model
            sparse = bm25.diverse_topk(query, chunks, k=24)
            fused = ar.rrf_fuse([dense, sparse])[: ar.EACH_K * 2]
            candidates = [replace(chunks[i], score=s) for i, s in fused]
            if year:
                assert all(c.year == year for c in candidates), "다른 연도 조각이 섞였다"
            packs[qid] = {"query": query, "candidates": candidates, "dense": dense, "sparse": sparse, "year": year}
        client.close()
        del embedder
        ar.free_memory()
    return packs


def main() -> None:
    chunks, vectors = nf.load_chunks()
    packs = search(chunks, vectors)
    ar.rerank_queries(packs)
    saved = json.loads((rc.CACHE / "generation_job.json").read_text(encoding="utf-8"))

    def key(c):
        return (c.year, c.path, c.body[:180])

    for qid, pack in packs.items():
        ranked, query = pack["ranked"], pack["query"]
        pos = {c.id: (n, c.score) for n, c in enumerate(ranked, 1)}
        before = {(s["year"], s["path"], s["preview"]) for s in saved[qid]["sources"]}
        print(f"\n######## {qid} | 검색 범위 {pack['year'] or '모든 연도'} | 후보 {len(ranked)}")
        if pack["year"]:
            for c in chunks:
                if c.year == pack["year"] and c.subkey in nf.MARKET_KEYS:
                    d = pack["dense"].index(c.id) + 1 if c.id in pack["dense"] else "-"
                    s = pack["sparse"].index(c.id) + 1 if c.id in pack["sparse"] else "-"
                    r = f"{pos[c.id][0]}위 {pos[c.id][1]:.3g}" if c.id in pos else "후보에 없음"
                    print(f"  {c.subkey}: {c.path[-40:]} | Dense {d} BM25 {s} | 리랭커 {r}")
        rules = {"기존 규칙": ar.attach_intros(ar.select_chunks(ranked, chunks), chunks)}
        for relevance in ("topic", 0.005, 0.2):
            label = "기존 관련성 기준" if relevance == "topic" else f"주제 이름 없이 1위의 {relevance:.1%}"
            rules[f"질문 형태 규칙, {label}"] = nf.select_by_scope(query, ranked, chunks, relevance)
        for name, selected in rules.items():
            now = {key(c) for c in selected}
            print(f"  [{name}] {len(selected)}개 | 저장본과 같음 {now == before}"
                  f" (빠짐 {len(before - now)}, 추가 {len(now - before)}) | 근거 점검 {ar.retrieval_audit(qid, selected) or '통과'}")
            for c in sorted(selected, key=lambda c: (c.year, c.order)):
                if key(c) not in before:
                    where = f"{pos[c.id][0]}위 {pos[c.id][1]:.3g}" if c.id in pos else "이웃/개요로 추가"
                    print(f"      + {c.year} {c.path[-60:]} | {where}")
            for year, path, _ in sorted(before - now):
                print(f"      - {year} {path[-60:]}")


if __name__ == "__main__":
    main()
