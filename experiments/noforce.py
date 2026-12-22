# -*- coding: utf-8 -*-
"""Q3에 2025년 구역을 직접 넣는 코드를 끄면 검색만으로 그 구역이 후보에 들어오는지 확인한다.

함께 확인하는 것
- 본문이 1000자를 넘어 리랭커 입력에서 잘리는 조각이 Q1~Q3 후보에 있는지
- 주제 이름 대신 질문 형태로 연도 범위를 정하면(scope) 최종 근거가 어떻게 되는지

audit_rag.py는 불러다 쓰기만 하고 답은 생성하지 않는다. cache/는 읽기만 하며,
Milvus DB는 임시 폴더에 만들었다가 지운다. 결과는 화면에만 출력한다.

실행 (작업 디렉터리는 프로젝트 폴더)
  python experiments/noforce.py
"""

from __future__ import annotations

import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerank_check as rc  # noqa: E402  생성·재임베딩 함수를 막아 둔다

import numpy as np  # noqa: E402

ar = rc.ar
MARKET_KEYS = ("환율", "이자율", "주가", "서문")
TOPIC_KEYS = {"소송", "리스", "환율", "이자율", "주가", "서문", "신용", "유동성"}  # select_chunks의 interesting과 같다
BODY_LIMIT = 1000  # rerank_queries가 본문을 자르는 글자 수


def load_chunks():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ar.EMBED_MODEL)
    tokenizer.model_max_length = int(1e9)
    chunks = ar.chunk_sections(ar.load_sections(), tokenizer)
    return chunks, rc.load_vectors(chunks)


def load_embedder():
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cpu" if sys.platform == "darwin" else ar.device_name()
    return SentenceTransformer(ar.EMBED_MODEL, device=device, model_kwargs={"torch_dtype": torch.float16})


def encode(embedder, query: str) -> np.ndarray:
    return embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)


def use_temp_db(tmp: str) -> None:
    ar.CACHE = Path(tmp)
    ar.DB_PATH = Path(tmp) / "experiment.db"


def scope(query: str) -> str:
    """질문이 시점을 물으면 모든 연도(all), 아니면 최신 연도(latest)."""
    return "all" if re.search(r"언제|어느\s*해|몇\s*년|어떤\s*해|연도별|기간|추이", query) else "latest"


def finish(chosen, chunks):
    """select_chunks의 뒷부분과 같다. 이웃 창을 붙이고 겹치는 창을 뺀 뒤 주석 개요를 붙인다."""
    picked, have = [], set()
    for chunk in chosen:
        for extra in ar.expand_related(chunk, chunks):
            if extra.id in have:
                continue
            have.add(extra.id)
            if any(
                prev.year == extra.year and prev.path == extra.path
                and ar.fourgram_overlap(prev.body, extra.body) >= 0.9
                for prev in picked
            ):
                continue
            picked.append(extra)
    return ar.attach_intros(picked, chunks)


def select_by_scope(query: str, ranked, chunks, relevance):
    """연도 범위를 질문 형태로 정해 근거를 고른다.

    relevance="topic"이면 관련성은 기존 기준(주제 이름 + 비율)을 쓰고,
    숫자면 주제 이름 없이 1위 점수 대비 그 비율 이상만 남긴다.
    """
    years = scope(query)
    latest = max(c.year for c in chunks)
    best = max(c.score for c in ranked)
    groups = defaultdict(list)
    for chunk in ranked:
        if years == "all" or chunk.year == latest:
            groups[chunk.subkey].append(chunk)
    chosen = []
    for key, group in groups.items():
        topic = relevance == "topic" and key in TOPIC_KEYS
        if topic:
            floor = 0.0 if years == "latest" else 0.005
        else:
            floor = 0.2 if relevance == "topic" else relevance
        group = sorted((c for c in group if c.score >= best * floor), key=lambda c: -c.score)
        if not group:
            continue
        if years == "all" and (topic or relevance != "topic"):
            by_year = {}
            for chunk in group:
                by_year.setdefault(chunk.year, chunk)
            chosen += by_year.values()
        else:
            chosen.append(group[0])
    return finish(chosen, chunks)


def search_both(chunks, vectors):
    """직접 투입을 켠 후보와 끈 후보를 함께 만든다. 투입을 켠 쪽이 지금의 main()과 같다."""
    bm25 = ar.KiwiBM25()
    bm25.fit([c.search_text for c in chunks])
    latest = max(c.year for c in chunks)
    packs, info = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        use_temp_db(tmp)
        client = ar.build_milvus(chunks, vectors)
        embedder = load_embedder()
        for qid, query in ar.QUERIES.items():
            qvec = encode(embedder, query)
            dense = ar.dense_search(client, qvec, ar.EACH_K)
            base = bm25.diverse_topk(query, chunks, k=24)
            sparse = list(base)
            if any(word in query for word in ("환율", "주가", "이자", "시장")):
                for key in MARKET_KEYS:
                    for c in chunks:
                        if c.year == latest and c.subkey == key and c.id not in sparse:
                            sparse.append(c.id)
                            break
            limit = ar.EACH_K * 2
            on = [i for i, _ in ar.rrf_fuse([dense, sparse])[:limit]]
            off = [i for i, _ in ar.rrf_fuse([dense, base])[:limit]]
            assert set(off) <= set(on)
            dense_all = np.argsort(-(vectors @ qvec))
            sparse_all = np.argsort(-bm25.model.get_scores(bm25.tokenize(query)))
            info[qid] = {
                "off": off, "dense": dense, "base": base,
                "forced": [i for i in sparse if i not in base],
                "dense_rank": {int(i): n for n, i in enumerate(dense_all, 1)},
                "sparse_rank": {int(i): n for n, i in enumerate(sparse_all, 1)},
            }
            packs[qid] = {"query": query, "candidates": [replace(chunks[i]) for i in on]}
        client.close()
        del embedder
        ar.free_memory()
    return packs, info


def main() -> None:
    chunks, vectors = load_chunks()
    latest = max(c.year for c in chunks)
    packs, info = search_both(chunks, vectors)
    ar.rerank_queries(packs)
    current = {
        qid: {c.id for c in ar.attach_intros(ar.select_chunks(p["ranked"], chunks), chunks)}
        for qid, p in packs.items()
    }

    long_ids = {c.id for c in chunks if len(c.body) > BODY_LIMIT}
    print("\n######## 2. 본문 1000자 초과 조각")
    print("전체", len(long_ids))
    for qid, pack in packs.items():
        ranked = pack["ranked"]
        hits = [(n, c) for n, c in enumerate(ranked, 1) if c.id in long_ids]
        print(f"{qid}: 후보 {len(ranked)} 중 {len(hits)}개 | 최종 근거 중 {len(current[qid] & long_ids)}개")
        for n, c in hits:
            print(f"   {n}위 {c.year} {c.path[-50:]} 본문 {len(c.body)}자")

    q3 = info["Q3"]
    print("\n######## 3a. 직접 투입 끔: 2025 구역이 후보에 있나")
    print("후보", len(q3["off"]), "(투입 켬", len(packs["Q3"]["candidates"]), ")")
    for key in MARKET_KEYS:
        for c in chunks:
            if c.year == latest and c.subkey == key:
                print(
                    f"  {key} id={c.id} {c.path[-45:]} | 후보 {'있음' if c.id in q3['off'] else '없음'}"
                    f" | 의미검색 전체 {q3['dense_rank'][c.id]}위(상위20 {c.id in q3['dense']})"
                    f" | BM25 전체 {q3['sparse_rank'][c.id]}위(선정24 {c.id in q3['base']})"
                    f" | 투입대상 {c.id in q3['forced']} | {c.body[:40]!r}"
                )

    print("\n######## 3b. 투입 끔 + 질문 형태 연도 규칙")
    for qid, pack in packs.items():
        ranked = [c for c in pack["ranked"] if c.id in info[qid]["off"]]
        pos = {c.id: (n, c.score) for n, c in enumerate(ranked, 1)}
        in_latest = [(pos[c.id][0], c.subkey[:14]) for c in ranked if c.year == latest]
        print(f"\n{qid} 범위={scope(pack['query'])} 후보 {len(ranked)} | 2025 후보: {in_latest}")
        plain = ar.attach_intros(ar.select_chunks(ranked, chunks), chunks)
        print("  [투입만 끔, 기존 규칙]", len(plain), "현재와 동일", {c.id for c in plain} == current[qid],
              "점검", ar.retrieval_audit(qid, plain) or "통과")
        for relevance in ("topic", 0.005, 0.2):
            selected = select_by_scope(pack["query"], ranked, chunks, relevance)
            ids = {c.id for c in selected}
            label = "기존 기준" if relevance == "topic" else f"1위의 {relevance:.1%}"
            print(f"  [질문 형태 규칙, 관련성={label}] {len(selected)}개 | 현재와 동일 {ids == current[qid]}"
                  f" | 점검 {ar.retrieval_audit(qid, selected) or '통과'}"
                  f" | 빠짐 {len(current[qid] - ids)} 추가 {len(ids - current[qid])}")
            if qid == "Q3" or ids != current[qid]:
                for c in sorted(selected, key=lambda c: (c.year, c.order)):
                    where = f"{pos[c.id][0]}위 {pos[c.id][1]:.3g}" if c.id in pos else "이웃/개요로 추가"
                    print(f"      {'+' if c.id not in current[qid] else ' '} {c.year} {c.path[-60:]} | {where}")


if __name__ == "__main__":
    main()
