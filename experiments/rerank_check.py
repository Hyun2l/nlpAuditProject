# -*- coding: utf-8 -*-
"""리랭커 점검. audit_rag.py의 main()에서 검색 → 리랭크 → 근거 선택 → 근거 점검까지만 실행한다.

답은 생성하지 않는다. cache/는 읽기만 하고, 점검용 Milvus DB는 임시 폴더에 만들었다가 지운다.
결과는 화면에만 출력한다. 근거 점검에 실패하거나 출처가 저장본과 다르면 종료 코드 1을 돌려준다.

실행 (작업 디렉터리는 프로젝트 폴더)
  python experiments/rerank_check.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import audit_rag as ar  # noqa: E402

import numpy as np  # noqa: E402

CACHE = ROOT / "cache"


def blocked(*_args, **_kwargs):
    raise RuntimeError("이 점검에서는 생성과 재임베딩을 하지 않는다.")


for _name in (
    "embed_chunks", "write_generation", "generate_saved", "generate_answer",
    "generate_hf", "answer_with_mlx", "answer_with_ollama",
):
    setattr(ar, _name, blocked)


def load_vectors(chunks) -> np.ndarray:
    """저장된 임베딩을 읽기만 한다. 설정이 다르면 다시 만들지 않고 멈춘다."""
    signature = {
        "model": ar.EMBED_MODEL, "n": len(chunks), "chunk": ar.CHUNK_TOKENS,
        "overlap": ar.CHUNK_OVERLAP, "parser": 2,
    }
    if json.loads((CACHE / "embeddings_stamp.json").read_text(encoding="utf-8")) != signature:
        raise SystemExit("cache/embeddings.npy가 지금 청크 설정과 맞지 않는다.")
    return np.load(CACHE / "embeddings.npy")


def search(chunks, vectors) -> dict:
    """main()의 하이브리드 검색과 같은 순서로 질문별 후보를 만든다."""
    import torch
    from sentence_transformers import SentenceTransformer

    bm25 = ar.KiwiBM25()
    bm25.fit([c.search_text for c in chunks])
    client = ar.build_milvus(chunks, vectors)
    device = "cpu" if sys.platform == "darwin" else ar.device_name()
    embedder = SentenceTransformer(ar.EMBED_MODEL, device=device, model_kwargs={"torch_dtype": torch.float16})
    packs = {}
    for qid, query in ar.QUERIES.items():
        qvec = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
        dense = ar.dense_search(client, qvec, ar.EACH_K)
        sparse = bm25.diverse_topk(query, chunks, k=24)
        forced = []
        if any(word in query for word in ("환율", "주가", "이자", "시장")):
            latest = max(c.year for c in chunks if c.subkey in ar.COLLAPSE_KEYS)
            for key in ("환율", "이자율", "주가", "서문"):
                for c in chunks:
                    if c.year == latest and c.subkey == key and c.id not in sparse:
                        sparse.append(c.id)
                        forced.append(c.id)
                        break
        candidates = []
        for doc_id, score in ar.rrf_fuse([dense, sparse])[: ar.EACH_K * 2]:
            candidates.append(replace(chunks[doc_id], score=score))
        packs[qid] = {"query": query, "candidates": candidates, "forced": set(forced)}
    client.close()
    del embedder
    ar.free_memory()
    return packs


def main() -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ar.EMBED_MODEL)
    tokenizer.model_max_length = int(1e9)
    chunks = ar.chunk_sections(ar.run_parse_only(), tokenizer)
    vectors = load_vectors(chunks)
    with tempfile.TemporaryDirectory() as tmp:
        ar.CACHE = Path(tmp)
        ar.DB_PATH = Path(tmp) / "check.db"
        packs = search(chunks, vectors)
    ar.rerank_queries(packs)

    saved = json.loads((CACHE / "generation_job.json").read_text(encoding="utf-8"))
    failed = False
    for qid, pack in packs.items():
        ranked = pack["ranked"]
        by_id = {c.id: c for c in ranked}
        rank = {c.id: i for i, c in enumerate(ranked, 1)}
        selected = ar.attach_intros(ar.select_chunks(ranked, chunks), chunks)
        selected = [by_id.get(c.id, c) for c in selected]
        problems = ar.retrieval_audit(qid, selected)
        now = {(c.year, c.path, c.body[:180]) for c in selected}
        before = {(s["year"], s["path"], s["preview"]) for s in saved[qid]["sources"]}
        failed |= bool(problems) or now != before
        print(f"\n=== {qid} 후보 {len(ranked)} → 선택 {len(selected)} | 근거 점검: {problems or '통과'}"
              f" | 저장본과 출처 {'일치' if now == before else '다름'} ===")
        for year, path, _ in sorted(before - now):
            print(f"  저장본에만 있음: {year} {path}")
        for year, path, _ in sorted(now - before):
            print(f"  새로 들어옴: {year} {path}")
        for c in sorted(selected, key=lambda c: (c.year, c.order)):
            mark = " [직접 투입]" if c.id in pack["forced"] else ""
            print(f"  {rank.get(c.id, '-')}위 score={c.score:.6f} {c.year} | {c.path[:70]}{mark}")
    print("\n점검 끝. 답은 생성하지 않았다.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
