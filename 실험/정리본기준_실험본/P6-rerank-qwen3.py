# ════════════════════════════════════════════════════════════════
#  삼성전자 감사보고서 RAG · 팀 실험 템플릿 [정리본 기준판] (검색만, 생성 없음)
#  원본: 조원의 「실험_템플릿.py」. 규칙·칸 구조·결과 저장 형식은 그대로 두고,
#        기준값과 공용 코드를 정리본(audit_rag.py)에 맞췄다.
#  실행: 정리본 폴더(audit_rag.py가 있는 곳)에서  python 실험/실험_템플릿_정리본기준.py
#        추가 설치 없음 (정리본 requirements.txt 그대로)
#
#  규칙 1. 아래 ▶ 칸에서 "내 담당 슬롯 하나"만 바꾼다. 나머지는 기준값 그대로.
#  규칙 2. EXP 이름에 바꾼 값을 적는다. (예: "P3-kure")
#  규칙 3. 결과는 실험/결과/<EXP>.json 으로 저장된다. 표는 손으로 옮기지 말고 집계.py가 만든다.
#  규칙 4. audit_rag.py와 cache/는 읽기만 한다. 이 파일이 만드는 캐시·DB는 실험/_cache/ 에만 쓴다.
# ════════════════════════════════════════════════════════════════

# ▶ 0. 실험 이름 ─ 매번 바꾼다
EXP = "P6-rerank-qwen3"

# ▶ 1. 청킹 [담당 A]  (토큰 수, 겹침), 작은 표(24행 이하) 포함 여부
CHUNK = (420, 120)          # 후보 (512, 64) (800, 100)
TABLES = True               # 후보 False (조원 원본 템플릿처럼 표를 뺌)

# ▶ 2. 정리본 규칙 [담당 A]  ─ 정리본이 세 질문에 맞춰 넣은 장치. 하나씩 꺼 보며 효과를 잰다.
YEAR_RULE = True            # 선택 단계: 소송·리스는 연도별 1구역씩, 시장위험은 최신 연도만, 같은 소제목 창 묶기
                            #   False → 리랭커 상위 FINAL개만 남김 (조원 원본 템플릿 방식)
DIVERSE_BM25 = True         # 단어 검색: 소제목마다 한 칸을 먼저 확보  (False → 점수순 상위만)
LATEST_INJECT = True        # 시장위험 질문이면 최신 연도의 환율·이자율·주가·서문 구역을 후보에 넣음

# ▶ 3. 임베딩 [담당 B]                       기준 "bge-ko"   후보 "kure" "qwen3"
EMBED = "bge-ko"

# ▶ 4. BM25 토크나이저 [담당 B]               기준 "kiwi"    후보 "regex"
TOKENIZER = "kiwi"

# ▶ 5. 검색 방식 [담당 B]  방식, 검색기마다 가져올 후보 수
MODE = "hybrid"             # 후보 "dense" "sparse"
EACH_K = 20                 # 후보 10, 40  (hybrid면 RRF 뒤 최대 EACH_K*2개가 리랭커로 감)

# ▶ 6. 리랭커 [담당 C]  모델 / (YEAR_RULE=False일 때만) 최종 문서 수, 점수 임계값
RERANK = "qwen3"            # 후보 "qwen3" (조원 원본 템플릿 모델), "none" (RRF 순서 그대로)
FINAL, THRESHOLD = 8, None  # 후보 (5, None) (8, 0.3)

# ════════ 여기 아래는 공용 코드: 담당자가 아니면 건드리지 않는다 ════════
import json, re, sys, time
from dataclasses import replace
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "audit_rag.py").exists())  # audit_rag.py가 있는 정리본 폴더
sys.path.insert(0, str(ROOT))
import audit_rag as ar  # 정리본 함수를 그대로 불러 쓴다 (파일은 수정하지 않음)
import os
if os.environ.get("RAG_DEVICE"):  # 예: GPU를 다른 프로그램(Ollama 27b 등)이 쓰고 있으면 RAG_DEVICE=cpu 로 실행
    ar.device_name = lambda: os.environ["RAG_DEVICE"]

OUT = ROOT / "실험"
EMBEDDERS = {"bge-ko": "dragonkue/BGE-m3-ko", "kure": "nlpai-lab/KURE-v1", "qwen3": "Qwen/Qwen3-Embedding-0.6B"}
RERANKERS = {"bge-ko": "dragonkue/bge-reranker-v2-m3-ko", "qwen3": "Qwen/Qwen3-Reranker-0.6B", "none": None}
QUERIES = ar.QUERIES  # 조원 템플릿과 같은 질문 3개 (글자까지 같음)

# 근거 체크 (조장 D만 수정). 앞의 14개는 조원 원본 템플릿과 같다.
# 뒤의 2개(★)는 표 안에만 있는 숫자라 원본 템플릿(표 제외)으로는 찾을 수 없어 따로 센다.
EVIDENCE = {
    "Q1": [("2012.8 평결", lambda t: "2012년 8월 24일" in t),
           ("2014.3 1심", lambda t: "2014년 3월 6일" in t),
           ("2016.12 대법원 인용", lambda t: "2016년 12월 6일" in t),
           ("2017.11 대법원 기각", lambda t: "2017년 11월 6일" in t),
           ("2014.8 미국 외 취하", lambda t: "미국 외" in t and "취하" in t),
           ("2018 합의 종결", lambda t: "2018년 감사보고서" in t and "합의에 따라 종결" in t)],
    "Q2": [("2017 리스", lambda t: "148,509" in t and "43,627" in t),
           ("2018 리스", lambda t: "157,141" in t and "130,689" in t),
           ("2019 리스", lambda t: "162,392" in t),
           ("2020+ 노이즈 없음", lambda t: not any(f"[{y}년 감사보고서" in t for y in range(2020, 2026)))],
    "Q3": [("환율 관리", lambda t: "환율변동위험" in t and "선물환" in t),
           ("이자율 관리", lambda t: "이자율변동위험" in t and "내부자금" in t),
           ("주가 관리", lambda t: "주가변동위험" in t and "지분상품" in t),
           ("2025 최신 포함", lambda t: "2025년 감사보고서" in t and "41,300" in t)],
}
EXTRA = {"Q3": [("★환율 5% 171,804", lambda t: "171,804" in t), ("★이자율 1% 28,000", lambda t: "28,000" in t)]}


class RegexBM25(ar.KiwiBM25):
    """조원 원본 템플릿의 정규식 토크나이저. 검색 함수는 정리본 것을 그대로 쓴다."""
    def tokenize(self, text):
        return re.findall(r"[가-힣a-zA-Z0-9]+", text.lower())


def sparse_ids_for(bm25, query, chunks):
    if DIVERSE_BM25:
        return bm25.diverse_topk(query, chunks, k=max(24, EACH_K))
    return bm25.topk(query, max(24, EACH_K))


def rerank_qwen3(packs):
    """조원 원본 템플릿의 Qwen3 리랭커 점수 방식 그대로."""
    import torch, torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM
    dev = ar.device_name()
    tok = AutoTokenizer.from_pretrained(RERANKERS["qwen3"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(RERANKERS["qwen3"], dtype=torch.bfloat16).to(dev).eval()
    no, yes = tok.convert_tokens_to_ids("no"), tok.convert_tokens_to_ids("yes")
    pre = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    suf = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    for pack in packs.values():
        for c in pack["candidates"]:
            pair = f"{pre}<Instruct>: Given a question about Samsung Electronics' audit reports, retrieve passages that answer the question.\n<Query>: {pack['query']}\n<Document>: {c.header}\n{c.body[:1000]}{suf}"
            x = tok(pair, truncation=True, max_length=1536, return_tensors="pt").to(dev)
            with torch.no_grad():
                lg = model(**x).logits[0, -1]
            c.score = F.log_softmax(torch.stack([lg[no], lg[yes]]).float(), 0)[1].exp().item()
        pack["ranked"] = sorted(pack["candidates"], key=lambda c: -c.score)
    del model
    ar.free_memory()


def select(ranked, chunks):
    if YEAR_RULE:
        return ar.attach_intros(ar.select_chunks(ranked, chunks), chunks)
    final = []
    for c in ranked:
        if THRESHOLD is not None and c.score < THRESHOLD and final:
            continue
        final.append(c)
        if len(final) == FINAL:
            break
    return final


def score(qid, selected):
    text = "\n".join(f"{c.header}\n{c.body}" for c in selected)
    hit = [(name, fn(text)) for name, fn in EVIDENCE[qid]]
    extra = [(name, fn(text)) for name, fn in EXTRA.get(qid, [])]
    return {"x": sum(h for _, h in hit), "n": len(hit), "missed": [n for n, h in hit if not h],
            "years": [c.year for c in selected], "scores": [round(c.score, 4) for c in selected],
            "extra_x": sum(h for _, h in extra), "extra_n": len(extra), "extra_missed": [n for n, h in extra if not h],
            "n_docs": len(selected), "chars": len(text),
            "audit_problems": ar.retrieval_audit(qid, selected),   # 정리본 자체 근거 점검 (생성 전 관문)
            "sources": [{"year": c.year, "path": c.path, "preview": c.body[:80]} for c in selected]}


def same_as_adopted(qid, selected):
    """채택 답을 만들 때의 근거(cache/generation_job.json)와 구역·순서까지 같은지."""
    job = json.loads((ar.CACHE / "generation_job.json").read_text(encoding="utf-8"))[qid]["sources"]
    mine = [(c.year, c.path, c.body[:150]) for c in selected]
    theirs = [(s["year"], s["path"], s["preview"][:150]) for s in job]
    return mine == theirs


t0 = time.time()
# 정리본 모듈의 설정값을 이 실행에서만 바꾼다 (파일은 그대로). 캐시와 DB는 실험/_cache/ 로 돌린다.
work = OUT / "_cache" / f"{EMBED}_{CHUNK[0]}-{CHUNK[1]}_{'표' if TABLES else '표없음'}"
work.mkdir(parents=True, exist_ok=True)
ar.CHUNK_TOKENS, ar.CHUNK_OVERLAP = CHUNK
ar.MAX_TABLE_ROWS = 24 if TABLES else 0
ar.EMBED_MODEL = EMBEDDERS[EMBED]
adopted_cache, ar.CACHE = ar.CACHE, work
ar.DB_PATH = OUT / "_cache" / f"_db_{re.sub(r'[^0-9A-Za-z가-힣.+-]', '_', EXP)}.db"

sections = ar.load_sections(ar.REPORT_DIR)
from transformers import AutoTokenizer
splitter_tok = AutoTokenizer.from_pretrained(EMBEDDERS["bge-ko"])  # 청크 경계는 임베딩과 무관하게 같은 토크나이저로 자른다
splitter_tok.model_max_length = int(1e9)
chunks = ar.chunk_sections(sections, splitter_tok)
bm25 = RegexBM25() if TOKENIZER == "regex" else ar.KiwiBM25()
bm25.fit([c.search_text for c in chunks])
vectors = ar.embed_chunks(chunks)          # 실험/_cache/<설정>/embeddings.npy 에 저장·재사용
client = ar.build_milvus(chunks, vectors)

import torch
from sentence_transformers import SentenceTransformer
query_device = "cpu" if sys.platform == "darwin" else ar.device_name()
embedder = SentenceTransformer(EMBEDDERS[EMBED], device=query_device, model_kwargs={"torch_dtype": torch.float16})

packs = {}
for qid, q in QUERIES.items():
    qvec = embedder.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0].astype("float32")
    dense = ar.dense_search(client, qvec, EACH_K)
    sparse = sparse_ids_for(bm25, q, chunks)
    if LATEST_INJECT and any(w in q for w in ("환율", "주가", "이자", "시장")):
        latest = max(c.year for c in chunks if c.subkey in ar.COLLAPSE_KEYS)
        target = dense if MODE == "dense" else sparse
        for key in ("환율", "이자율", "주가", "서문"):
            for c in chunks:
                if c.year == latest and c.subkey == key and c.id not in target:
                    target.append(c.id)
                    break
    lists = {"dense": [dense], "sparse": [sparse], "hybrid": [dense, sparse]}[MODE]
    fused = ar.rrf_fuse(lists)
    cands = []
    for doc_id, s in fused[: EACH_K * 2]:
        c = replace(chunks[doc_id]); c.score = s; cands.append(c)
    packs[qid] = {"query": q, "candidates": cands}
del embedder
client.close()
ar.free_memory()

if RERANK == "bge-ko":
    ar.RERANK_MODEL = RERANKERS["bge-ko"]
    ar.rerank_queries(packs)
elif RERANK == "qwen3":
    rerank_qwen3(packs)
else:
    for p in packs.values():
        p["ranked"] = list(p["candidates"])  # RRF 점수 순서 그대로

ar.CACHE = adopted_cache  # 채택 근거 비교는 정리본 cache/ 를 읽기만 한다
per_q = {}
for qid, p in packs.items():
    sel = select(p["ranked"], chunks)
    r = score(qid, sel)
    r["same_as_adopted"] = same_as_adopted(qid, sel)
    per_q[qid] = r
    print(EXP, qid, f"{r['x']}/{r['n']}", "놓침:", r["missed"], "| ★", f"{r['extra_x']}/{r['extra_n']}" if r["extra_n"] else "-",
          "| 문서", r["n_docs"], "개", r["chars"], "자 | 정리본 점검:", r["audit_problems"] or "통과",
          "| 채택 근거와 동일:", r["same_as_adopted"], flush=True)

total = sum(v["x"] for v in per_q.values())
extra = sum(v["extra_x"] for v in per_q.values())
(OUT / "결과").mkdir(parents=True, exist_ok=True)
json.dump({"exp": EXP, "template": "정리본기준",
           "config": {"CHUNK": CHUNK, "TABLES": TABLES, "YEAR_RULE": YEAR_RULE, "DIVERSE_BM25": DIVERSE_BM25,
                      "LATEST_INJECT": LATEST_INJECT, "EMBED": EMBED, "TOKENIZER": TOKENIZER, "MODE": MODE,
                      "EACH_K": EACH_K, "RERANK": RERANK, "FINAL": FINAL, "THRESHOLD": THRESHOLD,
                      "device": ar.device_name()},
           "total": total, "total_with_extra": total + extra, "n_chunks": len(chunks), "per_q": per_q,
           "seconds": round(time.time() - t0)},
          open(OUT / "결과" / f"{EXP}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"저장: 실험/결과/{EXP}.json  합계 {total}/14  (★ 포함 {total + extra}/16)  {time.time() - t0:.0f}s")
