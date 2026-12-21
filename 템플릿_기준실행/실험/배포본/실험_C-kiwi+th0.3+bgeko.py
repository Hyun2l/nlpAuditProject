# ════════════════════════════════════════════════════════════════
#  삼성전자 감사보고서 RAG · 팀 실험 템플릿 (검색만, 생성 없음)
#  실행: '최종 실습' 폴더에서  python 실험/배포본/실험_템플릿.py
#  Colab: !python 실험/배포본/실험_템플릿.py   (필요 패키지는 4회차 노트북과 같음, BM25 형태소는 !pip install kiwipiepy)
#
#  규칙 1. 아래 ▶ 칸에서 "내 담당 슬롯 하나"만 바꾼다. 나머지는 기준값 그대로.
#  규칙 2. EXP 이름에 바꾼 값을 적는다. (예: "S2-chunk1200")
#  규칙 3. 결과는 실험/결과/<EXP>.json 으로 저장된다. 표는 손으로 옮기지 말고 집계.py가 만든다.
# ════════════════════════════════════════════════════════════════

# ▶ 0. 실험 이름 ─ 매번 바꾼다
EXP = "C-kiwi+th0.3+bgeko"

# ▶ 1. 청킹 [담당 A]  (토큰 수, 겹침)         기준 (512, 64)   후보 (800, 100) (1200, 150)
CHUNK = (512, 64)

# ▶ 2. 연도 다양성 [담당 A]  최종 문서에서 같은 연도 청크 최대 몇 개?   기준 None(제한 없음)   후보 1, 2
YEAR_CAP = None

# ▶ 3. 임베딩 [담당 B]                       기준 "qwen3"   후보 "kure"
EMBED = "bge-ko"

# ▶ 4. BM25 토크나이저 [담당 B]               기준 "regex"   후보 "kiwi"
TOKENIZER = "kiwi"

# ▶ 5. 검색 방식 [담당 B]                     기준 "hybrid"  후보 "dense" "sparse"
MODE = "hybrid"

# ▶ 6. 리랭커 [담당 C]  후보 수 / 최종 문서 수 / 점수 임계값(이하 버림, 최소 1개는 남김)
POOL, FINAL, THRESHOLD = 10, 5, 0.3       # 후보 (10, 3, None) (10, 6, None) (10, 5, 0.3)

# ════════ 여기 아래는 공용 코드: 담당자가 아니면 건드리지 않는다 ════════
import os, re, glob, json, time
import torch, torch.nn.functional as F
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModelForCausalLM

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
EMBEDDERS = {"qwen3": "Qwen/Qwen3-Embedding-0.6B", "kure": "nlpai-lab/KURE-v1", "bge-ko": "dragonkue/BGE-m3-ko"}  # ◀ 공용 코드 추가: 정리본 임베딩
QUERIES = {
    "Q1": "삼성전자와 Apple 간의 특허 관련 소송이 진행되었던 기간은 언제이고, 소송의 진행 과정과 결과는 어땠습니까?",
    "Q2": "삼성전자에서는 어느 해에 해지불능운용리스 계약을 체결하고 있었고, 리스료 수익이 비용보다 많았던 해는 언제야?",
    "Q3": "삼성전자에서 환율 변동 · 주가 변동 · 이자율 변동 등의 시장 위험을 어떻게 관리하고 있는지에 대해 설명해주세요.",
}
# 근거 14개 (조장 D만 수정): 최종 문서 안에 정답에 필요한 원문 조각이 들어 있는지 확인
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

def parse_all():
    """모든 연도에 같은 함수: 표 밖 <p> 문단을 연도 메타데이터와 함께 문서 1개로"""
    docs = []
    for path in sorted(glob.glob("감사보고서/감사보고서_*.htm*")):
        year = re.search(r"\d{4}", os.path.basename(path)).group()
        soup = BeautifulSoup(open(path, "rb").read().decode("cp949"), "lxml")
        text = "\n".join(re.sub(r"[ \t\xa0]+", " ", p.get_text(" ", strip=True)) for p in soup.body.find_all("p") if not p.find_parent("table"))
        docs.append(Document(page_content=text, metadata={"year": year}))
    return docs

def make_chunks(raw, size, overlap):
    # 청크 경계는 임베딩과 무관하게 같은 토크나이저로 자른다 (임베딩 비교에 청크 차이가 섞이지 않게)
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        AutoTokenizer.from_pretrained(EMBEDDERS["qwen3"]), chunk_size=size, chunk_overlap=overlap)
    chunks = splitter.split_documents(raw)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
        c.page_content = f"[{c.metadata['year']}년 감사보고서]\n" + c.page_content
    return chunks

if TOKENIZER == "kiwi":
    from kiwipiepy import Kiwi
    _kiwi = Kiwi()
    tok = lambda t: [x.form for x in _kiwi.tokenize(t)]   # "환율변동위험" → 환율 / 변동 / 위험
else:
    tok = lambda t: re.findall(r"[가-힣a-zA-Z0-9]+", t.lower())

rr_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Reranker-0.6B", padding_side="left")
rr = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-Reranker-0.6B", dtype=torch.bfloat16).to(DEVICE).eval()
NO, YES = rr_tok.convert_tokens_to_ids("no"), rr_tok.convert_tokens_to_ids("yes")
PRE = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
SUF = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

def rerank(q, docs):
    scored = []
    for d in docs:
        pair = f"{PRE}<Instruct>: Given a question about Samsung Electronics' audit reports, retrieve passages that answer the question.\n<Query>: {q}\n<Document>: {d.page_content}{SUF}"
        x = rr_tok(pair, truncation=True, max_length=1536, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            lg = rr(**x).logits[0, -1]
        scored.append((F.log_softmax(torch.stack([lg[NO], lg[YES]]).float(), 0)[1].exp().item(), d))
    scored.sort(key=lambda s: -s[0])
    final, per_year = [], {}
    for s, d in scored:
        y = d.metadata["year"]
        if YEAR_CAP and per_year.get(y, 0) >= YEAR_CAP: continue
        if THRESHOLD is not None and s < THRESHOLD and final: continue
        final.append((s, d)); per_year[y] = per_year.get(y, 0) + 1
        if len(final) == FINAL: break
    return final

def score(qid, final):
    text = "\n".join(d.page_content for _, d in final)
    hit = [(name, fn(text)) for name, fn in EVIDENCE[qid]]
    return {"x": sum(h for _, h in hit), "n": len(hit), "missed": [n for n, h in hit if not h],
            "years": [d.metadata["year"] for _, d in final], "scores": [round(s, 2) for s, _ in final]}

t0 = time.time()
chunks = make_chunks(parse_all(), *CHUNK)
bm25 = BM25Okapi([tok(c.page_content) for c in chunks])
emb = HuggingFaceEmbeddings(model_name=EMBEDDERS[EMBED], model_kwargs={"device": DEVICE}, encode_kwargs={"normalize_embeddings": True})
db = f"실험/배포본/_tmp_{EXP}.db"
if os.path.exists(db): os.remove(db)   # 이전 DB가 남아 결과가 섞이지 않게 매번 새로 만든다
vdb = Milvus.from_documents(chunks, emb, connection_args={"uri": db}, collection_name="audit",
                            index_params={"index_type": "FLAT", "metric_type": "COSINE"}, drop_old=True, auto_id=True)

per_q = {}
for qid, q in QUERIES.items():
    dense = [d for d, _ in vdb.similarity_search_with_score(q, k=POOL)]
    sc = bm25.get_scores(tok(q))
    sparse = [chunks[i] for i in sorted(range(len(chunks)), key=lambda i: -sc[i])[:POOL]]
    if MODE == "dense": pool = dense
    elif MODE == "sparse": pool = sparse
    else: pool = list({d.metadata["chunk_id"]: d for d in dense[:POOL // 2] + sparse[:POOL // 2]}.values())
    per_q[qid] = score(qid, rerank(q, pool))
    print(EXP, qid, f"{per_q[qid]['x']}/{per_q[qid]['n']}", "놓침:", per_q[qid]["missed"], "연도:", per_q[qid]["years"], flush=True)

total = sum(v["x"] for v in per_q.values())
os.makedirs("실험/결과", exist_ok=True)
json.dump({"exp": EXP, "config": {"CHUNK": CHUNK, "YEAR_CAP": YEAR_CAP, "EMBED": EMBED, "TOKENIZER": TOKENIZER,
           "MODE": MODE, "POOL": POOL, "FINAL": FINAL, "THRESHOLD": THRESHOLD, "device": DEVICE},
           "total": total, "n_chunks": len(chunks), "per_q": per_q, "seconds": round(time.time() - t0)},
          open(f"실험/결과/{EXP}.json", "w"), ensure_ascii=False, indent=1)
print(f"저장: 실험/결과/{EXP}.json  합계 {total}/14  {time.time() - t0:.0f}s")
