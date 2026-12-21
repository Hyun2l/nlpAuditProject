# -*- coding: utf-8 -*-
"""비교 실험. 조원 파이프라인(audit_rag.py)은 수정하지 않고 import 해서 쓴다.

원래 코드에서 바꾼 줄은 `# ◀ 변경` 으로 표시하고, 바꾸기 전 줄 번호를 `audit_rag.py:NNN` 으로 적었다.
원래 cache/ 파일은 읽기만 한다. 실험 결과와 실험용 Milvus DB는 experiments/out/ 에만 쓴다.

실행 (작업 디렉터리는 프로젝트 폴더)
  .venv/bin/python experiments/compare_experiments.py retrieval   # 실험 1, 2 검색
  .venv/bin/python experiments/compare_experiments.py gen27b      # 실험 1, 2 문맥으로 27b 생성
  .venv/bin/python experiments/compare_experiments.py think8b     # 실험 4 (Ollama 27b를 내린 뒤)
  .venv/bin/python experiments/compare_experiments.py report      # 실험 3, 5 + 결과 표
"""

from __future__ import annotations

import json
import math
import re
import sys
import urllib.request
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import audit_rag as ar  # noqa: E402

import numpy as np  # noqa: E402

OUT = ROOT / "experiments" / "out"
OUT.mkdir(parents=True, exist_ok=True)
BACKUP = ROOT / "cache"  # 채택 답(run_output.json)과 그 검색 문맥(generation_job.json)
YEARS = list(range(2016, 2026))
PER_YEAR_K = 8  # 실험 2: 연도마다 Milvus에서 가져올 후보 수
OLLAMA = "http://127.0.0.1:11434"


def save(name: str, data) -> None:
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def section_key(c) -> tuple:
    """(연도, 주석, 소항목). 소항목은 경로의 가장 아래 제목까지 포함한 전체 경로로 둔다."""
    return (c.year, c.note, c.path)


def describe(selected) -> list[dict]:
    seen, rows = set(), []
    for c in sorted(selected, key=lambda c: (c.year, c.order, c.id)):
        k = section_key(c)
        if k in seen:
            continue
        seen.add(k)
        rows.append({"year": c.year, "path": c.path, "windows": sum(1 for x in selected if section_key(x) == k)})
    return rows


# ---------------------------------------------------------------- 실험 1
def keep_one_per_section(selected, ranked) -> list:
    """리랭킹 뒤 같은 (연도, 주석, 소항목)은 리랭커 점수가 가장 높은 창 1개만 남긴다.

    원래 select_chunks(audit_rag.py:493-498)는 expand_related 로 같은 경로의 창을 최대 5개까지
    다시 붙이고, 그때 원본 Chunk(점수 0.0)를 쓰므로 선택 목록에는 리랭커 점수가 남지 않는다.
    그래서 점수는 리랭크된 후보 목록에서 id로 다시 찾는다. 후보에 없던 창은 최하위로 둔다.
    """
    score = {c.id: c.score for c in ranked}
    best: dict[tuple, object] = {}
    for c in selected:
        k = section_key(c)
        cur = best.get(k)
        if cur is None or (score.get(c.id, -1.0), -c.id) > (score.get(cur.id, -1.0), -cur.id):
            best[k] = c
    return [c for c in selected if best[section_key(c)] is c]  # ◀ 변경: 원래 없음 (audit_rag.py:1064 뒤에 추가)


# ---------------------------------------------------------------- 실험 2
def per_year_select(ranked, chunks) -> list:
    """연도별 최상위 섹션 모으기. 질문별 연도 규칙(audit_rag.py:477-487) 대신 쓴다."""
    by_year: dict[int, list] = defaultdict(list)
    for c in ranked:
        by_year[c.year].append(c)
    picked, have = [], set()
    for year in sorted(by_year):
        top = max(by_year[year], key=lambda c: c.score)  # ◀ 변경: 소송·리스 전 연도 / 시장위험 최신 연도 규칙 대신 연도별 1위
        for extra in ar.expand_related(top, chunks):  # 원래와 같은 창 확장(audit_rag.py:494)
            if extra.id not in have:
                have.add(extra.id)
                picked.append(extra)
    return ar.attach_intros(picked, chunks)  # 원래와 같음(audit_rag.py:1064)


def retrieval() -> None:
    sections = ar.load_sections()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ar.EMBED_MODEL)
    tok.model_max_length = int(1e9)
    chunks = ar.chunk_sections(sections, tok)
    del tok
    bm25 = ar.KiwiBM25()
    bm25.fit([c.search_text for c in chunks])
    vectors = ar.embed_chunks(chunks)  # cache/embeddings.npy 를 읽기만 한다(스탬프가 같을 때)
    ar.DB_PATH = OUT / "exp_milvus.db"  # ◀ 변경: 원래 cache/samsung_audit.db 를 지우고 다시 만드는 대신 실험용 DB
    client = ar.build_milvus(chunks, vectors)

    import torch
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(ar.EMBED_MODEL, device="cpu", model_kwargs={"torch_dtype": torch.float16})
    packs = {}
    for qid, query in ar.QUERIES.items():
        qvec = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
        coverage = ar.coverage_lines(query, chunks, bm25)

        # 원래 경로: audit_rag.py:1031-1049 그대로
        dense_ids = ar.dense_search(client, qvec, ar.EACH_K)
        sparse_ids = bm25.diverse_topk(query, chunks, k=24)
        if any(w in query for w in ("환율", "주가", "이자", "시장")):
            latest = max(c.year for c in chunks if c.subkey in ar.COLLAPSE_KEYS)
            for key in ("환율", "이자율", "주가", "서문"):
                for c in chunks:
                    if c.year == latest and c.subkey == key and c.id not in sparse_ids:
                        sparse_ids.append(c.id)
                        break
        fused = ar.rrf_fuse([dense_ids, sparse_ids])
        cands = []
        for doc_id, s in fused[: ar.EACH_K * 2]:
            c = replace(chunks[doc_id])
            c.score = s
            cands.append(c)
        packs[f"base:{qid}"] = {"query": query, "candidates": cands, "coverage": coverage}

        # 실험 2: Milvus year 필터로 연도마다 따로 검색
        cands2 = []
        for year in YEARS:
            hits = client.search(
                collection_name="audit",
                data=[qvec.tolist()],
                limit=PER_YEAR_K,
                filter=f"year == {year}",  # ◀ 변경: 원래 dense_search(audit_rag.py:837)는 필터 없이 전체에서 EACH_K개
                output_fields=["year"],
            )[0]
            for rank, hit in enumerate(hits, 1):
                c = replace(chunks[int(hit["id"])])
                c.dense_rank = rank
                cands2.append(c)
        packs[f"year:{qid}"] = {"query": query, "candidates": cands2, "coverage": coverage}
        print(f"{qid} 후보: 원래 {len(cands)}, 연도별 {len(cands2)}", flush=True)
    del embedder
    try:
        client.close()
    except Exception:
        pass
    ar.free_memory()
    ar.rerank_queries(packs)  # 원래 리랭커 그대로(audit_rag.py:846)

    result = {}
    for qid, query in ar.QUERIES.items():
        base = packs[f"base:{qid}"]
        orig = ar.attach_intros(ar.select_chunks(base["ranked"], chunks), chunks)
        exp1 = keep_one_per_section(orig, base["ranked"])
        exp2 = per_year_select(packs[f"year:{qid}"]["ranked"], chunks)
        yr_top = {}
        for c in packs[f"year:{qid}"]["ranked"]:
            if c.year not in yr_top:
                yr_top[c.year] = {"path": c.path, "score": round(c.score, 4)}
        result[qid] = {"query": query, "coverage": base["coverage"]}
        for name, sel in (("original", orig), ("exp1", exp1), ("exp2", exp2)):
            result[qid][name] = {
                "sections": describe(sel),
                "n_windows": len(sel),
                "retrieval_problems": ar.retrieval_audit(qid, sel),
                "user_text": ar.build_prompt(query, sel, base["coverage"]),
            }
        result[qid]["exp2_year_top"] = yr_top
        o = {(r["year"], r["path"]) for r in result[qid]["original"]["sections"]}
        for name in ("exp1", "exp2"):
            n = {(r["year"], r["path"]) for r in result[qid][name]["sections"]}
            result[qid][name]["same_sections_as_original"] = n == o
            result[qid][name]["only_original"] = sorted(map(list, o - n))
            result[qid][name]["only_here"] = sorted(map(list, n - o))
        print(f"\n=== {qid} ===")
        for name in ("original", "exp1", "exp2"):
            r = result[qid][name]
            print(f"  {name}: 섹션 {len(r['sections'])}, 창 {r['n_windows']}, 문맥 {len(r['user_text'])}자, 검색 점검 {r['retrieval_problems'] or '통과'}")
    save("retrieval.json", result)


def gen27b() -> None:
    """실험 1, 2의 문맥으로 Ollama 27b 생성. retrieval.json 을 읽는다."""
    result = load(OUT / "retrieval.json")
    model = resident_model()
    if not model:
        print("Ollama에 올라간 모델이 없어 생성은 건너뛴다.")
        return
    gens = {}
    for qid in ar.QUERIES:
        gens[qid] = {}
        for name in ("original", "exp1", "exp2"):
            text = result[qid][name]["user_text"]
            if name != "original" and text == result[qid]["original"]["user_text"]:
                gens[qid][name] = {"same_context_as_original": True}
                print(f"{qid} {name}: 원래와 문맥이 같아 생성 생략")
                continue
            if len(text) > MAX_27B_CHARS:
                gens[qid][name] = {"skipped": f"문맥 {len(text)}자. 이 맥(GPU 한도 17.3GiB)에서 27b 프리필이 메모리 부족"}
                print(f"{qid} {name}: 문맥이 길어 27b 생략")
                continue
            warm(model)
            try:
                ans, ppl, ptok, etok = ollama_chat(model, text)
            except Exception as exc:  # 메모리 부족이면 Ollama가 500을 돌려주고 모델을 내린다
                gens[qid][name] = {"error": str(exc)}
                print(f"{qid} {name}: 실패 {exc}")
                continue
            gens[qid][name] = {"model": model, "answer": ans, "ppl": ppl, "prompt_tokens": ptok, "answer_tokens": etok,
                               "context_maybe_cut": bool(ptok and ptok >= 8192 - 900)}
            print(f"{qid} {name}: 프롬프트 {ptok}토큰, 답 {etok}토큰")
            save("generations_27b.json", gens)
    save("generations_27b.json", gens)


MAX_27B_CHARS = 3300  # 원래 Q1 문맥(3,240자)까지만 시도한다


def warm(model: str) -> None:
    req = urllib.request.Request(f"{OLLAMA}/api/generate", data=json.dumps({"model": model, "keep_alive": "3h"}).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=600).read()


def gen8b() -> None:
    """실험 1, 2 문맥(과 같은 조건의 원래 문맥)으로 Qwen3-8B 생각 끔 생성. 원래 answer_with_mlx(audit_rag.py:887) 그대로."""
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    unload_ollama()
    result = load(OUT / "retrieval.json")
    mx.set_cache_limit(256 * 1024**2)
    model, tokenizer = mlx_load(ar.GEN_MLX)
    gens = {}
    for qid in ar.QUERIES:
        gens[qid] = {}
        for name in ("original", "exp1", "exp2"):
            text = result[qid][name]["user_text"]
            if name != "original" and text == result[qid]["original"]["user_text"]:
                gens[qid][name] = {"same_context_as_original": True}
                continue
            try:
                ans, ppl = ar.answer_with_mlx(model, tokenizer, text)
            except Exception as exc:
                gens[qid][name] = {"error": str(exc)}
                print(f"{qid} {name}: 실패 {exc}")
                continue
            gens[qid][name] = {"model": ar.GEN_MLX, "answer": ans, "ppl": ppl}
            print(f"\n## {qid} {name}\n{ans[:400]}")
            save("generations_8b.json", gens)
            mx.clear_cache()
    save("generations_8b.json", gens)


def unload_ollama() -> None:
    try:
        m = resident_model()
        if m:
            req = urllib.request.Request(f"{OLLAMA}/api/generate", data=json.dumps({"model": m, "keep_alive": 0}).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=60).read()
            print(f"Ollama {m} 내림")
    except Exception as exc:
        print("Ollama 내리기 실패:", exc)


def resident_model() -> str | None:
    return ar.resident_ollama_model()


def ollama_chat(model: str, user_text: str):
    """answer_with_ollama(audit_rag.py:1114)와 같은 설정. 프롬프트 토큰 수도 돌려준다."""
    body = {
        "model": model,
        "messages": [{"role": "system", "content": ar.SYSTEM}, {"role": "user", "content": user_text}],
        "stream": False,
        "think": False,
        "logprobs": True,
        "options": {"temperature": 0, "seed": ar.SEED, "num_predict": 900, "repeat_penalty": 1.0},
    }
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        data = json.loads(resp.read().decode())
    lps = [float(x["logprob"]) for x in data.get("logprobs") or []]
    ppl = math.exp(-sum(lps) / len(lps)) if lps else float("inf")
    return data["message"]["content"].strip(), ppl, data.get("prompt_eval_count"), data.get("eval_count")


# ---------------------------------------------------------------- 실험 4
def adopted_user_text(qid: str) -> str:
    """채택 답을 만들 때 넣은 문맥. generate_saved(audit_rag.py:1185-1189)처럼 작성 지침을 메모리에서 붙인다."""
    pack = load(BACKUP / "generation_job.json")[qid]
    text = pack["user_text"]
    notes = ar.answer_notes(pack["query"])
    if "\n\n질문:" in text and notes not in text:
        text = text.replace("\n\n질문:", f"\n\n{notes}\n\n질문:", 1)
    return text


def think8b() -> None:
    import mlx.core as mx
    from mlx_lm import load as mlx_load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    # 27b가 GPU 메모리를 잡고 있으면 8B가 올라가지 않는다. 내린다.
    try:
        m = resident_model()
        if m:
            req = urllib.request.Request(f"{OLLAMA}/api/generate", data=json.dumps({"model": m, "keep_alive": 0}).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=60).read()
            print(f"Ollama {m} 내림")
    except Exception as exc:
        print("Ollama 내리기 실패:", exc)

    mx.set_cache_limit(256 * 1024**2)
    model, tokenizer = mlx_load(ar.GEN_MLX)
    user_text = adopted_user_text("Q1")
    messages = [{"role": "system", "content": ar.SYSTEM}, {"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=True,  # ◀ 변경: audit_rag.py:881 enable_thinking=False
    )
    runs = {}
    settings = {
        "greedy": dict(temp=0.0),  # 원래와 같은 그리디(audit_rag.py:900)
        "sampling": dict(temp=0.6, top_p=0.95, top_k=20),  # Qwen3 생각 모드 권장값
    }
    for name, kw in settings.items():
        mx.random.seed(ar.SEED)
        sampler = make_sampler(**kw)
        pieces, nlls, in_answer = [], [], False
        n = 0
        for resp in stream_generate(model, tokenizer, prompt, max_tokens=6000,  # ◀ 변경: audit_rag.py:905 max_tokens=900 (생각 토큰 몫)
                                    sampler=sampler, prefill_step_size=128):
            if resp.text:
                pieces.append(resp.text)
            if resp.finish_reason == "stop":
                break
            n += 1
            if in_answer:
                nlls.append(-float(resp.logprobs[int(resp.token)]))
            if not in_answer and "</think>" in "".join(pieces[-4:]):
                in_answer = True
            if n % 500 == 0:
                print(f"  {name} ... {n}토큰", flush=True)
        # ◀ 변경: 원래의 반복 감지 중단(audit_rag.py:924-925)은 생각 문단에서 오작동하므로 쓰지 않는다.
        full = "".join(pieces)
        thinking, _, answer = full.partition("</think>")
        answer = answer.strip()
        ppl = float(math.exp(sum(nlls) / len(nlls))) if nlls else float("inf")
        fails = ar.fact_check("Q1", answer)
        end_is_hearing = bool(re.search(r"1월 11일까지|1월 11일.{0,20}(종결|합의로|끝)", answer))
        runs[name] = {
            "settings": kw, "total_tokens": n, "finished": bool(answer) and "</think>" in full,
            "thinking": thinking.replace("<think>", "").strip(), "answer": answer, "ppl_answer": ppl,
            "fact_fails": fails, "uses_jan11_as_end": end_is_hearing,
        }
        print(f"\n### {name}: 총 {n}토큰, 1월 11일 종료일 사용={end_is_hearing}, 사실 점검={fails or '통과'}\n{answer[:600]}")
        save("think8b_q1.json", runs)
        mx.clear_cache()
    save("think8b_q1.json", runs)


# ---------------------------------------------------------------- 실험 3
NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+|\d+")


def numbers_in(text: str) -> list[str]:
    """쉼표 포함 정수. 소수(1.10)는 정수 부분만 떼어 오지 않도록 앞뒤가 소수점인 것은 뺀다."""
    out = []
    for m in NUM_RE.finditer(text):
        s, e = m.span()
        if (s > 0 and text[s - 1] == ".") or (e < len(text) - 1 and text[e] == "." and text[e + 1].isdigit()):
            continue
        out.append(m.group())
    return out


def number_grounding(answer: str, context: str) -> dict:
    """답에 나온 숫자가 생성에 넣은 근거 문서 안에 숫자 토큰으로 그대로 있는지."""
    ctx = set(numbers_in(context))
    found, missing = [], []
    for num in dict.fromkeys(numbers_in(answer)):  # 순서 유지, 중복 제거
        (found if num in ctx else missing).append(num)
    return {"근거 있음": found, "근거 없음": missing}


# ---------------------------------------------------------------- 실험 5
# 모범답안 작성 메모 기준: 해당 섹션 밖 내용과 부재 연도는 빠져도 감점하지 않는다.
REQUIRED = {  # 원래 grade_saved(audit_rag.py:1210-1223)의 '질문이 요구하는' 목록과 같다
    "Q1": ["2012년 8월 24일", "합의", "종결", "2016년 12월 6일", "2017년 11월 6일", "미국 외", "2014년 8월", "예측할 수 없"],
    "Q2": ["2017", "2018", "2019", "148,509", "43,627", "157,141", "130,689", "162,392"],
    "Q3": ["지역금융센터", "영국", "브라질", "러시아", "선물환", "투기", "171,804", "28,000", "41,300", "5%", "1%"],
}
EXEMPT = {  # ◀ 변경: 원래 extra_in_gold(audit_rag.py:1224-1228)는 '답지에만 있음'으로 표시만 했다
    "Q1": [],
    "Q2": ["1116", "105,403", "2016년", "2020년"],  # 1116은 회계정책 주석(섹션 밖), 2016·2020은 부재 연도,
    # 105,403(미래 최소리스료)은 질문이 묻지 않는 항목. 원래 extra_in_gold(audit_rag.py:1226)와 같은 분류
    "Q3": ["2023년", "21,281"],  # 2023년부터라는 문장은 2025년 섹션 밖의 연도 비교, 21,281(EUR)은 GOLD에만 있는 항목
}
EXEMPT_FACT_FAILS = {"공시가 없는 연도 언급 없음"}  # ◀ 변경: fact_check(audit_rag.py:670-671)의 부재 연도 감점 면제
GOLD_DROP = {  # ◀ 변경: BLEU 답지에서 섹션 밖·부재 연도 문장을 뺀다(audit_rag.py:635-650 GOLD)
    "Q2": ["2016년과 2020년 이후에는 없습니다.",
           "같은 해 회계정책은 기준서 제1116호를 적용해 종전 운용리스를 사용권자산으로 인식한다고 적습니다."],
    "Q3": ["선물환과 지역금융센터 문장은 2023년 보고서부터 있습니다."],
}


def regrade(qid: str, answer: str, bm25) -> dict:
    gold = ar.GOLD[qid]
    for sent in GOLD_DROP.get(qid, []):
        gold = gold.replace(sent, "")
    missing = [x for x in REQUIRED[qid] if x not in answer]
    fails = [f for f in ar.fact_check(qid, answer) if f not in EXEMPT_FACT_FAILS]
    fails = [f for f in fails if not any(f == f"누락: {x}" for x in REQUIRED[qid])]  # 누락은 위 목록과 중복
    return {
        "required_hit": f"{len(REQUIRED[qid]) - len(missing)}/{len(REQUIRED[qid])}",
        "missing_required": missing,
        "exempt_missing": [x for x in EXEMPT[qid] if x not in answer],
        "other_fact_fails": fails,
        "bleu_original_gold": round(ar.kiwi_bleu(answer, ar.GOLD[qid], bm25)["bleu"], 4),
        "bleu_trimmed_gold": round(ar.kiwi_bleu(answer, gold, bm25)["bleu"], 4),
    }


def report() -> None:
    bm25 = ar.KiwiBM25()
    answers: dict[str, dict] = defaultdict(dict)  # qid -> 이름 -> (답, 문맥)
    adopted = load(BACKUP / "run_output.json")
    for qid, p in adopted.items():
        answers[qid]["채택 답(27b)"] = (p["answer"], adopted_user_text(qid))
    new = ROOT / "cache" / "run_output.json"
    if new.exists() and load(new) != adopted:
        job = load(ROOT / "cache" / "generation_job.json")
        for qid, p in load(new).items():
            text = job[qid]["user_text"]
            notes = ar.answer_notes(job[qid]["query"])
            if notes not in text:
                text = text.replace("\n\n질문:", f"\n\n{notes}\n\n질문:", 1)
            answers[qid][f"이번 전체 실행({p.get('model')})"] = (p["answer"], text)
    old8 = ROOT / "cache" / "run_output_8b.json"
    if old8.exists():
        for qid, p in load(old8).items():
            answers[qid]["기존 8B(생각 끔)"] = (p["answer"], adopted_user_text(qid))
    names = {"original": "재현(원래 문맥)", "exp1": "실험1 섹션당 1창", "exp2": "실험2 연도별 검색"}
    for size in ("27b", "8b"):
        path = OUT / f"generations_{size}.json"
        if (OUT / "retrieval.json").exists() and path.exists():
            ret, gens = load(OUT / "retrieval.json"), load(path)
            for qid, g in gens.items():
                for name, v in g.items():
                    if "answer" in v:
                        answers[qid][f"{names[name]} {size}"] = (v["answer"], ret[qid][name]["user_text"])
    if (OUT / "think8b_q1.json").exists():
        for name, v in load(OUT / "think8b_q1.json").items():
            if v.get("answer"):
                answers["Q1"][f"실험4 8B 생각 켬({name})"] = (v["answer"], adopted_user_text("Q1"))

    out = {}
    for qid in ar.QUERIES:
        out[qid] = {}
        for name, (ans, ctx) in answers[qid].items():
            out[qid][name] = {"numbers": number_grounding(ans, ctx + "\n" + ar.SYSTEM), "regrade": regrade(qid, ans, bm25)}
    save("report.json", out)
    for qid, rows in out.items():
        print(f"\n===== {qid} =====")
        for name, r in rows.items():
            g, n = r["regrade"], r["numbers"]
            print(f"[{name}] 필수 {g['required_hit']} 누락 {g['missing_required']} 면제누락 {g['exempt_missing']} "
                  f"기타 {g['other_fact_fails']} BLEU {g['bleu_original_gold']}→{g['bleu_trimmed_gold']}")
            print(f"   숫자 근거 있음 {n['근거 있음']}")
            print(f"   숫자 근거 없음 {n['근거 없음']}")


if __name__ == "__main__":
    {"retrieval": retrieval, "gen27b": gen27b, "gen8b": gen8b, "think8b": think8b, "report": report}[sys.argv[1]]()
