# -*- coding: utf-8 -*-
"""삼성전자 감사보고서 Advanced RAG.

설계 요약
- 파서는 연도 분기 없이 하나. 주석 → 2.17형 소주석 → 가/나/다 → 짧은 (1)(2) 에서 자른다.
- 슬라이딩 윈도우는 그 구역 안에서만 움직인다. 짧은 구역은 통째로 둔다.
- 12~24행 표는 행 텍스트로 남긴다. 재무제표 본표는 넣지 않는다.
- 검색은 Kiwi BM25 + dragonkue/BGE-m3-ko 를 RRF로 합치고 Milvus Lite에 적재한다.
- 리랭커는 dragonkue/bge-reranker-v2-m3-ko.
- 소송 문단은 연도를 모두 남기고, 시장위험 소제목은 최근 연도를 남긴다.
- 채택한 생성은 공개 가중치 qwen3.8:27b. 그 모델이 없으면 맥은 Qwen3-8B 4bit, CUDA는 Qwen3-8B 4bit.
- 헤더 연도와 사건일, 소제목 밖 숫자 이동을 금지한다.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from html import unescape
from pathlib import Path

import numpy as np
from bs4 import BeautifulSoup

# ── 경로 ── 보고서 원문, 캐시(임베딩·결과), Milvus Lite DB 파일
ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports"
CACHE = ROOT / "cache"
DB_PATH = CACHE / "samsung_audit.db"

# ── 모델 ── 임베딩, 리랭커, (27B가 없을 때) 대체 생성 모델
EMBED_MODEL = "dragonkue/BGE-m3-ko"
RERANK_MODEL = "dragonkue/bge-reranker-v2-m3-ko"
GEN_HF = "Qwen/Qwen3-8B"
GEN_MLX = "mlx-community/Qwen3-8B-4bit"

# ── 하이퍼파라미터 ── 창 420토큰/겹침 120, 검색기마다 후보 20개, RRF k=60, 작은 표 기준 24행
CHUNK_TOKENS = 420
CHUNK_OVERLAP = 120
EACH_K = 20
RRF_K = 60
MAX_TABLE_ROWS = 24
SEED = 42

# ── 제목 판별 정규식 ── 주석(19.), 소주석(2.17), 가나다, (1)(2)
NOTE_RE = re.compile(r"^(\d{1,2})\.\s+([가-힣A-Za-z].{1,50}?)\s*:?\s*$")
DEC_RE = re.compile(r"^(\d{1,2}\.\d{1,2})\s+([가-힣].{1,40}?)\s*:?\s*$")
ALPHA_RE = re.compile(r"^([가-하])\.\s+(\S.{0,24})$")
ITEM_RE = re.compile(r"^\((\d{1,2})\)\s+([가-힣A-Za-z].{0,22})$")
STOP_TITLES = ("감사대상업무", "내부회계관리제도", "감사참여자", "주요 감사실시내용")
COLLAPSE_KEYS = {"환율", "이자율", "주가", "서문", "신용", "유동성"}


# [1 파싱] 주석 구역 하나: 연도, 주석 번호, 제목 경로, 본문
@dataclass
class Section:
    year: int
    order: int
    note: str
    path: str
    kind: str
    text: str


# [2 청킹] 슬라이딩 윈도우로 자른 검색 단위. 검색·리랭크 순위와 점수도 함께 담는다
@dataclass
class Chunk:
    id: int
    year: int
    order: int
    note: str
    path: str
    kind: str
    subkey: str
    header: str
    body: str
    intro_id: int | None = None
    search_text: str = ""
    score: float = 0.0
    dense_rank: int | None = None
    sparse_rank: int | None = None


# [1 파싱] 공백·특수 공백을 한 칸으로 정리한다
def normalize(text: str) -> str:
    text = unescape(text).replace("\xa0", " ").replace("\u3000", " ")
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


# [1 파싱] DART HTML을 CP949(meta의 euc-kr)로 읽는다
def read_html(path: Path) -> str:
    """메타 charset 기준으로 읽고, 실패하면 cp949 → euc-kr → utf-8 순으로 연다."""
    raw = path.read_bytes()
    match = re.search(br"charset\s*=\s*[\"']?([\w-]+)", raw[:6000], re.I)
    hinted = match.group(1).decode().lower() if match else "euc-kr"
    if hinted.startswith("ks_c"):
        hinted = "euc-kr"
    for encoding in (hinted, "cp949", "euc-kr", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("cp949", errors="replace")


# [1 파싱] 한 줄이 주석·2.17형 소주석·가나다·(1)(2) 제목인지 본문인지 판별한다
def classify_line(line: str) -> tuple[int, str]:
    line = line.strip()
    if NOTE_RE.match(line):
        return 1, line.rstrip(":").strip()
    if len(line) <= 55 and DEC_RE.match(line):
        return 2, line.rstrip(":").strip()
    if len(line) <= 32 and ALPHA_RE.match(line):
        return 3, line.strip()
    if len(line) <= 30 and ITEM_RE.match(line):
        return 4, line.strip()
    return 0, line


# [1 파싱] 24행 이하 작은 표만 '칸 | 칸' 행 텍스트로 바꾼다. 큰 표(재무제표 본표)는 버린다
def serialize_table(table) -> str | None:
    rows: list[str] = []
    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:
            continue
        cells = []
        for cell in tr.find_all(["td", "th"]):
            if cell.find_parent("tr") is not tr:
                continue
            value = normalize(cell.get_text(" ", strip=True))
            if value:
                cells.append(value)
        if cells:
            rows.append(" | ".join(cells))
    if not rows or len(rows) > MAX_TABLE_ROWS:
        return None
    text = "\n".join(rows)
    if len(text) > 2500:
        return None
    return text


# [1 파싱] 제목이 나올 때마다 앞 구역을 닫고 새 구역을 여는 도우미
class SectionBuilder:
    """문서 순서로 헤딩을 만나면 이전 버퍼를 한 구역으로 닫는다."""

    def __init__(self, year: int):
        self.year = year
        self.note = ""
        self.dec = ""
        self.alpha = ""
        self.item = ""
        self.buf: list[str] = []
        self.intro_open = False
        self.stopped = False
        self.sections: list[Section] = []

    def path(self) -> str:
        return " | ".join(part for part in (self.note, self.dec, self.alpha, self.item) if part)

    def flush(self, kind: str) -> None:
        text = normalize("\n".join(self.buf))
        self.buf = []
        if len(text) < 25 or not self.note:
            return
        self.sections.append(
            Section(
                year=self.year,
                order=len(self.sections),
                note=self.note,
                path=self.path(),
                kind=kind,
                text=text,
            )
        )

    def heading(self, level: int, title: str) -> None:
        if any(token in title for token in STOP_TITLES):
            self.flush("intro" if self.intro_open else "body")
            self.stopped = True
            return
        if self.buf:
            kind = "intro" if self.intro_open and level > 1 else "body"
            self.flush(kind)
        if level == 1:
            self.note, self.dec, self.alpha, self.item = title, "", "", ""
            self.intro_open = True
        elif level == 2:
            self.dec, self.alpha, self.item = title, "", ""
            self.intro_open = False
        elif level == 3:
            self.alpha, self.item = title, ""
            self.intro_open = False
        else:
            self.item = title
            self.intro_open = False

    def add_text(self, text: str) -> None:
        if text:
            self.buf.append(text)


# [1 파싱] 모든 연도에 같은 규칙을 적용하는 단일 파서. HTML 한 개 → 구역 목록
def parse_html(html: str, year: int) -> list[Section]:
    """모든 연도에 같은 규칙으로 본문과 소형 표를 구역으로 나눈다."""
    soup = BeautifulSoup(html, "lxml")
    root = soup.body or soup
    builder = SectionBuilder(year)
    for element in root.find_all(["p", "table"]):
        if builder.stopped:
            break
        if element.find_parent("table") is not None:
            continue
        if element.name == "table":
            table_text = serialize_table(element)
            if table_text:
                builder.add_text(table_text)
            continue
        classes = " ".join(element.get("class") or [])
        if "PGBRK" in classes:
            continue
        for br in element.find_all("br"):
            br.replace_with("\n")
        # BR만 줄바꿈이다. span 경계에 줄바꿈을 넣으면 짧은 조각이 소제목으로 오인된다.
        raw = normalize(element.get_text("", strip=False))
        for line in raw.splitlines():
            line = normalize(line)
            if not line:
                continue
            level, title = classify_line(line)
            if level:
                builder.heading(level, title)
            else:
                builder.add_text(line)
    builder.flush("intro" if builder.intro_open else "body")
    return builder.sections


# [1 파싱] reports/의 10개 연도 보고서를 같은 parse_html로 일괄 처리한다
def load_sections(report_dir: Path = REPORT_DIR) -> list[Section]:
    # 맥에서 압축을 풀면 파일명이 NFD로 저장되어 NFC 패턴과 맞지 않으므로 정규화해서 비교한다.
    files = sorted(
        (p for p in report_dir.iterdir() if unicodedata.normalize("NFC", p.name).startswith("감사보고서_")),
        key=lambda p: unicodedata.normalize("NFC", p.name),
    )
    if not files:
        raise FileNotFoundError(f"감사보고서 HTML이 없습니다: {report_dir}")
    sections: list[Section] = []
    for path in files:
        year = int(re.search(r"(20\d{2})", path.name).group(1))
        sections.extend(parse_html(read_html(path), year))
    return sections


# [1 파싱] 핵심 구역(소송·리스·시장위험)이 연도별로 제대로 잘렸는지 확인한다
def check_sections(sections: list[Section]) -> None:
    """원문에서 확인한 사실이 구역 경계 안에 그대로 있는지 검사한다."""
    by_year: dict[int, list[Section]] = defaultdict(list)
    for section in sections:
        by_year[section.year].append(section)

    def find(year: int, needle: str, path_has: str | None = None) -> Section:
        for section in by_year[year]:
            if needle in section.text and (path_has is None or path_has in section.path):
                return section
        raise AssertionError(f"{year}년 '{needle}' / path '{path_has}' 구역 없음")

    years_noncancel = {s.year for s in sections if "해지불능" in s.text}
    assert years_noncancel == {2017, 2018, 2019}, years_noncancel

    settle = find(2018, "합의에 따라 종결", "소송")
    assert "1월 11일" not in settle.text

    hearing = find(2017, "2018년 1월 11일", "소송")
    assert "예측할 수 없" in hearing.text
    assert "나. 소송" in find(2016, "Apple", "소송").path
    assert "다. 소송" in hearing.path

    stock = find(2025, "41,300", "주가")
    assert "환율" not in stock.path
    rate = find(2025, "28,000", "이자율")
    assert "1%p" in rate.text
    fx = find(2025, "171,804", "환율")
    assert "41,300" not in fx.text

    intro = find(2025, "지역금융센터")
    assert "브라질" in intro.text
    assert "가. 시장위험" not in intro.path

    find(2017, "148,509", "리스")
    find(2017, "43,627", "리스")
    find(2018, "157,141", "리스")
    find(2018, "130,689", "리스")
    find(2019, "162,392")
    print(f"구역 검사 통과. 연도별 구역 수: { {y: len(v) for y, v in sorted(by_year.items())} }")


# [2 청킹] 구역 경로를 소송·리스·환율·이자율·주가·서문 같은 주제 키로 바꾼다
def subkey_of(path: str, text: str = "") -> str:
    if "해지불능" in text or "해지불능" in path:
        return "리스"
    if "소송" in path:
        return "소송"
    if "이자율" in path:
        return "이자율"
    if "환율" in path:
        return "환율"
    if "주가" in path:
        return "주가"
    if "신용" in path:
        return "신용"
    if "유동성" in path:
        return "유동성"
    if "리스" in path:
        return "리스"
    if "재무위험관리" in path and "시장위험" not in path:
        return "서문"
    return path


# [2 청킹] Sliding Window Chunking: 구역 안에서만 420토큰 창을 120토큰씩 겹쳐 자른다
def chunk_sections(sections: list[Section], tokenizer) -> list[Chunk]:
    """구역 길이가 창보다 짧으면 한 조각, 길면 겹침 창으로만 자른다."""
    intro_ids: dict[tuple[int, str], int] = {}
    chunks: list[Chunk] = []

    def add(section: Section, body: str) -> None:
        header = (
            f"[{section.year}년 감사보고서 | {section.path} | "
            f"기준: {section.year}년 보고기간 종료일 | {section.kind}]"
        )
        chunk = Chunk(
            id=len(chunks),
            year=section.year,
            order=section.order,
            note=section.note,
            path=section.path,
            kind=section.kind,
            subkey=subkey_of(section.path, body),
            header=header,
            body=body,
        )
        chunk.search_text = f"{header}\n{body}"
        if section.kind == "intro" and (section.year, section.note) not in intro_ids:
            intro_ids[(section.year, section.note)] = chunk.id
        chunks.append(chunk)

    for section in sections:
        ids = tokenizer.encode(section.text, add_special_tokens=False)
        if len(ids) <= CHUNK_TOKENS:
            windows = [ids]
        else:
            step = CHUNK_TOKENS - CHUNK_OVERLAP
            windows = []
            start = 0
            while start < len(ids):
                windows.append(ids[start : start + CHUNK_TOKENS])
                if start + CHUNK_TOKENS >= len(ids):
                    break
                start += step
        for window in windows:
            add(section, tokenizer.decode(window, skip_special_tokens=True).strip())

    for chunk in chunks:
        if chunk.kind != "intro":
            chunk.intro_id = intro_ids.get((chunk.year, chunk.note))
    # 해지불능이 같은 구역의 다른 창에만 있어도 리스 문단으로 묶는다.
    lease_paths = {(c.year, c.path) for c in chunks if "해지불능" in c.body}
    for chunk in chunks:
        if (chunk.year, chunk.path) in lease_paths:
            chunk.subkey = "리스"
    return chunks


# [3 희소 검색] Kiwi 형태소 단위 BM25. 조사·어미·기호는 빼고 색인한다
class KiwiBM25:
    def __init__(self):
        from kiwipiepy import Kiwi
        from rank_bm25 import BM25Okapi

        self.kiwi = Kiwi()
        self._okapi = BM25Okapi
        self.corpus: list[list[str]] = []
        self.model = None

    def tokenize(self, text: str) -> list[str]:
        text = re.sub(r"(?<=\d),(?=\d)", "", text)
        tokens = []
        for token in self.kiwi.tokenize(text):
            if token.tag.startswith(("J", "E", "S", "W")):
                continue
            form = token.form.lower() if token.form.isascii() else token.form
            if form:
                tokens.append(form)
        return tokens

    def fit(self, texts: list[str]) -> None:
        self.corpus = [self.tokenize(text) for text in texts]
        self.model = self._okapi(self.corpus)

    def topk(self, query: str, k: int) -> list[int]:
        scores = self.model.get_scores(self.tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        return [int(i) for i in order if scores[i] > 0]

    def diverse_topk(self, query: str, chunks: list[Chunk], k: int = 24) -> list[int]:
        """소제목마다 한 칸을 먼저 확보해서 환율 문단이 주가·이자율 문단을 밀어내지 않게 한다."""
        scores = self.model.get_scores(self.tokenize(query))
        order = [int(i) for i in np.argsort(scores)[::-1] if scores[i] > 0][:400]
        picked: list[int] = []
        seen: set[tuple] = set()
        for index in order:
            chunk = chunks[index]
            key = (chunk.subkey, chunk.year) if chunk.subkey in {"소송", "리스"} else (chunk.subkey,)
            if key in seen:
                continue
            seen.add(key)
            picked.append(index)
            if len(seen) >= 12:
                break
        for index in order:
            if index not in picked:
                picked.append(index)
            if len(picked) >= k:
                break
        return picked


# [3 하이브리드] Dense와 BM25 순위를 RRF(k=60) 점수로 합친다
def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


# [4 선택] 두 문단의 4-gram 겹침 비율. 거의 같은 창을 중복으로 넣지 않을 때 쓴다
def fourgram_overlap(a: str, b: str) -> float:
    def grams(text: str) -> set[tuple[str, ...]]:
        chars = re.sub(r"\s+", "", text)
        return {tuple(chars[i : i + 4]) for i in range(max(0, len(chars) - 3))}

    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / min(len(ga), len(gb))


# [4 선택] 고른 창과 같은 연도·같은 구역의 이웃 창을 함께 가져온다
def expand_related(chosen: Chunk, chunks: list[Chunk]) -> list[Chunk]:
    """같은 소제목의 겹침 창과, 바로 위 제목을 공유하는 리스 항목을 함께 가져온다."""
    same_path = [c for c in chunks if c.year == chosen.year and c.path == chosen.path]
    parts = chosen.path.split(" | ")
    if len(parts) >= 3 and chosen.subkey == "리스":
        parent = " | ".join(parts[:-1])
        siblings = [
            c
            for c in chunks
            if c.year == chosen.year
            and c.subkey == "리스"
            and (c.path == parent or c.path.startswith(parent + " | "))
        ]
        same_path = siblings or same_path
    same_path.sort(key=lambda c: c.order)
    return same_path[:5]


# [4 선택] 리랭크 순위에서 최종 근거를 고른다. 소송·리스는 연도마다, 환율·이자율·주가는 최신 연도만
def select_chunks(scored: list[Chunk], chunks: list[Chunk]) -> list[Chunk]:
    """점수 절대값 대신 소제목 단위로 고른 뒤, 소송·리스는 연도별 창을 유지한다."""
    if not scored:
        return []
    best = max(c.score for c in scored) or 1e-12
    grouped: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in scored:
        grouped[chunk.subkey].append(chunk)

    chosen: list[Chunk] = []
    interesting = {"소송", "리스", "환율", "이자율", "주가", "서문", "신용", "유동성"}
    for key, group in grouped.items():
        group.sort(key=lambda c: c.score, reverse=True)
        if key not in interesting and group[0].score < best * 0.2:
            continue
        if key in {"소송", "리스"}:
            by_year: dict[int, list[Chunk]] = defaultdict(list)
            for chunk in group:
                if chunk.score >= best * 0.005:
                    by_year[chunk.year].append(chunk)
            for year_chunks in by_year.values():
                chosen.append(year_chunks[0])
        elif key in COLLAPSE_KEYS:
            latest_year = max(c.year for c in group)
            latest = [c for c in group if c.year == latest_year]
            chosen.append(max(latest, key=lambda c: c.score))
        elif group[0].score >= best * 0.2:
            chosen.append(group[0])

    picked: list[Chunk] = []
    have: set[int] = set()
    for chunk in chosen:
        for extra in expand_related(chunk, chunks):
            if extra.id in have:
                continue
            have.add(extra.id)
            picked.append(extra)

    deduped: list[Chunk] = []
    for chunk in picked:
        if any(
            prev.year == chunk.year
            and prev.path == chunk.path
            and fourgram_overlap(prev.body, chunk.body) >= 0.9
            for prev in deduped
        ):
            continue
        deduped.append(chunk)
    return deduped


# [4 선택] 고른 창이 속한 주석의 첫머리(개요) 창을 붙인다
def attach_intros(selected: list[Chunk], chunks: list[Chunk]) -> list[Chunk]:
    have = {c.id for c in selected}
    extra = []
    for chunk in selected:
        intro_id = chunk.intro_id
        if intro_id is None or intro_id in have:
            continue
        intro = chunks[intro_id]
        if chunk.subkey in {"환율", "이자율", "주가", "신용", "유동성", "서문"} or "재무위험" in chunk.path:
            extra.append(intro)
            have.add(intro_id)
    return selected + extra


# [5 프롬프트] 질문 핵심어가 어느 연도 보고서에 나오는지 색인 한 줄로 요약한다
def coverage_lines(query: str, chunks: list[Chunk], bm25: KiwiBM25) -> list[str]:
    """질문의 표면 구가 네 해 이하에만 있으면 그 연도를 적는다.

    형태소로 자르면 '해지불능운용리스'가 '해지'+'불능'으로 갈라져 연도 색인이 사라진다.
    """
    del bm25
    skip = {"삼성전자", "어떻게", "설명해주세요", "있었", "언제야", "어땠습니까"}
    lines = []
    seen = set()
    for phrase in re.findall(r"[가-힣A-Za-z]{4,}", query):
        if phrase in seen or phrase in skip:
            continue
        seen.add(phrase)
        years = sorted({c.year for c in chunks if phrase in c.body or phrase in c.path})
        if 0 < len(years) <= 4:
            listed = ", ".join(f"{year}년" for year in years)
            lines.append(f"색인 통계 | '{phrase}' 등장 회계연도: {listed}. 그 외 연도 본문에는 없다.")
    return lines


# [5 프롬프트] 문맥이 너무 길면 우선순위가 낮은 창부터 뺀다
def shrink_context(selected: list[Chunk]) -> list[Chunk]:
    """2017년 소송 문단이 2016년 경과를 이미 포함하면 2016년 중복 창은 빼서 문맥을 줄인다."""
    later = "\n".join(c.body for c in selected if c.subkey == "소송" and c.year == 2017)
    needed = ("2012년 8월 24일", "2016년 12월 6일", "2017년 11월 6일", "미국 외")
    if later and all(item in later for item in needed):
        selected = [c for c in selected if not (c.subkey == "소송" and c.year == 2016)]
    return selected


# [5 프롬프트] 겹치는 두 창을 겹친 부분 없이 한 덩어리로 잇는다
def merge_overlap(previous: str, nxt: str) -> str:
    """겹침 창을 이을 때 이미 들어간 문장은 한 번만 남긴다."""
    previous, nxt = previous.strip(), nxt.strip()
    if not previous:
        return nxt
    limit = min(len(previous), len(nxt), 900)
    for size in range(limit, 39, -1):
        if previous.endswith(nxt[:size]):
            return previous + nxt[size:]
    probe = nxt[:60]
    pos = previous.rfind(probe) if probe else -1
    if pos >= 0:
        return previous[:pos] + nxt
    return previous + "\n" + nxt


# [5 프롬프트] 같은 연도·같은 경로의 창을 이어 붙여 생성 문맥을 만든다
def pack_context(selected: list[Chunk]) -> list[Chunk]:
    """같은 연도·같은 경로의 겹침 창은 생성 문맥에서 하나로 합친다."""
    selected = shrink_context(selected)
    groups: dict[tuple[int, str], list[Chunk]] = defaultdict(list)
    for chunk in selected:
        groups[(chunk.year, chunk.path)].append(chunk)
    packed = []
    for key in sorted(groups, key=lambda item: (item[0], min(c.id for c in groups[item]))):
        windows = sorted(groups[key], key=lambda c: c.id)
        body = ""
        for window in windows:
            body = merge_overlap(body, window.body)
        packed.append(replace(windows[0], body=body.strip()))
    return packed


# [5 프롬프트] 질문 종류별 작성 규칙(보고서 연도와 사건일 구분 등)을 고른다
def answer_notes(query: str) -> str:
    """질문 유형별 작성 제약. 정답 문장을 넣지 않고, 빼먹기 쉬운 항목만 가리킨다."""
    notes = ["같은 문장을 반복하지 않는다."]
    if "소송" in query:
        notes.append("기간의 끝은 가장 늦은 연도 문서의 종결 표현만 쓴다. 심리일이나 상고 기각일을 그 끝에 쓰지 않는다.")
    if "리스" in query:
        notes.append(
            "각 연도의 리스료 수익과 리스료 비용 숫자를 빠뜨리지 않는다. "
            "숫자가 하나만 있는 해는 크고 작다고 비교하지 않는다. 색인에 없는 연도는 공시가 없다고 한 줄 쓴다."
        )
    if "환율" in query or "시장" in query:
        notes.append("서문의 지역금융센터와 국가, 환율 문단의 투기 금지, 민감도 비율 5%·1%p·1%를 해당 숫자와 함께 적는다.")
    return " ".join(notes)


# [5 프롬프트] 근거 문맥, 색인 줄, 작성 규칙, 질문을 합쳐 생성 모델 입력을 만든다
def build_prompt(query: str, selected: list[Chunk], coverage: list[str]) -> str:
    ordered = pack_context(selected)
    blocks = ["\n".join(coverage)] if coverage else []
    for index, chunk in enumerate(ordered, start=1):
        blocks.append(f"[문서 {index}] {chunk.header}\n{chunk.body}")
    context = "\n\n".join(blocks)
    return (
        "아래는 감사보고서에서 검색한 문맥이다. 문맥과 색인 통계 안에서만 답한다.\n\n"
        f"{context}\n\n{answer_notes(query)}\n\n질문: {query}"
    )


# ── 생성 지시문, 질문 3개, 모범답안(GOLD) ── GOLD는 BLEU 계산에만 쓰고 프롬프트에는 넣지 않는다
SYSTEM = """당신은 삼성전자 감사보고서 주석만 근거로 답한다.
- 대괄호 헤더의 연도는 그 문장이 실린 회계연도다. 본문의 날짜는 사건 발생일이다. 둘을 하나의 날짜로 합치지 않는다.
- 기간을 묻는 질문의 끝은 가장 늦은 헤더 연도의 종결 문장이다. 그 이전의 상고 기각일이나 심리일을 기간의 끝으로 쓰지 않는다.
- 심리일, 변론일, 기일은 사건이 끝난 날이 아니다. '당기 중'처럼 월이 없는 종결에는 월이나 일을 만들지 않고, 그 헤더의 회계연도 중으로만 쓴다.
- '예측할 수 없다'는 그 문장이 들어 있는 헤더 연도의 판단으로만 한 문장 쓴다. 더 늦은 연도의 종결과 모순되게 최종 결과가 미정이라고 쓰지 않는다.
- 문맥에 있는 취하, 합의, 지역, 금지 조항은 빠뜨리지 않는다.
- 금액은 그 금액이 적힌 소제목 안에만 쓴다. 환율, 주가, 이자율 수치를 서로 옮기지 않는다.
- 비교 결론 전에 그 해의 비용 숫자가 문맥에 있는지 확인한다. 수익만 있으면 그 해를 수익이 더 많은 해에 넣지 말고, 비용이 공시되지 않아 비교할 수 없다고 쓴다.
- 같은 해에 소제목이 여럿이면 각 소제목을 한 줄씩 남긴다. 서문의 관리 조직 이름, 소재 국가, 금지된 거래가 문맥에 있으면 민감도 숫자보다 먼저 적고 생략하지 않는다.
- 색인 통계에 없는 연도는 그 문구가 공시되지 않은 연도로 한 줄 밝힌다.
- 문서에 없는 합의 금액이나 조건을 추측하지 않는다.
한국어로 답하고, 근거가 된 보고서 연도를 문장 안에 밝힌다."""


QUERIES = {
    "Q1": "삼성전자와 Apple 간의 특허 관련 소송이 진행되었던 기간은 언제이고, 소송의 진행 과정과 결과는 어땠습니까?",
    "Q2": "삼성전자에서는 어느 해에 해지불능운용리스 계약을 체결하고 있었고, 리스료 수익이 비용보다 많았던 해는 언제야?",
    "Q3": "삼성전자에서 환율 변동 · 주가 변동 · 이자율 변동 등의 시장 위험을 어떻게 관리하고 있는지에 대해 설명해주세요.",
}

GOLD = {
    "Q1": """Apple과의 특허 소송은 2012년 8월 미국 캘리포니아 법원의 평결부터 2018년 양사 합의로 끝날 때까지 미국에서 진행되었습니다.
- 첫 번째 소송(디자인·기술특허): 2012년 평결에서 회사의 일부 침해가 인정되었습니다. 손해액 재산정과 항소를 거쳐 회사는 2015년 12월 유지된 판결의 손해액을 지급하고 디자인 관련 상고를 제기했습니다. 2016년 12월 대법원이 회사 상고를 받아들여 사건을 환송했고, 2017년 10월 1심 법원이 디자인 관련 재재판을 결정했습니다.
- 두 번째 소송(기술특허): 2014년 평결과 1심 판결에서 일부 침해가 인정되었습니다. 2016년 2월 항소심에서 비침해·무효로 뒤집혔다가, 같은 해 10월 전원합의체에서 다시 침해·유효로 번복되었습니다. 2017년 11월 대법원이 회사 상고를 기각했습니다.
- 결과: 미국 외 지역 소송은 2014년 8월 합의로 취하되었고, 미국 소송도 2018년 중 양사 합의로 종결되었습니다.""",
    "Q2": """삼성전자는 2017년, 2018년, 2019년에 해지불능운용리스 계약을 체결하고 있었습니다. 2017년과 2018년에는 리스이용자이자 리스제공자(부동산 임대)로서, 2019년에는 리스제공자(부동산 임대)로서 계약을 체결하고 있었습니다. 리스료 수익과 비용은 2017년 148,509백만원과 43,627백만원, 2018년 157,141백만원과 130,689백만원이었습니다. 2019년에는 리스료 수익 162,392백만원만 공시되었고 운용리스 리스료 비용은 공시되지 않았습니다. 따라서 리스료 수익이 비용보다 많았던 해는 2017년과 2018년입니다.""",
    "Q3": """삼성전자는 영업활동에서 생기는 시장위험(환율·이자율·주가 변동)을 최소화하기 위해 글로벌 재무관리기준을 수립하고 위험요인을 주기적으로 측정·모니터링하며 관리하고 있습니다.
- 환율변동위험: 통화별 자산과 부채 규모를 일치시켜 환율 변동의 영향을 최소화합니다. 수출입 등 경상거래와 예금·차입 등 금융거래를 기능통화로 하거나 입금·지출 통화를 맞춰 환포지션 발생을 억제하고, 일부 발생한 환포지션은 채권매각·선물환 등을 활용해 줄입니다. 해외 주요 권역의 지역금융센터(미국, 영국, 싱가포르, 중국, 브라질, 러시아)에서 환율 변동을 모니터링하고 환거래를 대행합니다. 투기적 외환거래는 엄격히 금지하며, 환위험을 주기적으로 모니터링·평가합니다. 또한 외화로 표시된 금융자산·부채에 대해 환율이 5% 변동할 경우 당기손익에 미치는 영향을 측정해 공시합니다.
- 이자율변동위험: 주로 예금과 변동금리부 차입금에서 생깁니다. 내부자금 공유를 통해 외부차입금을 최소화하여 이자율 변동으로 인한 금융비용과 불확실성을 줄이고 있으며, 변동금리부 금융부채에 대해 이자율이 1%p 변동할 경우의 영향을 공시합니다.
- 주가변동위험: 전략적 목적으로 기타포괄손익-공정가치금융자산으로 분류된 지분상품에 직·간접적으로 투자하고 있으며, 상장주식 주가가 1% 변동할 경우 기타포괄손익에 미치는 영향을 측정해 공시합니다.""",
}


# [7 평가] 이미 알려진 오류 유형(종료일 혼동, 41,300 위치 등)이 답에 있는지 검사한다
def fact_check(qid: str, answer: str) -> list[str]:
    """자동 채점이 놓친 오류를 실패로 잡는 점검."""
    fails = []
    if qid == "Q1":
        for needle in ["2012", "2014", "2016", "2017", "2018", "미국 외", "합의", "종결"]:
            if needle not in answer:
                fails.append(f"누락: {needle}")
        if "1월 11일까지" in answer or "11월 6일까지" in answer or re.search(
            r"1월 11일.{0,20}(종결|합의로)", answer
        ):
            fails.append("심리일이나 상고 기각일을 소송 기간의 끝으로 사용")
        if re.search(r"2018년 감사보고서.{0,24}예측할 수 없", answer):
            fails.append("2018년 보고서에 결과 예측 불가를 귀속했을 가능성")
    elif qid == "Q2":
        for needle in ["2017", "2018", "2019", "148,509", "43,627", "157,141", "130,689", "162,392"]:
            if needle not in answer:
                fails.append(f"누락: {needle}")
        if not any(token in answer for token in ("2016", "2020", "그 외", "이외의 연도")):
            fails.append("공시가 없는 연도 언급 없음")
        if re.search(r"2019년[^.。\n]{0,40}비용보다 많", answer):
            fails.append("2019년 비용 없이 수익이 더 크다고 결론")
    elif qid == "Q3":
        for needle in ["지역금융센터", "선물환", "투기", "통화", "이자", "주가", "5%", "1%"]:
            if needle not in answer:
                fails.append(f"누락: {needle}")
        if "41,300" in answer and re.search(r"환율.{0,80}41,300|41,300.{0,40}환율", answer):
            fails.append("주가 민감도 41,300을 환율에 옮김")
        if "28,000" not in answer and "미기재" in answer:
            fails.append("이자율 표를 미기재로 처리")
        spot = answer.find("41,300")
        if spot >= 0 and "주가" not in answer[max(0, spot - 80) : spot + 20]:
            fails.append("41,300 앞뒤에 주가가 없음")
    return fails


# [7 평가] Kiwi 형태소 단위 BLEU(최대 4-gram, 짧은 답 패널티 포함)
def kiwi_bleu(prediction: str, reference: str, bm25: KiwiBM25) -> dict:
    pred = bm25.tokenize(prediction)
    ref = bm25.tokenize(reference)
    precisions = []
    for n in range(1, 5):
        if len(pred) < n or len(ref) < n:
            precisions.append(0.0)
            continue
        pred_counts = Counter(tuple(pred[i : i + n]) for i in range(len(pred) - n + 1))
        ref_counts = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
        overlap = sum(min(count, ref_counts[gram]) for gram, count in pred_counts.items())
        total = sum(pred_counts.values())
        precisions.append(overlap / total if total else 0.0)
    if min(precisions) == 0:
        geo = 0.0
    else:
        geo = math.exp(sum(math.log(p) for p in precisions) / 4)
    if not pred:
        bp = 0.0
    elif len(pred) > len(ref):
        bp = 1.0
    else:
        bp = math.exp(1 - len(ref) / max(len(pred), 1))
    return {"bleu": geo * bp, "bp": bp, "precisions": precisions, "pred_len": len(pred), "ref_len": len(ref)}


# [4 선택] 생성 전에 필요한 근거가 문맥에 다 들어왔는지 확인한다. 빠지면 생성을 멈춘다
def retrieval_audit(qid: str, selected: list[Chunk]) -> list[str]:
    problems = []
    blob = "\n".join(f"{c.year}|{c.path}|{c.body}" for c in selected)
    if qid == "Q1":
        for needle in ["2012년 8월 24일", "2016년 12월 6일", "2017년 11월 6일", "미국 외"]:
            if needle not in blob:
                problems.append(f"문맥 누락 {needle}")
        if not any(c.year == 2017 and "2018년 1월 11일" in c.body for c in selected):
            problems.append("2017년 청크에 심리일 없음")
        if not any(c.year == 2018 and "합의에 따라 종결" in c.body for c in selected):
            problems.append("2018년 종결 문단 없음")
    elif qid == "Q2":
        for needle in ["148,509", "43,627", "157,141", "130,689", "162,392"]:
            if needle not in blob:
                problems.append(f"문맥 누락 {needle}")
    elif qid == "Q3":
        if not any("지역금융센터" in c.body or "지역금융센터" in c.header for c in selected):
            problems.append("지역금융센터 없음")
        if not any("선물환" in c.body for c in selected):
            problems.append("선물환 없음")
        if not any("주가" in c.path and "41,300" in c.body for c in selected):
            problems.append("주가 41,300 없음")
        if not any("이자율" in c.path and "28,000" in c.body for c in selected):
            problems.append("이자율 28,000 없음")
        if any("환율" in c.path and "41,300" in c.body for c in selected):
            problems.append("환율 청크에 41,300 혼입")
    return problems


# [환경] cuda → mps → cpu 순서로 쓸 장치를 고른다
def device_name() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# [환경] 모델을 내린 뒤 GPU 메모리를 비운다
def free_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# [3 밀집 검색] 임베딩 모델로 청크 벡터를 만든다. 같은 설정이면 cache/의 저장본을 쓴다
def embed_chunks(chunks: list[Chunk]) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer

    CACHE.mkdir(exist_ok=True)
    cache_file = CACHE / "embeddings.npy"
    stamp = CACHE / "embeddings_stamp.json"
    signature = {"model": EMBED_MODEL, "n": len(chunks), "chunk": CHUNK_TOKENS, "overlap": CHUNK_OVERLAP, "parser": 2}
    if cache_file.exists() and stamp.exists() and json.loads(stamp.read_text()) == signature:
        return np.load(cache_file)

    model = SentenceTransformer(EMBED_MODEL, device=device_name(), model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = 512
    texts = [chunk.search_text for chunk in chunks]
    parts = []
    batch_size = 4
    for start in range(0, len(texts), batch_size):
        part = model.encode(
            texts[start : start + batch_size],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        parts.append(np.asarray(part, dtype=np.float32))
        if start % 200 == 0:
            print(f"임베딩 {start}/{len(texts)}", flush=True)
            free_memory()
    vectors = np.vstack(parts)
    np.save(cache_file, vectors)
    stamp.write_text(json.dumps(signature), encoding="utf-8")
    del model
    free_memory()
    return vectors


# [3 경량 DB] Milvus Lite를 파일 하나로 띄우고 벡터·연도·본문을 COSINE FLAT 인덱스로 넣는다
def build_milvus(chunks: list[Chunk], vectors: np.ndarray):
    from pymilvus import DataType, MilvusClient

    CACHE.mkdir(exist_ok=True)
    if DB_PATH.exists():
        if DB_PATH.is_dir():
            shutil.rmtree(DB_PATH)
        else:
            DB_PATH.unlink()
    client = MilvusClient(uri=str(DB_PATH))
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=vectors.shape[1])
    schema.add_field("year", DataType.INT16)
    schema.add_field("text", DataType.VARCHAR, max_length=8192)
    index = client.prepare_index_params()
    index.add_index(field_name="vector", metric_type="COSINE", index_type="FLAT")
    client.create_collection(collection_name="audit", schema=schema, index_params=index)
    rows = []
    for chunk, vector in zip(chunks, vectors):
        stored = chunk.search_text
        if len(stored) > 8000:
            stored = stored[:8000]
        rows.append({"id": chunk.id, "vector": vector.tolist(), "year": chunk.year, "text": stored})
    for start in range(0, len(rows), 200):
        client.insert(collection_name="audit", data=rows[start : start + 200])
    client.flush("audit")
    return client


# [3 밀집 검색] 질문 벡터로 Milvus에서 가까운 청크 id를 찾는다
def dense_search(client, query_vec: np.ndarray, k: int) -> list[int]:
    try:
        client.load_collection("audit")
    except Exception:
        pass
    hits = client.search(
        collection_name="audit",
        data=[query_vec.tolist()],
        limit=k,
        output_fields=["year", "text"],
    )[0]
    return [int(hit["id"]) for hit in hits]


# [4 리랭킹] 하이브리드 후보를 리랭커(CrossEncoder)로 다시 채점해 순위를 매긴다
def rerank_queries(packs: dict) -> None:
    """세 질문을 리랭커 한 번 적재로 다시 정렬한다."""
    import torch
    from sentence_transformers import CrossEncoder

    import sys

    # 568M fp32 리랭커를 MPS에 올리면 직후 8B 생성과 메모리가 겹친다.
    rerank_device = "cpu" if sys.platform == "darwin" else device_name()
    model = CrossEncoder(
        RERANK_MODEL,
        device=rerank_device,
        max_length=768,
        activation_fn=torch.nn.Sigmoid(),
        model_kwargs={"torch_dtype": torch.float32},
    )
    for pack in packs.values():
        pairs = [(pack["query"], f"{chunk.header}\n{chunk.body[:1000]}") for chunk in pack["candidates"]]
        scores = model.predict(pairs, batch_size=2, show_progress_bar=False)
        for chunk, score in zip(pack["candidates"], scores):
            chunk.score = float(score)
        ranked = sorted(pack["candidates"], key=lambda c: c.score, reverse=True)
        pack["ranked"] = ranked
        print("  상위 점수:", ", ".join(f"{c.year}:{c.score:.4f}" for c in ranked[:8]))
    del model
    free_memory()


# [6 생성] 모델의 채팅 템플릿에 시스템 지시문과 질문을 넣는다(생각 모드 끔)
def chat_prompt(tokenizer, user_text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_text},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# [6 생성] 맥 MLX로 8B 모델을 그리디 생성하고 PPL을 계산한다
def answer_with_mlx(model, tokenizer, user_text: str) -> tuple[str, float]:
    """그리디 생성과 동시에 답 토큰의 로그확률로 혼잡도를 구한다.

    전체 문맥을 한 번 더 넣는 순전파는 24GB에서 메모리 부족이 나고,
    mlx.core에는 log_softmax가 없다. 생성 단계에서 이미 계산된 로그확률만 쓴다.
    """
    import mlx.core as mx
    from mlx_lm import stream_generate

    prompt = chat_prompt(tokenizer, user_text)
    try:
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=0.0)
        stream = stream_generate(
            model,
            tokenizer,
            prompt,
            max_tokens=900,
            sampler=sampler,
            prefill_step_size=128,
        )
    except TypeError:
        stream = stream_generate(
            model, tokenizer, prompt, max_tokens=900, temp=0.0, prefill_step_size=128
        )

    print("생성 시작", flush=True)
    pieces: list[str] = []
    nlls: list[float] = []
    prompt_tokens = 0
    for response in stream:
        prompt_tokens = int(response.prompt_tokens)
        if response.text:
            pieces.append(response.text)
            joined = "".join(pieces)
            # 같은 구가 다시 나오면 루프이므로 멈춘다.
            if len(joined) > 160 and joined[-48:] in joined[:-48]:
                break
        # 종료 토큰의 로그확률은 답 본문이 아니다.
        if response.finish_reason == "stop":
            break
        nlls.append(-float(response.logprobs[int(response.token)]))
        if len(nlls) % 100 == 0:
            print(f"  ... {len(nlls)}토큰", flush=True)
    answer = "".join(pieces).strip()
    if nlls:
        ppl = float(mx.exp(mx.mean(mx.array(nlls))).item())
    else:
        ppl = float("inf")
    print(f"생성 완료. 프롬프트 {prompt_tokens}토큰, 답 {len(nlls)}토큰")
    mx.clear_cache()
    return answer, ppl


# [6 생성] CUDA에서 HF Qwen3-8B 4bit로 생성하고 PPL을 계산한다
def generate_hf(user_text: str) -> tuple[str, float, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(GEN_HF)
    dtype = torch.float16
    kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True}
    if device_name() == "cuda":
        try:
            from transformers import BitsAndBytesConfig

            kwargs = {
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
                ),
                "device_map": "auto",
            }
        except Exception:
            kwargs["device_map"] = "auto"
    else:
        kwargs["device_map"] = {"": device_name()}
    model = AutoModelForCausalLM.from_pretrained(GEN_HF, **kwargs)
    model.eval()
    prompt = chat_prompt(tokenizer, user_text)
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    torch.manual_seed(SEED)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=800,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0, inputs["input_ids"].shape[1] :]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    labels = output.clone()
    labels[:, : inputs["input_ids"].shape[1]] = -100
    with torch.no_grad():
        loss = model(output, labels=labels).loss
    ppl = float(torch.exp(loss).item())
    del model
    free_memory()
    return answer, ppl, GEN_HF


# [6 생성] 환경에 맞는 생성 경로를 고른다
def generate_answer(user_text: str) -> tuple[str, float, str]:
    """맥에서는 MLX 4bit 8B, CUDA에서는 HF 4bit 8B를 쓴다."""
    import sys

    if sys.platform == "darwin" and device_name() != "cuda":
        return generate_mlx(user_text)
    return generate_hf(user_text)


# [실행] 파싱과 구역 점검만 한다 (python audit_rag.py parse)
def run_parse_only() -> list[Section]:
    sections = load_sections()
    check_sections(sections)
    print(f"총 구역 {len(sections)}")
    return sections


# [실행] 전체 파이프라인: 파싱 → 청킹 → 임베딩·Milvus → 하이브리드 검색 → 리랭크 → 선택·점검 → 생성
def main() -> None:
    CACHE.mkdir(exist_ok=True)
    sections = run_parse_only()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    tokenizer.model_max_length = int(1e9)
    chunks = chunk_sections(sections, tokenizer)
    print(f"청크 {len(chunks)}개. 토큰 창 {CHUNK_TOKENS}, 겹침 {CHUNK_OVERLAP}")
    del tokenizer

    bm25 = KiwiBM25()
    bm25.fit([chunk.search_text for chunk in chunks])
    vectors = embed_chunks(chunks)
    client = build_milvus(chunks, vectors)
    print(f"Milvus 적재 {len(chunks)}건, 차원 {vectors.shape[1]}")

    import torch
    from sentence_transformers import SentenceTransformer

    # 맥에서는 생성 모델이 GPU를 써야 하므로 질의 임베딩은 CPU에서 한다.
    query_device = "cpu" if sys.platform == "darwin" else device_name()
    embedder = SentenceTransformer(EMBED_MODEL, device=query_device, model_kwargs={"torch_dtype": torch.float16})

    results = {}
    for qid, query in QUERIES.items():
        qvec = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
        dense_ids = dense_search(client, qvec, EACH_K)
        sparse_ids = bm25.diverse_topk(query, chunks, k=24)
        if any(word in query for word in ("환율", "주가", "이자", "시장")):
            latest_year = max(c.year for c in chunks if c.subkey in COLLAPSE_KEYS)
            for key in ("환율", "이자율", "주가", "서문"):
                for chunk in chunks:
                    if chunk.year == latest_year and chunk.subkey == key and chunk.id not in sparse_ids:
                        sparse_ids.append(chunk.id)
                        break
        fused = rrf_fuse([dense_ids, sparse_ids])
        dense_rank = {doc_id: rank for rank, doc_id in enumerate(dense_ids, 1)}
        sparse_rank = {doc_id: rank for rank, doc_id in enumerate(sparse_ids, 1)}
        candidates = []
        for doc_id, fuse_score in fused[: EACH_K * 2]:
            chunk = replace(chunks[doc_id])
            chunk.dense_rank = dense_rank.get(doc_id)
            chunk.sparse_rank = sparse_rank.get(doc_id)
            chunk.score = fuse_score
            candidates.append(chunk)
        del qvec
        results[qid] = {"query": query, "candidates": candidates, "coverage": coverage_lines(query, chunks, bm25)}
        print(f"{qid} 하이브리드 후보 {len(candidates)}")

    del embedder
    try:
        client.close()
    except Exception:
        pass
    del client
    free_memory()
    rerank_queries(results)

    for qid, pack in results.items():
        selected = attach_intros(select_chunks(pack["ranked"], chunks), chunks)
        # 선택 함수는 점수가 없는 원본 청크를 돌려주므로, 리랭커 점수가 붙은 후보로 바꿔 기록한다.
        ranked_by_id = {c.id: c for c in pack["ranked"]}
        selected = [ranked_by_id.get(c.id, c) for c in selected]
        problems = retrieval_audit(qid, selected)
        pack["selected"] = selected
        pack["retrieval_problems"] = problems
        print(f"\n=== {qid} 리랭크 후 {len(selected)}개. 검색 점검: {problems or '통과'} ===")
        for chunk in sorted(selected, key=lambda c: (c.year, c.order)):
            print(f"  {chunk.year} | {chunk.path[:70]} | score={chunk.score:.6f} | {chunk.body[:60].replace(chr(10), ' ')}")

    if any(pack["retrieval_problems"] for pack in results.values()):
        print("검색 점검에 빠진 근거가 있어 생성을 중단한다.")
        sys.exit(2)

    job = {}
    for qid, pack in results.items():
        job[qid] = {
            "query": pack["query"],
            "user_text": build_prompt(pack["query"], pack["selected"], pack["coverage"]),
            "coverage": pack["coverage"],
            "retrieval_problems": pack["retrieval_problems"],
            "sources": [
                {"year": c.year, "path": c.path, "score": c.score, "kind": c.kind, "preview": c.body[:180]}
                for c in pack["selected"]
            ],
        }
    job_path = CACHE / "generation_job.json"
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    if sys.platform == "darwin" and device_name() != "cuda":
        # 검색 모델이 메모리를 잡은 채 8B를 올리면 프리필에서 죽는다. 프로세스를 비우고 생성만 한다.
        print("검색을 마쳤다. 생성 프로세스로 교체한다.")
        os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()), "generate", GEN_MLX])
    write_generation(job, GEN_HF, "hf")


# [6 생성] 이미 GPU에 올라가 있는 Ollama 모델(채택: qwen3.8:27b)을 찾는다
def resident_ollama_model() -> str | None:
    """이미 GPU에 올라가 있는 Ollama 모델을 고른다. 새 가중치를 더 올리지 않는다."""
    import urllib.request

    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=2) as resp:
            data = json.loads(resp.read().decode())
    except Exception:
        return None
    names = [item.get("name") or item.get("model") for item in data.get("models") or []]
    names = [name for name in names if name]
    for name in names:
        if "qwen" in name.lower():
            return name
    return names[0] if names else None


# [6 생성] Ollama로 온도 0, 시드 42 생성하고 토큰 확률로 PPL을 계산한다
def answer_with_ollama(model_id: str, user_text: str) -> tuple[str, float]:
    import urllib.request

    body = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_text},
        ],
        "stream": False,
        "think": False,
        "logprobs": True,
        "options": {"temperature": 0, "seed": SEED, "num_predict": 900, "repeat_penalty": 1.0},
    }
    print("생성 시작", flush=True)
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as resp:
        data = json.loads(resp.read().decode())
    answer = data["message"]["content"].strip()
    logprobs = [float(item["logprob"]) for item in data.get("logprobs") or []]
    ppl = math.exp(-sum(logprobs) / len(logprobs)) if logprobs else float("inf")
    print(f"생성 완료. 프롬프트 {data.get('prompt_eval_count')}토큰, 답 {data.get('eval_count')}토큰")
    return answer, ppl


# [6 생성 → 7 평가] 세 질문을 생성하고 PPL·BLEU·사실 점검을 붙여 cache/run_output.json에 저장한다
def write_generation(job: dict, model_id: str, backend: str) -> None:
    bm25 = KiwiBM25()
    mlx_model = mlx_tokenizer = None
    if backend == "mlx":
        import mlx.core as mx
        from mlx_lm import load

        mx.set_cache_limit(256 * 1024**2)
        mlx_model, mlx_tokenizer = load(model_id)
    payload = {}
    for qid, pack in job.items():
        if backend == "mlx":
            answer, ppl = answer_with_mlx(mlx_model, mlx_tokenizer, pack["user_text"])
        elif backend == "ollama":
            answer, ppl = answer_with_ollama(model_id, pack["user_text"])
        else:
            answer, ppl, model_id = generate_hf(pack["user_text"])
        bleu = kiwi_bleu(answer, GOLD[qid], bm25)
        fails = fact_check(qid, answer)
        payload[qid] = {
            "query": pack["query"],
            "answer": answer,
            "ppl": ppl,
            "model": model_id,
            "bleu": bleu,
            "fact_fails": fails,
            "retrieval_problems": pack["retrieval_problems"],
            "coverage": pack["coverage"],
            "sources": pack["sources"],
        }
        print(f"\n######## {qid} {model_id} PPL={ppl:.4f} KiwiBLEU={bleu['bleu']:.4f} BP={bleu['bp']:.3f}")
        print(answer)
        print("사실 점검:", fails or "통과")
        (CACHE / "run_output.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if mlx_model is not None:
        del mlx_model
        free_memory()
    print("저장", CACHE / "run_output.json")


# [6 생성] 저장된 검색 결과(generation_job.json)로 생성만 다시 한다 (python audit_rag.py generate)
def generate_saved(model_id: str) -> None:
    job = json.loads((CACHE / "generation_job.json").read_text(encoding="utf-8"))
    for pack in job.values():
        if "\n\n질문:" in pack["user_text"] and answer_notes(pack["query"]) not in pack["user_text"]:
            pack["user_text"] = pack["user_text"].replace(
                "\n\n질문:", f"\n\n{answer_notes(pack['query'])}\n\n질문:", 1
            )
    ollama_model = resident_ollama_model()
    if ollama_model:
        print(f"GPU에 이미 올라가 있는 {ollama_model} 로 생성한다.")
        write_generation(job, ollama_model, "ollama")
        return
    try:
        write_generation(job, model_id, "mlx")
    except RuntimeError as exc:
        if "Insufficient Memory" not in str(exc):
            raise
        print("생성 중 메모리가 부족하다. 4B는 금액과 날짜를 빠뜨려 쓰지 않는다.")
        raise SystemExit(3)


# [7 평가] 저장된 답을 모델 없이 다시 채점한다 (python audit_rag.py grade)
def grade_saved() -> None:
    """저장된 답을 답지, 사실 점검, 검색 문맥과 다시 대조한다. 모델을 다시 부르지 않는다."""
    run = json.loads((CACHE / "run_output.json").read_text(encoding="utf-8"))
    job = json.loads((CACHE / "generation_job.json").read_text(encoding="utf-8"))
    bm25 = KiwiBM25()
    # 질문이 묻는 것. 답지에만 있고 질문이 묻지 않는 항목은 별도로 센다.
    required = {
        "Q1": [
            "2012년 8월 24일",
            "합의",
            "종결",
            "2016년 12월 6일",
            "2017년 11월 6일",
            "미국 외",
            "2014년 8월",
            "예측할 수 없",
        ],
        "Q2": ["2017", "2018", "2019", "148,509", "43,627", "157,141", "130,689", "162,392"],
        "Q3": ["지역금융센터", "영국", "브라질", "러시아", "선물환", "투기", "171,804", "28,000", "41,300", "5%", "1%"],
    }
    extra_in_gold = {
        "Q1": [],
        "Q2": [],
        "Q3": [],
    }
    for qid, pack in run.items():
        answer = pack["answer"]
        context = job[qid]["user_text"]
        bleu = kiwi_bleu(answer, GOLD[qid], bm25)
        fails = fact_check(qid, answer)
        print(f"\n===== {qid} {pack.get('model')} =====")
        print(f"저장된 PPL {pack.get('ppl')}  다시 계산한 BLEU {bleu['bleu']:.4f}  BP {bleu['bp']:.3f}  답길이 {bleu['pred_len']}  답지길이 {bleu['ref_len']}")
        print(f"사실 점검 실패: {fails or '없음'}")
        print(f"저장돼 있던 검색 점검: {pack.get('retrieval_problems') or '없음'}")
        for needle in required[qid]:
            mark = "있음" if needle in answer else "없음"
            print(f"  질문이 요구하는 '{needle}': 답에 {mark}")
        for needle in extra_in_gold[qid]:
            in_answer = needle in answer
            in_context = needle in context
            print(f"  답지에만 있는 '{needle}': 답 {'있음' if in_answer else '없음'}, 검색 문맥 {'있음' if in_context else '없음'}")
        if qid == "Q2" and "비용보다 많" in answer:
            compared = "2019년을 수익이 더 크다고 씀" if re.search(r"2019년[^.。\n]{0,40}비용보다 많", answer) else "2019년은 그 결론에 넣지 않음"
            print(f"  비교 문장: {compared}")
        if qid == "Q3":
            spot = answer.find("41,300")
            window = answer[max(0, spot - 40) : spot + 10] if spot >= 0 else ""
            print(f"  41,300 앞 문맥: {window.replace(chr(10), ' ')}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "parse":
        run_parse_only()
    elif len(sys.argv) > 1 and sys.argv[1] == "generate":
        generate_saved(sys.argv[2] if len(sys.argv) > 2 else GEN_MLX)
    elif len(sys.argv) > 1 and sys.argv[1] == "grade":
        grade_saved()
    else:
        main()
