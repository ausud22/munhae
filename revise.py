"""
목표 수준에 맞지 않는 어휘·문장을 찾고, 대체 어휘와 수정문을 제안한다.

app.py에 아래 두 줄을 추가하면 연결된다.
    from revise import router
    app.include_router(router)

  POST /segments : 문장별로 목표 수준보다 어려운 어휘를 표시 (빠름, LLM 사용 안 함)
  POST /revise   : 문장 하나를 로컬 LLM(Ollama)으로 수정 (느림, 화면에서 문장마다 호출)
"""

import difflib
import json
import re
import traceback

import os
import ollama
from openai import OpenAI
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from main import (
    analyze_text,
    analyze_sentence_structure_v2,
    calculate_difficulty_score,
    split_sentences,
    is_complex_sentence_v2,
)

MODEL = "qwen2.5:3b"  # 더 큰 모델(예: qwen2.5:7b)로 바꾸면 수정 품질이 좋아진다.
RANK = {"초급": 1, "중급": 2, "고급": 3}
LEVEL_GUIDE = {
    "초급": "TOPIK 1~2급 수준의 쉬운 어휘와 짧은 문장",
    "중급": "TOPIK 3~4급 수준의 어휘와 문장",
    "고급": "TOPIK 5~6급 수준의 어휘와 문장",
}
# 오각 그래프 기준 (각 축의 만점 = 전체가 목표 수준에 알맞은 경우)

# ==================================================
# 오각그래프 목표 수준별 평가 기준
# ==================================================

# 문장별 적정 어절 수 범위
LENGTH_RANGE = {
    "초급": (4, 12),
    "중급": (8, 21),
    "고급": (12, 30),
}

# 문장 길이 허용 범위 이탈 시 감점에 사용하는 여유 폭
LENGTH_TOLERANCE = {
    "초급": (4, 8),
    "중급": (6, 12),
    "고급": (8, 15),
}

# 문장별 어미 복잡도(X3)의 적정 범위
X3_RANGE = {
    "초급": (0.05, 0.40),
    "중급": (0.15, 0.70),
    "고급": (0.30, 1.00),
}

# X3 적정 범위 이탈 시 감점에 사용하는 여유 폭
X3_TOLERANCE = {
    "초급": (0.15, 0.20),
    "중급": (0.25, 0.30),
    "고급": (0.30, 0.40),
}

# 문장 중 복문이 차지하는 적정 비율
COMPLEX_RANGE = {
    "초급": (0.00, 0.20),
    "중급": (0.20, 0.70),
    "고급": (0.40, 1.00),
}

# 복문 비율이 적정 범위를 벗어날 때의 허용 폭
COMPLEX_TOLERANCE = {
    "초급": (0.25, 0.25),
    "중급": (0.30, 0.30),
    "고급": (0.40, 0.40),
}

try:
    from main import CUTOFFS as CUTS                         # main.py에 CUTOFFS가 있으면 같은 값을 쓴다.
except ImportError:
    CUTS = (40, 70)
PLACEHOLDERS = ("수정한 문장", "대체 표현", "바꿀 어휘", "그는 일을 아주 빨리")  # 프롬프트 예시를 그대로 따라 쓴 출력을 걸러낸다.
FOREIGN = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]")  # 한자·일본어가 섞인 출력은 버린다.

router = APIRouter()


class SegmentRequest(BaseModel):
    text: str
    target_level: str = "초급"


class ReviseRequest(BaseModel):
    sentence: str
    target_level: str = "초급"
    hard_words: list[str] = []


def hard_items(results, target):
    """목표 수준보다 어려운 어휘 항목만 고른다. (app.py의 is_above_target과 같은 기준)"""
    return [r for r in results if RANK.get(str(r.get("grade", "")).strip(), 0) > target]


def lemma(r):
    """표제어에서 동형어 번호(친구02의 02)를 뗀다."""
    return re.sub(r"\d+$", "", r.get("display_word") or r.get("word", ""))


def leftover(text, target):
    """text 안에 남아 있는 목표 수준 초과 어휘."""
    return sorted({lemma(r) for r in hard_items(analyze_text(text), target)})


def diff_parts(original, revised):
    """어절 단위로 비교해서 바뀐 부분에 c=True를 붙인다."""
    a, b = original.split(), revised.split()
    out_a, out_b = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        changed = tag != "equal"
        out_a += [{"t": w, "c": changed} for w in a[i1:i2]]
        out_b += [{"t": w, "c": changed} for w in b[j1:j2]]
    return out_a, out_b


def build_segments(text, level):
    target = RANK.get(level, 1)
    pos, out = 0, []

    for sentence in split_sentences(text):
        start = text.find(sentence, pos)
        if start < 0:
            start = pos
        gap = text[pos:start]  # 문장 앞의 공백·줄바꿈 (원문 모양을 그대로 보여주기 위함)
        pos = start + len(sentence)

        results = analyze_text(sentence)  # 어절마다 결과 1개
        hard = hard_items(results, target)
        hard_ids = {id(r) for r in hard}

        words, seen = [], set()
        for r in hard:
            w = lemma(r)
            if w and w not in seen:
                seen.add(w)
                words.append({
                    "word": w,
                    "display": r.get("display_word") or w,
                    "grade": r["grade"],
                    "meaning": r.get("meaning", ""),
                    "estimated": r.get("grade_source") != "사전",
                })

        is_complex = is_complex_sentence_v2(sentence)
        out.append({
            "gap": gap,
            "text": sentence,
            "complex": is_complex,
            "eojeols": [{"t": r["word"], "c": id(r) in hard_ids} for r in results],
            "hard_words": words,
            # 수정이 필요한 문장: 어려운 어휘가 있거나, 초급 대상인데 복문인 경우
            "needs_revision": bool(words) or (target == 1 and is_complex),
        })

    return out


def sentence_x3(sentence):
    """개선된 문장 구조 분석 기준을 사용하는 문장별 X3."""
    try:
        structure = analyze_sentence_structure_v2(sentence)
        return calculate_difficulty_score(sentence, structure)["x3"]
    except Exception:
        return 0



def interval_score(value, low, high, lower_tolerance, upper_tolerance):
    """
    목표 범위에 들어오면 100점.
    범위에서 벗어날수록 거리에 비례해 감점한다.
    """
    if value < low:
        if lower_tolerance <= 0:
            return 0
        score = 100 * (1 - (low - value) / lower_tolerance)

    elif value > high:
        if upper_tolerance <= 0:
            return 0
        score = 100 * (1 - (value - high) / upper_tolerance)

    else:
        score = 100

    return round(max(0, min(100, score)))


def score_axes(text, sentences, level):
    """
    목표 학습자 수준에 대한 지문 적합도를 5개 축으로 평가한다.

    1. 어휘 적절성
    2. 문장 길이
    3. 어미 복잡도
    4. 문장 구조
    5. 종합 난이도
    """

    if level not in RANK:
        level = "초급"

    n = len(sentences)

    if n == 0:
        return [
        {"label": "어휘 적합도", "value": 0},
        {"label": "문장 길이 적합도", "value": 0},
        {"label": "사용 어미 적합도", "value": 0},
        {"label": "문장 구조 적합도", "value": 0},
        {"label": "종합 난이도 적절성", "value": 0},
        ]

    target_rank = RANK[level]

    # ------------------------------------------
    # 1. 어휘 적절성
    # 목표 수준과 어휘 등급의 차이가 작을수록 높은 점수
    # ------------------------------------------

    vocabulary_results = analyze_text(text)

    vocabulary_scores = []

    for item in vocabulary_results:
        grade = str(item.get("grade", "")).strip()
        word_rank = RANK.get(grade)

        if word_rank is None:
            continue

        difference = abs(word_rank - target_rank)

        # 한 단계 차이: 65점
        # 두 단계 차이: 30점
        score = max(0, 100 - difference * 35)

        vocabulary_scores.append(score)

    vocab_score = (
        round(sum(vocabulary_scores) / len(vocabulary_scores))
        if vocabulary_scores else 0
    )

    # ------------------------------------------
    # 2. 문장 길이 적절성
    # 목표 수준별 적정 어절 범위와의 거리 평가
    # ------------------------------------------

    length_low, length_high = LENGTH_RANGE[level]
    length_lower_tol, length_upper_tol = LENGTH_TOLERANCE[level]

    length_scores = []

    for sentence in sentences:
        eojeol_count = len(sentence["eojeols"])

        score = interval_score(
            eojeol_count,
            length_low,
            length_high,
            length_lower_tol,
            length_upper_tol
        )

        length_scores.append(score)

    length_score = round(sum(length_scores) / n)

    # ------------------------------------------
    # 3. 어미 복잡도 적절성
    # 문장별 X3가 목표 수준의 적정 범위에 가까울수록 높은 점수
    # ------------------------------------------

    x3_low, x3_high = X3_RANGE[level]
    x3_lower_tol, x3_upper_tol = X3_TOLERANCE[level]

    ending_scores = []

    for sentence in sentences:
        x3 = sentence_x3(sentence["text"])

        score = interval_score(
            x3,
            x3_low,
            x3_high,
            x3_lower_tol,
            x3_upper_tol
        )

        ending_scores.append(score)

    ending_score = round(sum(ending_scores) / n)

    # ------------------------------------------
    # 4. 문장 구조 적절성
    # 지문에서 복문이 차지하는 비율을 목표 수준과 비교
    # ------------------------------------------

    complex_count = sum(
        1 for sentence in sentences
        if sentence.get("complex", False)
    )

    complex_ratio = complex_count / n

    complex_low, complex_high = COMPLEX_RANGE[level]
    complex_lower_tol, complex_upper_tol = COMPLEX_TOLERANCE[level]

    structure_score = interval_score(
        complex_ratio,
        complex_low,
        complex_high,
        complex_lower_tol,
        complex_upper_tol
    )

    # ------------------------------------------
    # 5. 종합 난이도 적절성
    # 전체 지문 점수와 목표 수준 구간의 거리 평가
    # ------------------------------------------

    total = calculate_difficulty_score(
        text,
        analyze_sentence_structure_v2(text)
    )["score"]

    low, high = {
        "초급": (0, CUTS[0]),
        "중급": (CUTS[0], CUTS[1]),
        "고급": (CUTS[1], 100),
    }[level]

    gap = max(0, low - total, total - high)

    # 목표 구간에서 20점 이상 벗어나면 0점
    overall_score = round(max(0, 100 * (1 - gap / 20)))

    # ------------------------------------------
    # 최종 결과
    # ------------------------------------------

    return [
    {"label": "어휘 적합도", "value": vocab_score},
    {"label": "문장 길이 적합도", "value": length_score},
    {"label": "사용 어미 적합도", "value": ending_score},
    {"label": "문장 구조 적합도", "value": structure_score},
    {"label": "종합 난이도 적절성", "value": overall_score},
    ]



@router.post("/segments")
def segments(req: SegmentRequest):
    level = req.target_level if req.target_level in RANK else "초급"
    sentences = build_segments(req.text, level)
    return {"sentences": sentences, "scores": score_axes(req.text, sentences, level)}


@router.post("/evaluate")
def evaluate(req: SegmentRequest):
    level = req.target_level if req.target_level in RANK else "초급"
    return {"scores": score_axes(req.text, build_segments(req.text, level), level)}


def ask(sentence, level, words, avoid):
    """LLM에게 수정문과 대체 표현을 JSON으로 받는다."""
    lines = [
        f"목표 수준: {level} ({LEVEL_GUIDE[level]})",
        f"원문: {sentence}",
        "바꿀 어휘: " + (", ".join(words) if words else "없음 (문장이 길고 복잡하므로 짧은 문장으로 나눈다)"),
    ]
    if avoid:
        lines.append("다음 어휘는 수정문에 쓰지 않는다: " + ", ".join(avoid))
    lines += [
        "규칙: 뜻을 바꾸지 않는다. 어려운 어휘는 목표 수준의 쉬운 말로 바꾼다. "
        "나머지 표현은 최대한 그대로 둔다. 고유명사와 숫자는 그대로 둔다. 한글로만 쓴다.",
        "출력은 JSON만 쓴다. 키는 revised_sentence(수정한 문장 전체)와 alternatives(바꾼 어휘별 대체 표현 목록)이다.",
        "형식 예시이며 내용은 원문에 맞게 새로 쓴다: "
        '{"revised_sentence": "그는 일을 아주 빨리 끝냈다.", "alternatives": {"신속하게": ["빨리", "빠르게"]}}',
    ]
    messages = [
        {
            "role": "system",
            "content": "너는 한국어 학습자용 읽기 자료를 쉬운 말로 고쳐 쓰는 편집자다. JSON만 출력한다."
        },
        {
            "role": "user",
            "content": "\n".join(lines)
        },
    ]

    provider = os.getenv(
        "REVISION_PROVIDER",
        "openai" if os.getenv("RENDER") else "ollama"
    ).lower()

    if provider == "openai":
        client = OpenAI(timeout=30.0, max_retries=0)
        reply = client.chat.completions.create(
            model=os.getenv("REVISION_MODEL", "gpt-4o-mini"),
            messages=messages,
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        content = reply.choices[0].message.content
    else:
        reply = ollama.chat(
            model=MODEL,
            format="json",
            options={"temperature": 0.2},
            messages=messages,
        )
        content = reply.message.content

    data = json.loads(content or "{}")
    alts = data.get("alternatives") or {}
    if isinstance(alts, list):  # [{"original": ..., "alternatives": [...]}] 형태도 받아 준다.
        alts = {str(a.get("original", "")): a.get("alternatives", []) for a in alts if isinstance(a, dict)}
    return str(data.get("revised_sentence", "")).strip(), alts if isinstance(alts, dict) else {}


def usable(revised, sentence):
    """수정문으로 쓸 수 있는지 검사한다. (빈 값, 예시 문구, 한자 섞임, 원문과 무관한 문장은 버린다.)"""
    return bool(
        revised
        and revised != sentence
        and not FOREIGN.search(revised)
        and not any(p in revised for p in PLACEHOLDERS)
        and len(revised) <= 3 * len(sentence)
        and difflib.SequenceMatcher(None, sentence, revised).ratio() >= 0.32
    )


def good_alternatives(found, words, target):
    """대체 표현 중 목표 수준을 넘지 않는 것만 남긴다. (한국어학습용어휘목록으로 다시 검사)"""
    out = {}
    for w in words:
        cands = found.get(w) or next((v for k, v in found.items() if k and (w in k or k in w)), [])
        ok = []
        for c in cands if isinstance(cands, list) else []:
            c = str(c).strip()
            if c and c != w and not FOREIGN.search(c) and not any(p in c for p in PLACEHOLDERS) and not leftover(c, target):
                ok.append(c)
        if ok:
            out[w] = ok[:3]
    return out


def _revise(req: ReviseRequest):
    level = req.target_level if req.target_level in RANK else "초급"
    target = RANK[level]
    best, best_left, found, avoid = "", None, {}, []

    for _ in range(3):  # 쓸 수 없는 출력이거나 어려운 어휘가 남으면 다시 시도
        try:
            revised, alts = ask(req.sentence, level, req.hard_words, avoid)
        except json.JSONDecodeError:
            continue
        except Exception as e:
            traceback.print_exc()  # 서버를 실행한 터미널에 원인을 남긴다.
            raise HTTPException(status_code=503, detail=f"LLM 호출 실패: {type(e).__name__}: {e}")

        found = found or alts
        if not usable(revised, req.sentence):
            continue
        found = alts or found  # 쓸 수 있는 수정문과 함께 나온 대체 표현을 우선한다.
        left = leftover(revised, target)
        if best_left is None or len(left) < len(best_left):
            best, best_left = revised, left
        if not left:
            break
        avoid = left

    original_parts, revised_parts = diff_parts(req.sentence, best) if best else ([], [])
    return {
        "revised": best,
        "diff": {"original": original_parts, "revised": revised_parts},
        "alternatives": good_alternatives(found, req.hard_words, target),
        "remaining": best_left or [],  # 수정 후에도 남은 어려운 어휘
    }


@router.post("/revise")
def revise(req: ReviseRequest):
    """예상하지 못한 오류도 화면에서 원인을 볼 수 있게 detail에 담아 돌려준다."""
    try:
        return _revise(req)
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        where = traceback.extract_tb(e.__traceback__)[-1]
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e} ({where.name} 함수, {where.lineno}번째 줄)")


@router.get("/llm-check")
def llm_check():
    """브라우저에서 /llm-check 를 열면 Ollama 연결과 모델 설치 여부를 알려준다."""
    provider = os.getenv(
        "REVISION_PROVIDER",
        "openai" if os.getenv("RENDER") else "ollama"
    ).lower()

    if provider == "openai":
        model = os.getenv("REVISION_MODEL", "gpt-4o-mini")
        try:
            client = OpenAI(timeout=15.0, max_retries=0)
            client.models.retrieve(model)
            return {"ok": True, "provider": "OpenAI", "model": model}
        except Exception as e:
            return {"ok": False, "provider": "OpenAI", "problem": type(e).__name__}

    try:
        listing = ollama.list()
        models = listing.models if hasattr(listing, "models") else listing["models"]
        names = [getattr(m, "model", None) or m.get("model") or m.get("name") for m in models]
    except Exception as e:
        return {"ok": False, "problem": f"Ollama에 연결하지 못했습니다. ({type(e).__name__}: {e})"}
    if not any(n and (n == MODEL or n.startswith(MODEL)) for n in names):
        return {"ok": False, "problem": f"모델 {MODEL}이 설치되어 있지 않습니다.", "installed": names}
    return {"ok": True, "model": MODEL}