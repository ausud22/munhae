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

import ollama
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from main import (
    analyze_text,
    analyze_sentence_structure,
    calculate_difficulty_score,
    split_sentences,
    is_complex_sentence,
)

MODEL = "qwen2.5:3b"  # 더 큰 모델(예: qwen2.5:7b)로 바꾸면 수정 품질이 좋아진다.
RANK = {"초급": 1, "중급": 2, "고급": 3}
LEVEL_GUIDE = {
    "초급": "TOPIK 1~2급 수준의 쉬운 어휘와 짧은 문장",
    "중급": "TOPIK 3~4급 수준의 어휘와 문장",
    "고급": "TOPIK 5~6급 수준의 어휘와 문장",
}
# 오각 그래프 기준 (각 축의 만점 = 전체가 목표 수준에 알맞은 경우)
MAX_EOJEOL = {"초급": 12, "중급": 21, "고급": 30}          # 이 어절 수 이하인 문장을 '알맞은 길이'로 본다.
X3_CEIL = {"초급": 0.4, "중급": 0.7, "고급": 1.0}           # 문장의 어미 복잡도(x3) 허용 상한
COMPLEX_OK = {"초급": False, "중급": True, "고급": True}    # 복문을 허용하는 수준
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

        is_complex = is_complex_sentence(sentence)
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
    """문장 하나의 어미 복잡도(x3)."""
    try:
        return calculate_difficulty_score(sentence, analyze_sentence_structure(sentence))["x3"]
    except Exception:
        return 0


def score_axes(text, sentences, level):
    """지문의 적절성을 5개 축(0~100점)으로 평가한다. 각 축은 '알맞은 것의 비율'이다."""
    n = max(1, len(sentences))
    eojeols = [e for sg in sentences for e in sg["eojeols"]]
    vocab = 100 * (1 - sum(e["c"] for e in eojeols) / len(eojeols)) if eojeols else 100
    length_ok = sum(len(sg["eojeols"]) <= MAX_EOJEOL[level] for sg in sentences)
    complex_ok = sum(COMPLEX_OK[level] or not sg["complex"] for sg in sentences)
    ending_ok = sum(sentence_x3(sg["text"]) <= X3_CEIL[level] for sg in sentences)

    # 목표 등급: 지문의 종합 점수가 목표 수준 구간 안이면 100점, 벗어난 만큼 감점
    total = calculate_difficulty_score(text, analyze_sentence_structure(text))["score"]
    low, high = {"초급": (0, CUTS[0]), "중급": (CUTS[0], CUTS[1]), "고급": (CUTS[1], 100)}[level]
    gap = max(0, low - total, total - high)

    return [
        {"label": "어휘", "value": round(vocab)},
        {"label": "문장 길이", "value": round(100 * length_ok / n)},
        {"label": "어미", "value": round(100 * ending_ok / n)},
        {"label": "복문", "value": round(100 * complex_ok / n)},
        {"label": "목표 등급", "value": round(max(0, 100 - gap))},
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
    reply = ollama.chat(
        model=MODEL,
        format="json",
        options={"temperature": 0.2},
        messages=[
            {"role": "system", "content": "너는 한국어 학습자용 읽기 자료를 쉬운 말로 고쳐 쓰는 편집자다. JSON만 출력한다."},
            {"role": "user", "content": "\n".join(lines)},
        ],
    )
    data = json.loads(reply.message.content)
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
            raise HTTPException(status_code=503, detail=f"Ollama 호출 실패: {type(e).__name__}: {e}")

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
    try:
        listing = ollama.list()
        models = listing.models if hasattr(listing, "models") else listing["models"]
        names = [getattr(m, "model", None) or m.get("model") or m.get("name") for m in models]
    except Exception as e:
        return {"ok": False, "problem": f"Ollama에 연결하지 못했습니다. ({type(e).__name__}: {e})"}
    if not any(n and (n == MODEL or n.startswith(MODEL)) for n in names):
        return {"ok": False, "problem": f"모델 {MODEL}이 설치되어 있지 않습니다.", "installed": names}
    return {"ok": True, "model": MODEL}