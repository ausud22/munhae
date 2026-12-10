
import json
import re
import ollama

MODEL = "qwen2.5:3b"

SCORE_ALIASES = {
    "meaning_preservation": ["meaning_preservation"],
    "context_fit": ["context_fit", "context_relevance"],
    "level_appropriateness": ["level_appropriateness", "learner_level"],
    "grammaticality": ["grammaticality", "grammatical_accuracy"],
}


def extract_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group())

    raise ValueError("JSON 응답을 읽을 수 없습니다.")


def normalize_score(value):
    try:
        return max(0, min(2, int(value)))
    except (TypeError, ValueError):
        return 0


def call_llm(prompt):
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0}
    )

    return extract_json(response["message"]["content"])


def extract_results(data):
    return data.get("results", data.get("evaluations", []))


def normalize_results(data, candidates):
    result_map = {}

    for item in extract_results(data):
        word = str(
            item.get("word", item.get("candidate", ""))
        ).strip()

        if not word:
            continue

        raw_scores = item.get("score", item.get("scores", item))

        scores = {}

        for key, aliases in SCORE_ALIASES.items():
            value = None

            for alias in aliases:
                if alias in raw_scores:
                    value = raw_scores[alias]
                    break

            scores[key] = normalize_score(value)

        result_map[word] = {
            "scores": scores,
            "reason": str(item.get("reason", ""))
        }

    results = []

    for candidate in candidates:
        item = result_map.get(candidate)

        if item is None:
            raise ValueError(
                f"모델이 '{candidate}'의 평가 결과를 반환하지 않았습니다."
            )

        results.append({
            "candidate": candidate,
            "scores": item["scores"],
            "reason": item["reason"]
        })

    return results


def evaluate_alternatives(
    sentence,
    original_word,
    candidates,
    target_level="초급"
):
    if not candidates:
        return {
            "success": False,
            "message": "평가할 대체어휘가 없습니다.",
            "evaluations": []
        }

    candidates = list(dict.fromkeys(
        str(word).strip()
        for word in candidates
        if str(word).strip()
    ))

    candidate_text = ", ".join(candidates)

    # --------------------------------
    # 1차: 대체어휘 적절성 평가
    # --------------------------------

    first_prompt = f"""
당신은 한국어 교육 전문가입니다.

다음 문장에서 원래 어휘를 대체할 후보를 평가하세요.

원문 문장: {sentence}
원래 어휘: {original_word}
목표 학습자 수준: {target_level}
대체어휘 후보: {candidate_text}

각 후보를 다음 네 항목으로 평가하세요.
각 항목은 0~2점입니다.

1. meaning_preservation: 원래 어휘의 의미 보존
2. context_relevance: 문맥 적합성
3. learner_level: 학습자 수준 적합성
4. grammatical_accuracy: 문법적 적합성

점수 기준:
2점: 적절함
1점: 일부 아쉬움이 있음
0점: 부적절함

원래 어휘 자체는 평가하지 마세요.
대체어휘 후보만 평가하세요.

JSON 형식으로만 응답하세요.

{{
  "results": [
    {{
      "word": "대체어휘",
      "score": {{
        "meaning_preservation": 2,
        "context_relevance": 2,
        "learner_level": 2,
        "grammatical_accuracy": 2
      }},
      "reason": "평가 근거"
    }}
  ]
}}
"""

    first_data = call_llm(first_prompt)
    first_results = normalize_results(first_data, candidates)

    # --------------------------------
    # 2차: 1차 평가 결과 자체 점검
    # --------------------------------

    review_input = []

    for item in first_results:
        review_input.append({
            "candidate": item["candidate"],
            "scores": item["scores"],
            "reason": item["reason"]
        })

    second_prompt = f"""
당신은 한국어 교육 평가 결과를 검토하는 독립적인 검토자입니다.

다음은 다른 평가자가 수행한 대체어휘 평가 결과입니다.
이 결과를 그대로 승인하지 말고, 원문과 평가 기준을 바탕으로
각 항목의 점수가 타당한지 다시 검토하세요.

[원문 문장]
{sentence}

[원래 어휘]
{original_word}

[목표 학습자 수준]
{target_level}

[검토할 1차 평가 결과]
{json.dumps(review_input, ensure_ascii=False, indent=2)}

[검토 기준]

1. 의미 보존
원래 어휘의 핵심 의미가 실제로 유지되는지 확인하세요.

2. 문맥 적합성
해당 대체어휘가 원문 문장에 자연스럽게 어울리는지 확인하세요.

3. 학습자 수준 적합성
목표 학습자가 이해하기에 적절한 어휘인지 확인하세요.

4. 문법적 적합성
원래 어휘를 대체했을 때 문장 구조와 문법이 자연스러운지 확인하세요.

[중요한 지침]

- 1차 평가 점수를 무조건 승인하지 마세요.
- 점수가 실제 문맥과 맞지 않으면 수정하세요.
- 특별한 문제가 없다면 기존 점수를 유지하세요.
- 모든 후보를 무조건 높게 평가하지 마세요.
- 각 항목은 반드시 0~2점 범위로 평가하세요.
- 원래 어휘 자체는 평가하지 마세요.
- 1차 평가와 동일한 네 가지 평가 항목을 사용하세요.
- 후보 어휘를 빠뜨리지 마세요.

최종 검토 결과만 다음 JSON 형식으로 반환하세요.

{{
  "results": [
    {{
      "word": "대체어휘",
      "score": {{
        "meaning_preservation": 2,
        "context_relevance": 2,
        "learner_level": 2,
        "grammatical_accuracy": 2
      }},
      "reason": "최종 평가 근거"
    }}
  ]
}}
"""

    # 2차 점검은 내부에서만 실행
    second_data = call_llm(second_prompt)
    final_results = normalize_results(second_data, candidates)

    # --------------------------------
    # 최종 점수 및 판정
    # --------------------------------

    evaluations = []

    for item in final_results:
        scores = item["scores"]
        total = sum(scores.values())

        if total >= 7 and min(scores.values()) >= 1:
            verdict = "적절"
        elif total >= 5:
            verdict = "검토 필요"
        else:
            verdict = "부적절"

        evaluations.append({
            "candidate": item["candidate"],
            "scores": scores,
            "total_score": total,
            "max_score": 8,
            "verdict": verdict,
            "reason": item["reason"]
        })

    return {
        "success": True,
        "model": MODEL,
        "original_sentence": sentence,
        "original_word": original_word,
        "target_level": target_level,
        "evaluations": evaluations
    }