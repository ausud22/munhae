
import json
import urllib.request
import urllib.error


# Ollama 설정
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen3:1.7b"


# 세 방식에 공통으로 적용할 난이도 판정 기준
DIFFICULTY_PROMPT = """
당신은 한국어 교육 전문가입니다.
주어진 한국어 지문의 난이도를 초급, 중급, 고급 중 하나로 판정하세요.

다음 세 가지 요소를 종합적으로 분석하세요.

1. 문장 구조의 복잡성
- 단문과 복문의 비율
- 문장 내 절의 개수
- 문장 길이와 문장 성분의 복잡성

2. 어휘의 난이도
- 일상생활에서 자주 사용하는 기본 어휘인지
- 추상적이거나 전문적인 어휘가 포함되어 있는지
- 학습자가 이해하기 어려운 한자어 및 관용 표현이 있는지

3. 문법 표현의 난이도
- 사용된 연결 어미와 전성 어미의 난이도
- 문법 표현의 다양성과 복잡성
- 문장 간 의미 관계를 파악하기 어려운 표현이 있는지

다음 기준에 따라 판정하세요.

[초급]
- 일상생활에서 자주 사용하는 기본 어휘가 중심이다.
- 문장이 비교적 짧고 구조가 단순하다.
- 기본적인 문법 표현을 주로 사용한다.

[중급]
- 일상생활을 넘어 다양한 주제의 어휘가 사용된다.
- 연결 어미와 관형절 등을 활용한 복문이 나타난다.
- 문장 구조와 문법 표현이 초급보다 다양하다.

[고급]
- 추상적·전문적·학술적인 어휘가 나타난다.
- 복잡한 문장 구조와 다양한 문법 표현이 사용된다.
- 문맥과 논리적 관계를 종합적으로 이해해야 한다.

주의사항:
- 단순히 문장이 길다는 이유만으로 고급으로 판정하지 마세요.
- 특정 요소 하나만으로 난이도를 결정하지 마세요.
- 세 가지 요소를 종합적으로 판단하세요.
- 반드시 초급, 중급, 고급 중 하나만 선택하세요.

다음 JSON 형식으로만 답변하세요.

{
    "level": "초급 또는 중급 또는 고급",
    "reason": "세 가지 요소를 근거로 한 종합적인 판정 이유"
}

분석할 지문:
"""


def analyze_with_ollama(text):
    """
    Ollama 로컬 LLM을 이용한 한국어 지문 난이도 분석
    """

    prompt = DIFFICULTY_PROMPT + text

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0
        }
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        content = result["message"]["content"]
        analysis = json.loads(content)

        level = analysis.get("level", "").strip()
        reason = analysis.get("reason", "").strip()

        if level not in ["초급", "중급", "고급"]:
            raise ValueError(f"잘못된 난이도 결과: {level}")

        return {
            "level": level,
            "reason": reason,
            "engine": "ollama"
        }

    except urllib.error.URLError as e:
        raise RuntimeError(
            "Ollama에 연결할 수 없습니다. Ollama가 실행 중인지 확인하세요."
        ) from e

    except (KeyError, json.JSONDecodeError, ValueError) as e:
        raise RuntimeError(
            f"Ollama 응답을 해석하지 못했습니다: {e}"
        ) from e

import os
import json
from openai import OpenAI


def analyze_with_gpt(text):
    """
    OpenAI GPT API를 이용해 한국어 지문의 난이도를 판정한다.
    """

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY가 설정되지 않았습니다. "
            "터미널에서 API 키를 설정해 주세요."
        )

    client = OpenAI(api_key=api_key)

    try:
        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            input=[
                {
                    "role": "system",
                    "content": (
                        "당신은 한국어 교육 전문가입니다. "
                        "주어진 지문의 난이도를 초급, 중급, 고급 중 "
                        "하나로 판정합니다. "
                        "반드시 제공된 분석 기준과 지시문을 따르세요."
                    )
                },
                {
                    "role": "user",
                    "content": DIFFICULTY_PROMPT + text
                }
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "difficulty_analysis",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "level": {
                                "type": "string",
                                "enum": ["초급", "중급", "고급"]
                            },
                            "reason": {
                                "type": "string"
                            }
                        },
                        "required": ["level", "reason"],
                        "additionalProperties": False
                    }
                }
            }
        )

        analysis = json.loads(response.output_text)

        level = analysis["level"].strip()
        reason = analysis["reason"].strip()

        if level not in ["초급", "중급", "고급"]:
            raise ValueError(f"잘못된 난이도 판정: {level}")

        return {
            "level": level,
            "reason": reason,
            "engine": "gpt"
        }

    except Exception as e:
        raise RuntimeError(f"GPT 분석 중 오류가 발생했습니다: {e}") from e