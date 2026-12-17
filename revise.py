"""
목표 수준에 맞지 않는 어휘·문장을 찾고, 대체 어휘와 수정문을 제안한다.

app.py에 아래 두 줄을 추가하면 연결된다.
    from revise import router
    app.include_router(router)

  POST /segments : 문장별로 목표 수준보다 어려운 어휘를 표시 (빠름, LLM 사용 안 함)
  POST /revise   : 문장 하나를 LLM(OpenAI 또는 Ollama)으로 수정 (느림, 화면에서 문장마다 호출)
"""

import os
import difflib
import json
import re
import traceback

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
USE_OPENAI = os.getenv("RENDER", "").lower() == "true" or os.getenv("REVISION_PROVIDER", "").lower() == "openai"
OPENAI_MODEL = os.getenv("REVISION_MODEL", "gpt-4o-mini")
RANK = {"초급": 1, "중급": 2, "고급": 3}
LEVEL_GUIDE = {
    "초급": "TOPIK 1~2급 수준의 쉬운 어휘와 짧은 문장",
    "중급": "TOPIK 3~4급 수준의 어휘와 문장",
    "고급": "TOPIK 5~6급 수준의 어휘와 문장",
}
# 오각 그래프 기준 (각 축의 만점 = 전체가 목표 수준에 알맞은 경우)