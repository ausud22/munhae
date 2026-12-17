from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from main import (
    analyze_text,
    analyze_sentence_structure_v2,
    calculate_difficulty_score,
)

from llm_analyzer import analyze_with_ollama

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI()

from revise import router
app.include_router(router)

class AnalyzeRequest(BaseModel):
    text: str
    target_level: str = "초급"
    analysis_mode: str = "rule"

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)

@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")

@app.post("/analyze")
def analyze(request: AnalyzeRequest):

    text = request.text
    results = analyze_text(text)

    structure = analyze_sentence_structure_v2(text)

    analysis_mode = request.analysis_mode

    if analysis_mode == "rule":

        difficulty = calculate_difficulty_score(
            text,
            structure
        )

        difficulty["engine"] = "rule"

    elif analysis_mode == "ollama":

        try:
            llm_result = analyze_with_ollama(text)
            difficulty = {
                "score": None,
                "level": llm_result["level"],
                "reason": llm_result["reason"],
                "engine": "ollama",
                "total_sentences": structure.get("total_sentences", 0),
                "total_eojeols": structure.get("total_eojeols", 0),
                "average_eojeols": structure.get("average_eojeols", 0),
                "ending_count": structure.get("ending_count", 0),
                "predicate_count": structure.get("predicate_count", 0),
            }

        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Ollama 분석 오류: {str(e)}"
            )

    else:
        raise HTTPException(
            status_code=400,
            detail="지원하지 않는 분석 방식입니다."
        )

    grade_order = {
        "초급": 1,
        "중급": 2,
        "고급": 3
    }

    target_level = request.target_level

    if target_level not in grade_order:
        target_level = "초급"

    target_rank = grade_order[target_level]

    updated_results = []

    for item in results:
        result = dict(item)

        word_grade = str(result.get("grade", "")).strip()

        if word_grade in grade_order:
            word_rank = grade_order[word_grade]

            result["is_above_target"] = (
                word_rank > target_rank
            )
        else:
            result["is_above_target"] = None

        updated_results.append(result)

    difficult_words = [
        item["display_word"]
        if item.get("display_word")
        else item.get("word", "")
        for item in updated_results
        if item["is_above_target"] is True
    ]

    # 분석 결과 전달
    return {
        "target_level": target_level,
        "analysis_mode": analysis_mode,
        "results": updated_results,
        "difficult_words": difficult_words,
        "difficult_count": len(difficult_words),

        # 전체 결과
        "difficulty": difficulty,

        # 문장 구조 분석 결과
        "structure": structure
    }
