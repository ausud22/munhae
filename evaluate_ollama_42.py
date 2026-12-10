
import time
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

from llm_analyzer import analyze_with_ollama


# =====================================
# 1. 파일 경로 설정
# =====================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "한국어_지문_난이도_검증_엑셀양식.xlsx"
OUTPUT_FILE = BASE_DIR / "42개_Ollama_분석결과.xlsx"

SHEET_NAME = "지문별 분석"


# =====================================
# 2. 엑셀 파일 불러오기
# =====================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"입력 엑셀 파일을 찾을 수 없습니다: {INPUT_FILE}"
    )

wb = load_workbook(INPUT_FILE)
ws = wb[SHEET_NAME]

headers = {
    ws.cell(row=1, column=col).value: col
    for col in range(1, ws.max_column + 1)
}

TEXT_COL = headers["지문 원문"]
ANSWER_COL = headers["기준 등급"]


# =====================================
# 3. 결과 열 준비
# =====================================

result_columns = [
    "Ollama 판정 등급",
    "Ollama 판정 이유",
    "Ollama 정답 여부",
    "Ollama 분석 시간(초)",
    "분석 오류"
]

for name in result_columns:
    if name not in headers:
        new_col = ws.max_column + 1
        ws.cell(row=1, column=new_col).value = name
        headers[name] = new_col

LEVEL_COL = headers["Ollama 판정 등급"]
REASON_COL = headers["Ollama 판정 이유"]
CORRECT_COL = headers["Ollama 정답 여부"]
TIME_COL = headers["Ollama 분석 시간(초)"]
ERROR_COL = headers["분석 오류"]


# =====================================
# 4. 42개 지문 분석
# =====================================

records = []

for row in range(2, ws.max_row + 1):

    passage_id = ws.cell(row=row, column=1).value
    passage = ws.cell(row=row, column=TEXT_COL).value
    answer = ws.cell(row=row, column=ANSWER_COL).value

    if not passage:
        continue

    if answer not in ["초급", "중급", "고급"]:
        print(f"[건너뜀] {passage_id}: 기준 등급 확인 필요")
        continue

    print(f"\n[{len(records) + 1}/42] {passage_id} 분석 중...")

    start_time = time.perf_counter()

    try:
        result = analyze_with_ollama(passage)

        elapsed = time.perf_counter() - start_time

        predicted = result["level"]
        reason = result["reason"]

        is_correct = predicted == answer

        ws.cell(row=row, column=LEVEL_COL).value = predicted
        ws.cell(row=row, column=REASON_COL).value = reason
        ws.cell(row=row, column=CORRECT_COL).value = (
            "정답" if is_correct else "오답"
        )
        ws.cell(row=row, column=TIME_COL).value = round(elapsed, 2)
        ws.cell(row=row, column=ERROR_COL).value = None

        records.append({
            "id": passage_id,
            "answer": answer,
            "predicted": predicted,
            "correct": is_correct,
            "time": elapsed
        })

        print(f"정답 등급: {answer}")
        print(f"Ollama 판정: {predicted}")
        print(f"결과: {'정답' if is_correct else '오답'}")
        print(f"소요 시간: {elapsed:.2f}초")

    except Exception as e:

        elapsed = time.perf_counter() - start_time

        ws.cell(row=row, column=LEVEL_COL).value = None
        ws.cell(row=row, column=REASON_COL).value = None
        ws.cell(row=row, column=CORRECT_COL).value = "분석 실패"
        ws.cell(row=row, column=TIME_COL).value = round(elapsed, 2)
        ws.cell(row=row, column=ERROR_COL).value = str(e)

        print(f"[오류] {passage_id}: {e}")


# =====================================
# 5. 정확도 계산
# =====================================

total_count = sum(
    1 for row in range(2, ws.max_row + 1)
    if ws.cell(row=row, column=TEXT_COL).value
    and ws.cell(row=row, column=ANSWER_COL).value in ["초급", "중급", "고급"]
)

completed_count = len(records)
correct_count = sum(r["correct"] for r in records)
error_count = total_count - completed_count

if error_count == 0 and total_count > 0:
    accuracy = correct_count / total_count * 100
else:
    accuracy = None


# =====================================
# 6. 등급별 결과 계산
# =====================================

level_results = []

for level in ["초급", "중급", "고급"]:

    level_records = [
        r for r in records if r["answer"] == level
    ]

    level_total = len(level_records)
    level_correct = sum(r["correct"] for r in level_records)

    level_accuracy = (
        level_correct / level_total * 100
        if level_total > 0 else 0
    )

    level_results.append([
        level,
        level_total,
        level_correct,
        round(level_accuracy, 2)
    ])


# =====================================
# 7. 요약 시트 생성
# =====================================

if "Ollama 분석 요약" in wb.sheetnames:
    del wb["Ollama 분석 요약"]

summary = wb.create_sheet("Ollama 분석 요약")

summary.append(["평가 항목", "결과"])
summary.append(["전체 지문 수", total_count])
summary.append(["분석 완료 지문 수", completed_count])
summary.append(["분석 실패 지문 수", error_count])
summary.append(["정답 지문 수", correct_count])

summary.append([
    "정확도",
    round(accuracy, 2) if accuracy is not None else "오류 확인 후 재실행 필요"
])

summary.append([])
summary.append(["등급", "전체 지문 수", "정답 지문 수", "등급별 정확도(%)"])

for item in level_results:
    summary.append(item)

summary.append([])
summary.append(["정확도 계산식"])
summary.append(["정확도 = (옳게 분석한 지문 / 전체 지문) × 100"])

summary.column_dimensions["A"].width = 30
summary.column_dimensions["B"].width = 35
summary.column_dimensions["C"].width = 20
summary.column_dimensions["D"].width = 25

for cell in summary[1]:
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor="365F91")

for row in summary.iter_rows():
    for cell in row:
        cell.alignment = Alignment(
            vertical="center",
            wrap_text=True
        )


# =====================================
# 8. 결과 저장
# =====================================

for cell in ws[1]:
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor="365F91")
    cell.alignment = Alignment(
        vertical="center",
        wrap_text=True
    )

wb.save(OUTPUT_FILE)

print("\n=================================")
print("Ollama 분석 완료")
print("=================================")
print(f"전체 지문: {total_count}개")
print(f"분석 완료: {completed_count}개")
print(f"정답 지문: {correct_count}개")
print(f"분석 실패: {error_count}개")

if accuracy is not None:
    print(f"정확도: {accuracy:.2f}%")
else:
    print("정확도: 분석 실패 건 확인 후 재실행 필요")

print(f"\n결과 파일: {OUTPUT_FILE}")
