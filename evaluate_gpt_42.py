from pathlib import Path
import time

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

from llm_analyzer import analyze_with_gpt


BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "한국어_지문_난이도_검증_엑셀양식.xlsx"
OUTPUT_FILE = BASE_DIR / "42개_GPT_분석결과.xlsx"

SHEET_NAME = "지문별 분석"


def main():
    wb = load_workbook(INPUT_FILE)
    ws = wb[SHEET_NAME]

    # 첫 번째 행에서 열 이름 확인
    headers = {
        cell.value: cell.column
        for cell in ws[1]
        if cell.value is not None
    }

    passage_col = headers["지문 원문"]
    grade_col = headers["기준 등급"]

    # GPT 결과 열 추가
    result_headers = [
        "GPT 판정 등급",
        "GPT 판정 이유",
        "GPT 정답 여부",
        "GPT 분석 시간(초)",
        "분석 오류"
    ]

    result_cols = {}

    for header in result_headers:
        if header in headers:
            col = headers[header]
        else:
            col = ws.max_column + 1
            ws.cell(row=1, column=col, value=header)

        result_cols[header] = col

    total = 0
    correct = 0
    failed = 0
    grade_stats = {
        "초급": {"total": 0, "correct": 0},
        "중급": {"total": 0, "correct": 0},
        "고급": {"total": 0, "correct": 0}
    }

    print("GPT 42개 지문 분석을 시작합니다.")
    print("---------------------------------")

    for row in range(2, ws.max_row + 1):
        passage = ws.cell(row=row, column=passage_col).value
        reference = ws.cell(row=row, column=grade_col).value

        if not passage or not reference:
            continue

        total += 1
        reference = str(reference).strip()

        print(f"\n[{total}/42] GPT 분석 중...")

        start_time = time.time()

        try:
            result = analyze_with_gpt(str(passage))
            elapsed = round(time.time() - start_time, 2)

            predicted = result["level"]
            reason = result["reason"]

            is_correct = predicted == reference

            if is_correct:
                correct += 1

            if reference in grade_stats:
                grade_stats[reference]["total"] += 1

                if is_correct:
                    grade_stats[reference]["correct"] += 1

            ws.cell(
                row=row,
                column=result_cols["GPT 판정 등급"],
                value=predicted
            )

            ws.cell(
                row=row,
                column=result_cols["GPT 판정 이유"],
                value=reason
            )

            ws.cell(
                row=row,
                column=result_cols["GPT 정답 여부"],
                value="정답" if is_correct else "오답"
            )

            ws.cell(
                row=row,
                column=result_cols["GPT 분석 시간(초)"],
                value=elapsed
            )

            ws.cell(
                row=row,
                column=result_cols["분석 오류"],
                value=""
            )

            print(
                f"기준: {reference} / GPT: {predicted} / "
                f"{'정답' if is_correct else '오답'} / {elapsed}초"
            )

        except Exception as e:
            failed += 1

            ws.cell(
                row=row,
                column=result_cols["분석 오류"],
                value=str(e)
            )

            print(f"분석 실패: {e}")

        # 분석 결과를 매 지문마다 저장해 중간 종료에 대비
        wb.save(OUTPUT_FILE)

    # 요약 시트 생성 또는 초기화
    summary_name = "GPT 분석 요약"

    if summary_name in wb.sheetnames:
        del wb[summary_name]

    summary = wb.create_sheet(summary_name)

    summary_data = [
        ["항목", "결과"],
        ["전체 지문", total],
        ["분석 완료", total - failed],
        ["정답 지문", correct],
        ["분석 실패", failed],
        [
            "정확도",
            f"{correct / (total - failed) * 100:.2f}%"
            if total > failed else "계산 불가"
        ],
        [],
        ["기준 등급", "전체 개수", "정답 개수", "등급별 정확도"]
    ]

    for grade, stats in grade_stats.items():
        accuracy = (
            stats["correct"] / stats["total"] * 100
            if stats["total"] > 0 else 0
        )

        summary_data.append([
            grade,
            stats["total"],
            stats["correct"],
            f"{accuracy:.2f}%"
        ])

    for row_data in summary_data:
        summary.append(row_data)

    # 표 서식
    for cell in summary[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(
            fill_type="solid",
            fgColor="4472C4"
        )

    for cell in summary[8]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(
            fill_type="solid",
            fgColor="4472C4"
        )

    for row in summary.iter_rows():
        for cell in row:
            cell.alignment = Alignment(
                vertical="center",
                wrap_text=True
            )

    summary.column_dimensions["A"].width = 22
    summary.column_dimensions["B"].width = 18
    summary.column_dimensions["C"].width = 18
    summary.column_dimensions["D"].width = 22

    # 결과 열 너비 조정
    for header, col in result_cols.items():
        ws.column_dimensions[
            ws.cell(row=1, column=col).column_letter
        ].width = 35 if "이유" in header or "오류" in header else 20

    wb.save(OUTPUT_FILE)

    accuracy = correct / (total - failed) * 100 if total > failed else 0

    print("\n=================================")
    print("GPT 분석 완료")
    print("=================================")
    print(f"전체 지문: {total}개")
    print(f"분석 완료: {total - failed}개")
    print(f"정답 지문: {correct}개")
    print(f"분석 실패: {failed}개")
    print(f"정확도: {accuracy:.2f}%")
    print(f"\n결과 파일: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()