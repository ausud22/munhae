from vocabulary_evaluator import evaluate_alternatives

result = evaluate_alternatives(
    sentence="합격 소식을 듣고 매우 기뻤다.",
    original_word="기쁘다",
    candidates=["즐겁다", "행복하다", "신나다"],
    target_level="초급"
)

print("\n===== 대체어휘 평가 결과 =====")

for item in result["evaluations"]:
    print(f"\n대체어휘: {item['candidate']}")
    print(f"항목별 점수: {item['scores']}")
    print(f"총점: {item['total_score']}/8")
    print(f"판정: {item['verdict']}")
    print(f"평가 근거: {item['reason']}")
