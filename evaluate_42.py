
import pandas as pd
import numpy as np
from itertools import product


# ==========================================
# 1. 데이터 불러오기
# ==========================================

INPUT_FILE = "42개_새공식_검증결과.xlsx"
OUTPUT_FILE = "42개_가중치_최적화_결과.xlsx"

df = pd.read_excel(INPUT_FILE)

required_columns = [
    "등급",
    "새로운_X1",
    "새로운_X2",
    "새로운_X3"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"엑셀에 '{col}' 열이 없습니다.")

df = df.dropna(subset=required_columns).reset_index(drop=True)

X = df[
    ["새로운_X1", "새로운_X2", "새로운_X3"]
].to_numpy(dtype=float)

labels = df["등급"].astype(str).str.strip().to_numpy()

level_order = ["초급", "중급", "고급"]

if not set(labels).issubset(set(level_order)):
    raise ValueError("등급 열에 초급, 중급, 고급 이외의 값이 있습니다.")

n = len(df)


# ==========================================
# 2. 평가 함수
# ==========================================

def predict_level(score, beginner_cut, advanced_cut):

    if score < beginner_cut:
        return "초급"

    elif score < advanced_cut:
        return "중급"

    else:
        return "고급"


def calculate_metrics(actual, predicted):

    accuracy = np.mean(actual == predicted)

    f1_scores = []

    for level in level_order:

        tp = sum(
            (actual == level) & (predicted == level)
        )

        fp = sum(
            (actual != level) & (predicted == level)
        )

        fn = sum(
            (actual == level) & (predicted != level)
        )

        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0
        )

        f1_scores.append(f1)

    macro_f1 = np.mean(f1_scores)

    return accuracy, macro_f1


# ==========================================
# 3. 가중치 및 기준점 후보 생성
# ==========================================

weight_candidates = []

# 0.05 단위로 가중치 탐색
steps = np.arange(0, 1.001, 0.05)

for w1 in steps:
    for w2 in steps:

        w3 = round(1 - w1 - w2, 2)

        if w3 < 0 or w3 > 1:
            continue

        weight_candidates.append(
            (round(w1, 2), round(w2, 2), w3)
        )


threshold_candidates = []

for beginner_cut in range(25, 65, 5):

    for advanced_cut in range(50, 90, 5):

        if advanced_cut >= beginner_cut + 10:

            threshold_candidates.append(
                (beginner_cut, advanced_cut)
            )


# ==========================================
# 4. 학습 데이터에서 최적 조합 탐색
# ==========================================

def find_best_parameters(train_X, train_y):

    best_accuracy = -1
    best_f1 = -1
    best_distance = float("inf")
    best_parameters = None

    for weights in weight_candidates:

        weights_array = np.array(weights)

        scores = 100 * np.dot(
            train_X,
            weights_array
        )

        for beginner_cut, advanced_cut in threshold_candidates:

            predictions = np.array([
                predict_level(
                    score,
                    beginner_cut,
                    advanced_cut
                )
                for score in scores
            ])

            accuracy, macro_f1 = calculate_metrics(
                train_y,
                predictions
            )

            # 현재 공식과 가까운 조합을 동률일 때 우선
            distance = (
                abs(weights[0] - 0.3)
                + abs(weights[1] - 0.2)
                + abs(weights[2] - 0.5)
                + abs(beginner_cut - 40) / 100
                + abs(advanced_cut - 70) / 100
            )

            if (
                accuracy > best_accuracy
                or (
                    accuracy == best_accuracy
                    and macro_f1 > best_f1
                )
                or (
                    accuracy == best_accuracy
                    and macro_f1 == best_f1
                    and distance < best_distance
                )
            ):

                best_accuracy = accuracy
                best_f1 = macro_f1
                best_distance = distance

                best_parameters = {
                    "w1": weights[0],
                    "w2": weights[1],
                    "w3": weights[2],
                    "beginner_cut": beginner_cut,
                    "advanced_cut": advanced_cut,
                    "train_accuracy": accuracy,
                    "train_macro_f1": macro_f1
                }

    return best_parameters


# ==========================================
# 5. LOOCV 교차 검증
# ==========================================

cv_predictions = []
cv_scores = []
fold_parameters = []

print("LOOCV 검증 시작...")
print(f"전체 지문 수: {n}개")

for i in range(n):

    # 하나의 지문을 검증용으로 제외
    train_indices = [
        j for j in range(n) if j != i
    ]

    train_X = X[train_indices]
    train_y = labels[train_indices]

    test_X = X[i]

    # 나머지 지문으로 최적 가중치 탐색
    params = find_best_parameters(
        train_X,
        train_y
    )

    weights = np.array([
        params["w1"],
        params["w2"],
        params["w3"]
    ])

    # 제외했던 지문 예측
    score = 100 * np.dot(test_X, weights)

    prediction = predict_level(
        score,
        params["beginner_cut"],
        params["advanced_cut"]
    )

    cv_scores.append(score)
    cv_predictions.append(prediction)

    fold_parameters.append(params)

    print(
        f"{i + 1}/{n} 완료: "
        f"실제={labels[i]}, "
        f"예측={prediction}, "
        f"점수={score:.2f}"
    )


# ==========================================
# 6. 현재 공식과 교차 검증 비교
# ==========================================

current_weights = np.array([0.3, 0.2, 0.5])

current_scores = 100 * np.dot(
    X,
    current_weights
)

current_predictions = np.array([
    predict_level(score, 40, 70)
    for score in current_scores
])

current_accuracy, current_f1 = calculate_metrics(
    labels,
    current_predictions
)

cv_predictions = np.array(cv_predictions)

cv_accuracy, cv_f1 = calculate_metrics(
    labels,
    cv_predictions
)


# ==========================================
# 7. 전체 데이터 기준 최종 후보 탐색
# ==========================================

final_params = find_best_parameters(X, labels)

final_weights = np.array([
    final_params["w1"],
    final_params["w2"],
    final_params["w3"]
])

final_scores = 100 * np.dot(
    X,
    final_weights
)

final_predictions = np.array([
    predict_level(
        score,
        final_params["beginner_cut"],
        final_params["advanced_cut"]
    )
    for score in final_scores
])

final_accuracy, final_f1 = calculate_metrics(
    labels,
    final_predictions
)


# ==========================================
# 8. 결과 데이터 정리
# ==========================================

result_df = df.copy()

result_df["실제등급"] = labels

result_df["현재공식_점수"] = current_scores
result_df["현재공식_판정"] = current_predictions

result_df["교차검증_점수"] = cv_scores
result_df["교차검증_판정"] = cv_predictions

result_df["교차검증_일치"] = (
    labels == cv_predictions
)

result_df["전체데이터_최적공식_점수"] = final_scores
result_df["전체데이터_최적공식_판정"] = final_predictions


# ==========================================
# 9. 최적화 결과 요약
# ==========================================

summary_df = pd.DataFrame({

    "항목": [
        "전체 지문 수",
        "현재 공식 가중치 X1",
        "현재 공식 가중치 X2",
        "현재 공식 가중치 X3",
        "현재 공식 판정 기준",
        "현재 공식 정확도(%)",
        "현재 공식 Macro F1",
        "LOOCV 최적화 정확도(%)",
        "LOOCV 최적화 Macro F1",
        "최종 후보 X1 가중치",
        "최종 후보 X2 가중치",
        "최종 후보 X3 가중치",
        "최종 후보 초급 기준",
        "최종 후보 고급 기준",
        "전체 데이터 적합 정확도(%)",
        "전체 데이터 적합 Macro F1"
    ],

    "결과": [
        n,
        0.3,
        0.2,
        0.5,
        "40점 / 70점",
        round(current_accuracy * 100, 2),
        round(current_f1, 4),
        round(cv_accuracy * 100, 2),
        round(cv_f1, 4),
        final_params["w1"],
        final_params["w2"],
        final_params["w3"],
        final_params["beginner_cut"],
        final_params["advanced_cut"],
        round(final_accuracy * 100, 2),
        round(final_f1, 4)
    ]
})


# ==========================================
# 10. 지문별 교차 검증 가중치 기록
# ==========================================

parameter_df = pd.DataFrame(fold_parameters)


# ==========================================
# 11. 엑셀 저장
# ==========================================

with pd.ExcelWriter(OUTPUT_FILE) as writer:

    result_df.to_excel(
        writer,
        sheet_name="지문별 검증 결과",
        index=False
    )

    summary_df.to_excel(
        writer,
        sheet_name="최적화 요약",
        index=False
    )

    parameter_df.to_excel(
        writer,
        sheet_name="교차검증별 가중치",
        index=False
    )


# ==========================================
# 12. 결과 출력
# ==========================================

print("\n================================")
print("가중치 최적화 완료")
print("================================")

print("\n[현재 공식]")
print("가중치: 0.3 / 0.2 / 0.5")
print(f"정확도: {current_accuracy * 100:.2f}%")
print(f"Macro F1: {current_f1:.4f}")

print("\n[LOOCV 최적화 검증]")
print(f"정확도: {cv_accuracy * 100:.2f}%")
print(f"Macro F1: {cv_f1:.4f}")

print("\n[전체 데이터로 찾은 최종 후보]")
print(
    f"가중치: "
    f"{final_params['w1']} / "
    f"{final_params['w2']} / "
    f"{final_params['w3']}"
)

print(
    f"판정 기준: "
    f"초급 {final_params['beginner_cut']}점 미만 / "
    f"고급 {final_params['advanced_cut']}점 이상"
)

print(f"전체 데이터 적합 정확도: {final_accuracy * 100:.2f}%")

print("\n결과 파일:", OUTPUT_FILE)
print("================================")
