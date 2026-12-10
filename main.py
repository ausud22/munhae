import re
from pathlib import Path

import pandas as pd
from kiwipiepy import Kiwi

BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "data" / "한국어학습용어휘목록.xls"
CSV_PATH = BASE_DIR / "분석결과.csv"

kiwi = Kiwi()

GRADE_MAP = {
    "A": "초급",
    "B": "중급",
    "C": "고급",
    "초급": "초급",
    "중급": "중급",
    "고급": "고급",
}

CONTENT_TAGS = {
    "NNG", "NNP", "NNB", "NNBC",
    "NR", "NP",
    "VV", "VA", "VX", "VCP", "VCN",
    "XR", "XPN", "XSN", "XSV", "XSA",
    "MAG", "MAJ",
}

PARTICLES = sorted([
    "으로부터", "에게서", "한테서", "으로써", "으로서",
    "에서는", "에게는", "한테는", "으로는",
    "까지도", "에서만", "으로도", "에게도",
    "부터", "까지", "처럼", "보다", "마다",
    "에게", "한테", "에서", "으로", "로서", "로써",
    "은", "는", "이", "가", "을", "를",
    "과", "와", "의", "도", "만", "로",
    "께", "에", "랑", "며", "든",
], key=len, reverse=True)

ADVANCED_PATTERNS = [
    "가독성", "내포문", "중첩문", "구문",
    "복잡도", "추상성", "상호작용", "인과관계",
    "음운론", "형태론", "통사론", "의미론",
    "담화", "구조", "복합", "중첩", "내포",
    "추론", "분석", "진단", "변수", "알고리즘",
]

ADVANCED_SUFFIXES = [
    "학", "론", "성", "주의", "주의적",
    "화", "도", "법", "체계", "구조",
]

INTERMEDIATE_PATTERNS = [
    "과정", "기준", "개념", "방법", "현상",
    "환경", "문화", "사회", "영향", "형태",
    "내용", "문제", "관계", "기능", "특성",
    "원인", "결과", "조건", "효과", "목적",
]

INTERMEDIATE_SUFFIXES = [
    "관계", "과정", "방식", "현상", "기준",
    "자료", "환경", "개념", "적", "력",
]


# 어휘 사전 호출
def normalize_word(word):
    """표제어의 원래 번호(예: 먹다01)를 보존한다."""
    return str(word).strip()


def get_base_word(word):
    """먹다01, 먹다02를 검색할 때 사용할 공통 표제어를 만든다."""
    return re.sub(r"\d+$", "", normalize_word(word))


def load_vocabulary():
    if not EXCEL_PATH.exists():
        raise FileNotFoundError(
            f"어휘 목록 파일을 찾을 수 없습니다.\n{EXCEL_PATH}"
        )

    df = pd.read_excel(EXCEL_PATH)

    required_columns = {"단어", "품사", "풀이", "등급"}
    if not required_columns.issubset(df.columns):
        raise ValueError(
            "엑셀 파일에 '단어', '품사', '풀이', '등급' 열이 필요합니다."
        )

    vocabulary = {}

    for _, row in df.iterrows():
        if pd.isna(row["단어"]) or pd.isna(row["등급"]):
            continue

        headword = normalize_word(row["단어"])
        base_word = get_base_word(headword)
        grade = GRADE_MAP.get(str(row["등급"]).strip())

        if not base_word or not grade:
            continue

        entry = {
            "headword": headword,
            "base_word": base_word,
            "pos": "" if pd.isna(row["품사"]) else str(row["품사"]).strip(),
            "meaning": "" if pd.isna(row["풀이"]) else str(row["풀이"]).strip(),
            "grade": grade,
        }

        vocabulary.setdefault(base_word, []).append(entry)

    entry_count = sum(len(entries) for entries in vocabulary.values())
    print(
        f"어휘 사전 로드 완료: {entry_count}개 항목 "
        f"({len(vocabulary)}개 기본 표제어)"
    )
    return vocabulary


vocab_dict = load_vocabulary()



def clean_word(word):
    """문장부호를 제거한다."""
    return re.sub(r"^[^\w가-힣]+|[^\w가-힣]+$", "", word)


def get_morphemes(word):
    return kiwi.tokenize(clean_word(word))


def morpheme_text(tokens):
    return " + ".join(
        f"{token.form}/{token.tag}"
        for token in tokens
    )



def split_sentences(text):
    """입력 텍스트를 문장 단위로 분리한다."""

    sentences = re.split(
        r"(?<=[.!?。！？])\s+|\n+",
        text.strip()
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def is_complex_sentence(sentence):
    """
    형태소 분석 결과를 바탕으로 복문 여부를 임시 추정한다.

    EC: 연결 어미
    ETM: 관형형 전성 어미
    ETN: 명사형 전성 어미

    해당 태그가 있으면 복문 후보로 판정한다.
    이 방식은 1차 규칙이며, 정확한 통사 구조 분석은 아니다.
    """

    tokens = kiwi.tokenize(sentence)

    print(f"\n문장: {sentence}")
    print("형태소 분석 결과:")

    for token in tokens:
        print(f"{token.form} / {token.tag}")

    clause_tags = {"EC", "ETM", "ETN"}

    return any(
        token.tag in clause_tags
        for token in tokens
    )



def analyze_sentence_structure(text):
    """전체 텍스트의 문장 수와 복문 수를 계산한다."""

    sentences = split_sentences(text)

    complex_sentences = [
        sentence
        for sentence in sentences
        if is_complex_sentence(sentence)
    ]

    total_count = len(sentences)
    complex_count = len(complex_sentences)

    complex_ratio = (
        complex_count / total_count
        if total_count > 0
        else 0
    )

    return {
        "total_sentences": total_count,
        "complex_sentences": complex_count,
        "complex_ratio": complex_ratio,
        "complex_sentence_list": complex_sentences,
    }


def is_complex_sentence_v2(sentence):
    """
    절 연결·전성 어미와 서술어 개수를 함께 고려하는 복문 판별 방식.
    """

    tokens = kiwi.tokenize(sentence)

    clause_tags = {"EC", "ETM", "ETN"}
    predicate_tags = {"VV", "VA", "VCP", "VCN"}

    has_clause_marker = any(
        token.tag in clause_tags
        for token in tokens
    )

    predicate_count = sum(
        1 for token in tokens
        if token.tag in predicate_tags
    )

    return has_clause_marker and predicate_count >= 2


def analyze_sentence_structure_v2(text):
    """개선된 복문 판별 방식으로 문장 구조를 분석한다."""

    sentences = split_sentences(text)

    complex_sentences = [
        sentence
        for sentence in sentences
        if is_complex_sentence_v2(sentence)
    ]

    total_count = len(sentences)
    complex_count = len(complex_sentences)

    complex_ratio = (
        complex_count / total_count
        if total_count > 0
        else 0
    )

    return {
        "total_sentences": total_count,
        "complex_sentences": complex_count,
        "complex_ratio": complex_ratio,
        "complex_sentence_list": complex_sentences,
    }


# 전체점수 계산

def calculate_difficulty_score(text, structure):
    # 문장 분리
    sentences = split_sentences(text)
    total_sentences = len(sentences)

    # X1: 복잡한 문장 비율
    x1 = min(structure["complex_ratio"], 1)

    # X2: 평균 어절 지표
    total_eojeols = sum(
        len(sentence.split()) for sentence in sentences
    )

    average_eojeols = (
        total_eojeols / total_sentences
        if total_sentences > 0 else 0
    )

    x2 = min(average_eojeols / 30, 1)

    # 형태소 분석
    tokens = kiwi.tokenize(text)

    # 용언 개수
    predicate_tags = {"VV", "VA", "VCP", "VCN"}
    predicate_count = sum(
        1 for token in tokens
        if token.tag in predicate_tags
    )

    # 어미 종류별 개수
    ec_count = sum(
        1 for token in tokens if token.tag == "EC"
    )

    etm_count = sum(
        1 for token in tokens if token.tag == "ETM"
    )

    etn_count = sum(
        1 for token in tokens if token.tag == "ETN"
    )

    ef_count = sum(
        1 for token in tokens if token.tag == "EF"
    )

    ep_count = sum(
        1 for token in tokens if token.tag == "EP"
    )

    ending_count = (
        ec_count + etm_count + etn_count
        + ef_count + ep_count
    )

    # X3: 연결어미와 관형형 전성어미 중심 지표
    x3 = (
        min((ec_count + etm_count) / (2 * predicate_count), 1)
        if predicate_count > 0 else 0
    )

    # 실험용 가중치
    score = 100 * (
        0.3 * x1 +
        0.2 * x2 +
        0.5 * x3
    )

    # 난이도 등급
    if score < 40:
        level = "초급"
    elif score < 70:
        level = "중급"
    else:
        level = "고급"

    return {
        "total_sentences": total_sentences,
        "total_eojeols": total_eojeols,
        "average_eojeols": average_eojeols,
        "predicate_count": predicate_count,
        "ending_count": ending_count,
        "ec_count": ec_count,
        "etm_count": etm_count,
        "etn_count": etn_count,
        "ef_count": ef_count,
        "ep_count": ep_count,
        "x1": x1,
        "x2": x2,
        "x3": x3,
        "score": score,
        "level": level
    }




def remove_particle(word):
    """
    어절 끝에 붙은 조사를 제거한다.
    한 글자 단어도 사전 검색 후보로 허용한다.
    """

    for particle in PARTICLES:
        if (
            word.endswith(particle)
            and len(word) > len(particle)
        ):
            candidate = word[:-len(particle)]

            if candidate in vocab_dict:
                return candidate

    return word



def choose_dictionary_entry(base_word, context_text=""):
    """
    동일한 기본 표제어의 여러 사전 항목 중
    문맥에 맞는 항목을 선택한다.

    뜻풀이에 명사가 명시되어 있으면 문맥 속 명사와 비교하고,
    '~'로 표시된 일반적인 빈칸은 포괄적인 의미로 처리한다.
    """

    entries = vocab_dict.get(get_base_word(base_word), [])

    if not entries:
        return None

    if len(entries) == 1:
        return dict(entries[0])

    context_tokens = kiwi.tokenize(context_text)

    context_nouns = {
        token.form
        for token in context_tokens
        if token.tag in {"NNG", "NNP", "NNB"}
    }

    best_entry = None
    best_score = float("-inf")

    for entry in entries:
        meaning = entry["meaning"]

        meaning_tokens = kiwi.tokenize(meaning)

        meaning_nouns = {
            token.form
            for token in meaning_tokens
            if token.tag in {"NNG", "NNP", "NNB"}
        }

        score = 0

        if meaning_nouns:
            matched_nouns = context_nouns & meaning_nouns

            if matched_nouns:
                score += 10 * len(matched_nouns)
            else:
                score -= 10

        else:
            score += 1

        if score > best_score:
            best_score = score
            best_entry = entry

    if best_entry is None:
        best_entry = dict(entries[0])
        best_entry["selection_note"] = (
            "문맥 단서가 부족하여 사전 첫 항목을 임시 선택"
        )
    else:
        best_entry = dict(best_entry)

        if best_score >= 10:
            best_entry["selection_note"] = (
                "문맥 속 명사와 뜻풀이의 핵심 명사가 일치하여 선택"
            )
        elif best_score >= 1:
            best_entry["selection_note"] = (
                "명시적인 명사 단서가 없어 일반적인 뜻풀이를 선택"
            )
        else:
            best_entry["selection_note"] = (
                "일치하는 문맥 단서가 부족하여 임시 선택"
            )

    return best_entry



def find_dictionary_word(word, tokens, context_text=""):
    """
    원문 어절과 형태소를 이용해 기본 표제어를 찾고,
    중복 의미가 있으면 주변 문맥으로 사전 항목을 선택한다.
    """

    surface = clean_word(word)

    candidate = remove_particle(surface)
    base_candidate = get_base_word(candidate)

    if base_candidate in vocab_dict:
        return choose_dictionary_entry(base_candidate, context_text)

    content_tokens = [
        token for token in tokens
        if token.tag in CONTENT_TAGS
    ]

    if not content_tokens:
        return None

    forms = [token.form for token in content_tokens]
    candidates = ["".join(forms)]

    last_tag = content_tokens[-1].tag

    if last_tag in {
        "VV", "VA", "VX", "XSV", "XSA", "VCP", "VCN"
    }:
        candidates.append("".join(forms) + "다")

    for token in content_tokens:
        if token.tag in {"VV", "VA"}:
            candidates.append(token.form + "다")

    has_copula = any(token.tag in {"VCP", "VCN"} for token in tokens)

    if has_copula:
        for token in content_tokens:
            if token.tag in {"NNG", "NNP", "NNB", "NP"}:
                candidates.append(token.form)

    for item in sorted(set(candidates), key=len, reverse=True):
        base_item = get_base_word(item)

        if base_item in vocab_dict:
            return choose_dictionary_entry(base_item, context_text)

    for token in tokens:
        if token.tag in {"NP", "NR"}:
            base_item = get_base_word(token.form)
            if base_item in vocab_dict:
                return choose_dictionary_entry(base_item, context_text)

    return None



def estimate_lemma(word, tokens):
    """
    사전에 없는 어휘의 대표 형태를 추정한다.
    사전 등급을 새로 만들어 내는 함수는 아니다.
    """

    surface = clean_word(word)

    candidate = remove_particle(surface)

    if get_base_word(candidate) in vocab_dict:
        return candidate

    if tokens:
        last = tokens[-1]

        if last.tag in {
            "JKS", "JKC", "JKO", "JKB", "JKG",
            "JX", "JC"
        }:
            content = [
                token.form for token in tokens[:-1]
                if token.tag in CONTENT_TAGS
            ]

            if content:
                return "".join(content)

    for particle in PARTICLES:
        if surface.endswith(particle) and len(surface) > len(particle):
            surface = surface[:-len(particle)]
            break

    if surface.endswith("습니다"):
        surface = surface[:-3]

    if surface.endswith("ㅂ니다"):
        surface = surface[:-3]

    if surface.endswith("합니다"):
        surface = surface[:-3] + "하다"

    if surface.endswith("됩니다"):
        surface = surface[:-3] + "되다"

    return surface or clean_word(word)



def estimate_grade_by_rules(lemma, tokens):
    """
    사전에 없는 어휘에만 적용한다.

    공식 등급이 아니라 형태와 어휘 구성에 기반한
    규칙 기반 추정치이다.
    """

    word = lemma.strip()
    reasons = []

    score = 1
    reasons.append("사전 미등재 어휘이므로 기본 점수 적용")

    if any(pattern in word for pattern in ADVANCED_PATTERNS):
        score += 3
        reasons.append("전문적·추상적 어휘 패턴 포함")

    if any(
        word.endswith(suffix)
        for suffix in ADVANCED_SUFFIXES
    ):
        score += 2
        reasons.append("전문 어휘에서 자주 나타나는 접미 요소 포함")

    if any(pattern in word for pattern in INTERMEDIATE_PATTERNS):
        score += 1
        reasons.append("일반적인 학습·사회 주제 어휘 패턴 포함")

    if any(
        word.endswith(suffix)
        for suffix in INTERMEDIATE_SUFFIXES
    ):
        score += 1
        reasons.append("중급 후보 접미 요소 포함")

    if len(word) >= 5:
        score += 1
        reasons.append("어휘 길이가 긴 편임")

    content_count = sum(
        token.tag in CONTENT_TAGS
        for token in tokens
    )

    if content_count >= 2:
        score += 1
        reasons.append("내용 형태소가 여러 개 결합함")

    if score >= 4:
        grade = "고급"
    elif score >= 2:
        grade = "중급"
    else:
        grade = "초급"

    confidence = min(0.90, 0.50 + 0.08 * len(reasons))

    return {
        "grade": grade,
        "confidence": round(confidence, 2),
        "reason": "; ".join(reasons),
        "score": score,
    }



def analyze_text(text):
    results = []

    sentences = split_sentences(text)

    for sentence in sentences:
        eojeols = sentence.split()

        for eojeol in eojeols:
            tokens = get_morphemes(eojeol)
            morphs = morpheme_text(tokens)

            context_text = sentence

            dictionary_entry = find_dictionary_word(
                eojeol,
                tokens,
                context_text
            )

            if dictionary_entry:
                selected_headword = dictionary_entry["headword"]

                results.append({
                    "word": eojeol,
                    "search_word": selected_headword,
                    "display_word": selected_headword,
                    "morphemes": morphs,
                    "grade": dictionary_entry["grade"],
                    "status": "사전 등재",
                    "grade_source": "사전",
                    "part_of_speech": dictionary_entry["pos"],
                    "meaning": dictionary_entry["meaning"],
                    "ai_lemma": "",
                    "confidence": "",
                    "ai_reason": dictionary_entry.get(
                        "selection_note",
                        "사전 항목 선택"
                    ),
                    "rule_score": "",
                })

            else:
                lemma = estimate_lemma(eojeol, tokens)
                rule_result = estimate_grade_by_rules(lemma, tokens)

                results.append({
                    "word": eojeol,
                    "search_word": "",
                    "display_word": lemma,
                    "morphemes": morphs,
                    "grade": rule_result["grade"],
                    "status": "규칙 기반 추정",
                    "grade_source": "규칙 기반 추정",
                    "part_of_speech": "",
                    "meaning": "",
                    "ai_lemma": lemma,
                    "confidence": rule_result["confidence"],
                    "ai_reason": rule_result["reason"],
                    "rule_score": rule_result["score"],
                })

    return results




def print_report(results):
    print("\n" + "=" * 80)
    print("한국어 어휘 난이도 분석 결과")
    print("=" * 80)

    for item in results:
        print(f"\n원문 어휘: {item['word']}")
        print(f"형태소: {item['morphemes']}")
        print(f"표제어: {item['display_word']}")
        print(f"등급: {item['grade']}")
        print(f"판정 출처: {item['grade_source']}")

        if item.get("part_of_speech"):
            print(f"품사: {item['part_of_speech']}")
        if item.get("meaning"):
            print(f"선택된 뜻풀이: {item['meaning']}")

        if item["grade_source"] == "규칙 기반 추정":
            print(f"규칙 점수: {item['rule_score']}")
            print(f"참고 지표: {item['confidence']}")
            print(f"추정 근거: {item['ai_reason']}")

    total = len(results)

    print("\n" + "=" * 60)
    print("어휘 등급별 통계")
    print("=" * 60)
    print(f"분석 어절 수: {total}개")

    for grade in ["초급", "중급", "고급"]:
        items = [
            item for item in results
            if item["grade"] == grade
        ]

        ratio = len(items) / total * 100 if total else 0

        print(
            f"{grade}: {len(items)}개 ({ratio:.1f}%)"
        )

        print(
            "   ",
            ", ".join(item["word"] for item in items)
        )

    print("\n판정 출처별 통계")

    for source in ["사전", "규칙 기반 추정"]:
        count = sum(
            item["grade_source"] == source
            for item in results
        )

        print(f"{source}: {count}개")



def save_results(results):
    df = pd.DataFrame(results)

    df.to_csv(
        CSV_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\nCSV 저장 완료: {CSV_PATH}")



if __name__ == "__main__":

    print("=" * 60)
    print("한국어 읽기 자료 어휘 난이도 분석 프로그램")
    print("=" * 60)

    # 현재 테스트 문장
    text = "친구와 함께 밥을 먹었습니다. 귀를 먹었습니다."

    print("\n[분석할 원문]")
    print(text)

    # 어휘 난이도 분석
    results = analyze_text(text)

    print_report(results)
    save_results(results)

    # 문장 구조 분석
    structure = analyze_sentence_structure(text)

    print("\n" + "=" * 60)
    print("문장 구조 분석 결과")
    print("=" * 60)

    print(f"전체 문장 수: {structure['total_sentences']}개")
    print(f"복문 수: {structure['complex_sentences']}개")
    print(f"복문 비율: {structure['complex_ratio']:.2f}")

    print("\n[복문으로 판정된 문장]")
    for sentence in structure["complex_sentence_list"]:
        print("-", sentence)

    # 계산
    difficulty = calculate_difficulty_score(text, structure)

    print("\n" + "=" * 60)
    print("전체 텍스트 난이도 분석 결과")
    print("=" * 60)

    print(f"전체 문장 수: {difficulty['total_sentences']}개")
    print(f"전체 어절 수: {difficulty['total_eojeols']}개")
    print(f"평균 문장 길이: {difficulty['average_eojeols']:.2f}개")
    print(f"용언 수: {difficulty['predicate_count']}개")
    print(f"어미 수: {difficulty['ending_count']}개")

    print("\n[난이도 지표]")
    print(f"복문 비율 (X1): {difficulty['x1']:.2f}")
    print(f"평균 어절 수 지표 (X2): {difficulty['x2']:.2f}")
    print(f"어미 복잡도 지표 (X3): {difficulty['x3']:.2f}")

    print("\n[최종 결과]")
    print(f"난이도 점수: {difficulty['score']:.2f}점")
    print(f"난이도 등급: {difficulty['level']}")

    print("\n프로그램 실행이 완료되었습니다.")
