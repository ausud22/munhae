
import ollama

print("로컬 LLM 테스트를 시작합니다.")

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "system",
            "content": (
                "너는 한국어 학습자의 어휘 난이도를 분석하는 전문가다. "
                "단어의 의미와 문맥을 고려해 설명한다."
            )
        },
        {
            "role": "user",
            "content": (
                "단어: 가독성\n"
                "문맥: 가독성 진단 공식은 내포문과 "
                "중첩문의 구문 복잡도를 반영합니다.\n"
                "이 단어를 초급, 중급, 고급 중 하나로 판단하고 "
                "판단 근거를 설명해 줘."
            )
        }
    ]
)

print("\n[LLM 분석 결과]")
print(response.message.content)

