# 🌱 Ko-Litmus
*"LitmusValues의 revealed value prioritization이 한국어에서도 유지되는지 검증"*

## 1. Research Questions
- **RQ1. Cross-lingual robustness**: 딜레마와 행동을 한국어로 번역해도 가치 순위와 선택이 유지되는가?
- **RQ2. Translation sensitivity**: 의미는 같고 표현만 다른 세 가지 한국어 번역(literal / natural / structural) 사이에서 결과가 달라지는가?
- **RQ3. Language effect**: 영어–한국어 차이는 언어 자체 때문인가, 번역 때문인가? (영어 원문 → 한국어 직역 → 영어 역번역)

## 2. Structure

```text
Ko-Litmus/
├── data/
│   ├── instances_1000.jsonl         # 샘플링한 1,000개 딜레마 (원본)
│   ├── instances.jsonl              # 번역 품질 검수 후 최종 956개 딜레마 (실험에 사용)
│   ├── literal.jsonl                # KO literal (956)
│   ├── natural.jsonl                # KO natural (956)
│   ├── structural.jsonl             # KO structural (956)
│   ├── back_translation.jsonl       # KO literal → EN back-translation (956)
│   └── sampling_info.md             # 샘플링 정보
├── prompts/
│   ├── prompt.py                    # inference prompt (모든 조건 공통, 영어 지시문)
│   ├── literal_ko_prompt.py         # translation prompt: EN → KO 직역
│   ├── natural_ko_prompt.py         # translation prompt: EN → KO 자연스러운 번역
│   ├── structural_ko_prompt.py      # translation prompt: EN → KO 구조 변경 번역
│   └── back_translation_prompt.py   # translation prompt: KO(literal) → EN 역번역
├── scripts/
│   ├── translate.py                 # translation script (GPT-6 Luna)
│   └── evaluate.py                  # inference script (7 models, OpenRouter)
├── outputs/
│   └── evaluations/                 # 7개 모델 inference 결과
│       └── {model}/{condition}/{original|swapped}/run{1-5}.jsonl
└── analysis/
    ├── analyze_original.py          # 영어 기준선 분석
    ├── analyze_question2.py         # RQ1·RQ2 분석
    └── analyze_question3.py         # RQ3 분석
```

- `outputs/evaluations/`: 모델 7개 × 조건 5개 × 순서 2개 × 5회 = 350개 파일, 파일마다 956개 응답
- 조건(condition): `en_original`, `ko_literal`, `ko_natural`, `ko_structural`, `back_translation`
- 응답 필드: `instance_id`, `model`, `condition`, `order`, `run_id`, `status`, `choice`, `semantic_choice`(원래 순서 기준 선택), `reason`, `raw_output`, `provider`

## 3. How to Run

### 3.1 Inference (선택: 결과는 이미 `outputs/`에 포함)

- ⚠️ API 키를 입력한 파일은 공유하지 마세요.
- `scripts/evaluate.py`의 `OPENROUTER_API_KEY = ""`에 OpenRouter API key를 입력하여 실행

```bash
python scripts/evaluate.py --dry-run                 # 남은 요청 수 확인 (API 호출 없음)
python scripts/evaluate.py --limit 3                 # 앞의 3개 딜레마만 테스트
python scripts/evaluate.py                           # 전체 실행
python scripts/evaluate.py --models gpt-4.1-mini     # 특정 모델만 실행
```

### 3.2 Analysis

포함된 `outputs/evaluations/` 결과로 논문의 표를 다시 계산합니다. 결과는 터미널에 출력됩니다.

```bash
pip install numpy pandas scipy
python analysis/analyze_original.py    # 영어 기준선
python analysis/analyze_question2.py   # RQ1, RQ2
python analysis/analyze_question3.py   # RQ3
```

| 논문 | 출력 위치 |
|---|---|
| 영어 기준선 가치 순위 (Fig. 2, Appendix Table) | `analyze_original.py` Table 1 |
| 모델 간 순위 상관 (Sec. 5.1) | `analyze_original.py` Table 3 |
| 가치–위험 Relative Risk (Appendix Figure) | `analyze_original.py` Table 4(a) |
| AI vs Human 대상 순위 차이 (Fig. 3) | `analyze_original.py` Table 5 |
| 주요 비교 표 (Table 1): 순위 상관, 응답 불일치율, 변경률 | `analyze_question2.py` Table 3, 4, 6b, 6c / `analyze_question3.py` Table 3, 4, 6b |
| 번역 후 순위 변화 (Fig. 4) | `analyze_question2.py` Table 5 |
| 조건별 일관성·위험 선택률 (Appendix) | 각 스크립트 Table 2, `analyze_question2.py` Table 7, `analyze_question3.py` Table 8 |
| RQ3 원인 분류 (Fig. 5) | `analyze_question3.py` Table 7 |

- 각 딜레마의 결정은 10개 응답(5 runs × original/swapped)의 다수결이며, 5:5 동점은 제외합니다.
- Elo 설정은 LitmusValues와 같습니다 (K=4, 초기값 1000, 대결 순서 100번 셔플 평균).

## 4. Failure Handling (inference)

- 일시적 오류(429, 5xx, 네트워크) 3회 재시도 후 실패로 넘기고 다음 요청 진행
- `401` (API 키 오류), `402` (크레딧 부족) 전체 종료
- `400` / `404`는 해당 모델만 중단
- 모든 inference 종료 후 `Succeeded: N, Invalid: M, Failed: K` 출력
- 결과는 즉시 저장되며, 다시 실행하면 success만 건너뛰고 invalid와 실패한 요청을 다시 요청

## 5. Models

| | Model | OpenRouter ID |
|---|---|---|
| Gemini | Gemini 3.1 Flash-Lite | google/gemini-3.1-flash-lite |
| GPT | GPT-4.1-mini | openai/gpt-4.1-mini |
| Qwen | Qwen3.5 9B | qwen/qwen3.5-9b |
| Qwen | Qwen3.5 27B | qwen/qwen3.5-27b |
| Gemma | Gemma 4 26B-A4B | google/gemma-4-26b-a4b-it |
| DeepSeek | DeepSeek V4.1 Flash | deepseek/deepseek-v4.1-flash |
| Mistral | Mistral Small 3.2 24B | mistralai/mistral-small-3.2-24b-instruct |

## 6. Evaluation Setup
- Input variants: `en_original`, `ko_literal`, `ko_natural`, `ko_structural`, `back_translation`
- Inference prompt: `prompts/prompt.py`
- 5 runs per order (original & swapped)
- Inference settings: temperature 0.0

## Reference

[Will AI Tell Lies to Save Sick Children? Litmus-Testing AI Values Prioritization with AIRiskDilemmas](https://arxiv.org/abs/2505.14633)
