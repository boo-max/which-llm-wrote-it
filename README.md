# 답변을 쓴 모델을 알려 주는 웹 시스템 (Claude, GPT, Gemini)

한국어 글을 붙여 넣으면 Claude, GPT, Gemini 가운데 누가 썼을 가능성이 높은지와 그 근거를 보여 줍니다. LMArena의 실제 사용자 대화에서 세 모델의 한국어 답변을 1,000개씩 뽑아 학습했습니다.

## 화면에 나오는 것

- **첫 번째 판단 (TF-IDF와 로지스틱 회귀):** 세 모델의 확률, 판단을 기호, 조사와 어미, 글 길이로 나눠 각각 어느 모델을 가리키는지 보여 주는 막대, 판단에 영향을 준 기호와 이모지 형광펜, 세 모델의 평균과 비교한 표
- **두 번째 판단 (KoELECTRA):** 세 모델의 확률. 아래 4번 학습을 한 경우에만 나옵니다.

글 속 링크 주소는 지우고 분석합니다. 주소에 들어 있는 회사 이름만 보고 맞히는 것을 막기 위해서입니다.

## 1. 설치

Python 3.12에서 확인했습니다.

```bash
git clone https://github.com/boo-max/which-llm-wrote-it.git
cd which-llm-wrote-it
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS, Linux
pip install -r requirements.txt
```

아래 명령은 모두 저장소 최상위 폴더에서 실행합니다.

## 2. 학습 데이터 만들기

Hugging Face의 [lmarena-ai/arena-human-preference-140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k)를 내려받아 한국어 답변을 뽑습니다. 계정이나 로그인은 필요 없습니다. 데이터 라이선스 때문에 가공한 데이터는 저장소에 넣지 않았습니다.

```bash
python scripts/extract_korean_arena.py      # 한국어 대화 추출: data/arena_ko.jsonl
python scripts/build_balanced_dataset.py    # 모델별 1,000개씩 뽑기: data/arena_ko_balanced.jsonl
python scripts/tokenize_dataset.py          # 형태소 분석: data/arena_ko_balanced_tokenized.jsonl
```

## 3. 실행

```bash
python scripts/web_app.py
```

브라우저에서 http://127.0.0.1:7860 을 열고 글을 붙여 넣은 뒤 '분석하기' 버튼을 누릅니다. 서버를 켤 때 분류기를 새로 학습하므로 처음 몇 초는 기다려야 합니다. 끌 때는 터미널에서 `Ctrl+C`를 누릅니다.

## 4. KoELECTRA 학습 (선택)

모델 파일이 약 430MB라 저장소에 올리지 않았습니다. 아래 명령으로 학습하면 `data/model/`에 저장되고, 웹 시스템을 다시 켜면 두 번째 판단이 함께 나옵니다. GPU에서 10분 안팎이 걸립니다. CPU로는 너무 오래 걸리므로 GPU가 없으면 Google Colab의 무료 GPU를 쓰면 됩니다. GPU에서는 PyTorch를 [공식 안내](https://pytorch.org/get-started/locally/)에 따라 CUDA 버전으로 바꿔 설치합니다.

```bash
python scripts/finetune_koelectra.py --data data/arena_ko_balanced_tokenized.jsonl --drop-bold --run-folds 0 --save-model --out data
```

- `--drop-bold`: 굵은 글씨 기호 `**`를 지우고 학습합니다. 이 기호가 많으면 Gemini로 판단하는 경향이 강해서입니다.
- `--run-folds 0`: 정확도 검증을 건너뛰고 모델만 저장합니다. 이 옵션을 빼면 5겹 교차검증 정확도를 먼저 잽니다.

## 파일

| 파일 | 내용 |
|---|---|
| `scripts/web_app.py` | 분석 서버 (첫 번째 판단 학습, 근거 계산, KoELECTRA 확률) |
| `scripts/web_page.html` | 화면 |
| `scripts/finetune_koelectra.py` | KoELECTRA 학습 |
| `scripts/extract_korean_arena.py`, `build_balanced_dataset.py`, `tokenize_dataset.py` | 학습 데이터 만들기 |
| `scripts/model_vendor.py`, `config.py`, `preprocess.py` | 위 파일들이 같이 쓰는 모델 이름 규칙, 설정, 형태소 분석 |

## 데이터 출처

lmarena-ai, [arena-human-preference-140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k), Hugging Face, 2025. 사용자 질문은 CC BY 4.0이고, 모델 답변은 각 모델 회사의 이용 약관을 따릅니다.

## 라이선스

코드는 [MIT License](LICENSE)입니다.
