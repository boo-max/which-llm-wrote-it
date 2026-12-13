"""분석 결과를 직접 써 보는 웹 시스템. 한국어 글을 넣으면 Claude, GPT, Gemini 중 누가 썼을지 확률과 근거를 보여 준다.
근거: 판단을 세 덩어리(서식 기호와 이모지 / 조사와 어미 같은 말투 표현 / 글 길이)로 나눠 각각 어느 모델을 가리키는지,
서식 기호와 이모지 형광펜, 말투 지표 비교.
조사, 어미는 하나씩 떼어 보면 방향이 실제 빈도와 자주 어긋나서(자주 나오는 245개 중 58%만 일치) 개별로 보여 주지 않는다.

모델: 보고서 3.1과 같은 TF-IDF + 로지스틱 회귀를 한국어 3,000개 답변 전체로 학습 (앱 시작 때 몇 초).
보고서와 다른 점 (근거를 말투로만 설명하려고):
  1) 명사, 동사 같은 내용 단어는 빼고 어미, 조사, 기호 같은 말투 단서만 씀
  2) 절편(기본값)을 빼서 확률이 글 속 단서만으로 정해지게 함
  3) 이모지는 종류와 상관없이 하나로 묶음
  4) 글 길이(로그)를 특징으로 추가. TF-IDF는 길이를 지워 버리기 때문
  5겹 교차검증 정확도: 보고서 방식 85.3%, 이 방식 85.4%
두 번째 판단 (선택): data/model/ 이 있으면 finetune_koelectra.py로 학습한 KoELECTRA의 확률도 보여 준다.
  폴더가 없으면 이 부분만 빠진다.
화면: web_page.html. 이 파일은 그 페이지와 분석 API(/api/analyze)만 제공한다.
실행: 저장소 폴더에서  python scripts/web_app.py  ->  브라우저에서 http://127.0.0.1:7860
"""
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import json

from config import SEED
from preprocess import strip_code_blocks, tokenize

DATA = Path(__file__).resolve().parents[1] / "data" / "arena_ko_balanced_tokenized.jsonl"  # tokenize_dataset.py가 만든 파일
_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
# 서식 규칙: 글머리표, 굵은 글씨, 제목, 이모지 (보고서와 같음)
FORMAT_CHECKS = {
    "bullet": lambda s: any(m in s for m in ("•", "\n- ", "\n* ")),
    "bold": lambda s: "**" in s,
    "header": lambda s: "#" in s,
    "emoji": lambda s: bool(_EMOJI_RE.search(s)),
}


def classify_ending(ending: str) -> str | None:
    """'-습니다'류는 formal, '-요', '-죠'는 casual, 나머지는 판단하지 않음"""
    if re.search(r"(습니다|ㅂ니다|습니까|ㅂ니까)$", ending):
        return "formal"
    if re.search(r"(요|죠)$", ending):
        return "casual"
    return None


def load_records():
    return [json.loads(line) for line in open(DATA, encoding="utf-8")]

PAGE = Path(__file__).resolve().parent / "web_page.html"
NAMES = {"anthropic": "Claude", "openai": "GPT", "google": "Gemini"}
ORDER = ["Claude", "GPT", "Gemini"]  # 화면에 보이는 순서 (보고서와 같음)
FORMAT_LABELS = {"bullet": "글머리표", "bold": "굵은 글씨 (**)", "header": "제목 (#)", "emoji": "이모지"}
TOP_HIGHLIGHTS = 15  # 형광펜을 칠할 기호 종류 수 상한 (기여가 큰 순)
MIN_CONTRIB = 0.1   # 이보다 기여가 작은 단서는 보여 주지 않음 (학습 답변 속 단어의 상위 10% 남짓)
WEAK_PROBA = 0.5     # 1위 확률이 이보다 낮으면 판단 보류 안내
LEN_CENTER = 6.8     # log(글자 수)의 기준점 (약 900자). 이보다 짧으면 음수, 길면 양수
# 내용 단어 품사(Kiwi 태그): 일반명사, 고유명사, 수사, 동사, 형용사, 관형사, 어근, 외국어, 한자, 숫자
CONTENT_TAGS = {"NNG", "NNP", "NR", "VV", "VA", "MM", "XR", "SL", "SH", "SN"}
# 대화체 반말 종결어미 (소설 지문의 '-다'는 제외)
CHAT_BANMAL = re.compile(r"^(어|아|야|지|네|구나|군|ᆯ게|자|니|냐)$")
EMOJI = "이모지/W_EMOJI"
MD_URL = re.compile(r"\]\(https?://[^)\s]*\)")  # [제목](주소)의 주소 부분
URL = re.compile(r"https?://\S+")


def norm(token: str) -> str:
    """이모지는 종류(😊, 🎉 등 177종)와 상관없이 하나로 묶음. 따로 세면 GPT의 이모지 습관이 흩어져 약해짐"""
    return EMOJI if token.endswith("/W_EMOJI") else token


def style_only(tokens: list[str]) -> list[str]:
    return [norm(t) for t in tokens if t.rsplit("/", 1)[-1] not in CONTENT_TAGS]


def is_symbol(token: str) -> bool:
    tag = token.rsplit("/", 1)[-1]
    return tag.startswith("S") or tag == "W_EMOJI"


def len_feature(n_chars: int) -> float:
    return np.log(n_chars + 1) - LEN_CENTER


def formal_ratio(endings_list) -> float | None:
    """'-습니다'나 '-요'로 끝나는 문장 가운데 '-습니다'의 비율 (보고서 3.2.3과 같은 정의)"""
    styles = [classify_ending(e) for endings in endings_list for e in endings]
    formal, casual = styles.count("formal"), styles.count("casual")
    return formal / (formal + casual) if formal + casual else None


def banmal_ratio(endings_list) -> float | None:
    """종결어미 가운데 대화체 반말 어미('-어', '-지', '-구나' 등)의 비율"""
    endings = [e for es in endings_list for e in es]
    return sum(bool(CHAT_BANMAL.match(e)) for e in endings) / len(endings) if endings else None


def pct(v):
    return "해당 없음" if v is None else f"{v:.0%}"


# ---------- 학습 (앱 시작 때 한 번) ----------
records = load_records()
lengths = [len(strip_code_blocks(r["response"]).strip()) for r in records]  # 토큰도 코드 블록을 뺀 글에서 뽑았음
vectorizer = TfidfVectorizer(analyzer=lambda t: t, min_df=3)
X = hstack([vectorizer.fit_transform([style_only(r["tokens"]) for r in records]),
            csr_matrix([[len_feature(n)] for n in lengths])]).tocsr()
clf = LogisticRegression(max_iter=3000, random_state=SEED, fit_intercept=False).fit(X, [r["vendor"] for r in records])
CLASSES = [NAMES[c] for c in clf.classes_]
VOCAB = vectorizer.vocabulary_
# 각 특징이 모델 쪽을 가리키는 정도: 계수에서 세 모델 평균을 뺀 값. 마지막 열은 길이
_push = clf.coef_ - clf.coef_.mean(axis=0)
PUSH, LEN_PUSH = _push[:, :len(VOCAB)], _push[:, len(VOCAB)]
SHORT_MODEL, LONG_MODEL = CLASSES[LEN_PUSH.argmin()], CLASSES[LEN_PUSH.argmax()]
SYMBOL_COLS = np.array([is_symbol(k) for k, _ in sorted(VOCAB.items(), key=lambda kv: kv[1])])

# 근거 비교용 모델별 지표 (학습 데이터에서 계산)
by_vendor = defaultdict(list)
for r, n in zip(records, lengths):
    by_vendor[NAMES[r["vendor"]]].append((r, n))
REF = {}
for name, rows in by_vendor.items():
    rs = [r for r, _ in rows]
    REF[name] = {
        "len": np.median([n for _, n in rows]),
        "formal": formal_ratio([r["endings"] for r in rs]),
        "banmal": banmal_ratio([r["endings"] for r in rs]),
        **{k: np.mean([f(r["response"]) for r in rs]) for k, f in FORMAT_CHECKS.items()},
    }


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# ---------- 두 번째 판단: KoELECTRA (모델 폴더가 있을 때만) ----------
KOE_DIR = Path(__file__).resolve().parents[1] / "data" / "model"
KOE_BUDGET = 510  # 512 토큰에서 [CLS], [SEP]를 뺀 만큼만 읽음

koe_model = None
if KOE_DIR.exists():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from finetune_koelectra import LABELS as KOE_LABELS, clean as koe_clean  # 학습 때와 같은 전처리

    koe_tok = AutoTokenizer.from_pretrained(KOE_DIR)
    koe_model = AutoModelForSequenceClassification.from_pretrained(KOE_DIR).eval()
    KOE_CLASSES = [NAMES[v] for v in KOE_LABELS]
    KOE_DROP_BOLD = getattr(koe_model.config, "drop_bold", False)  # --drop-bold로 학습했으면 ** 지우고 판단


def koe_logprobs(texts: list[str]) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 8):
            enc = koe_tok([koe_clean(t, KOE_DROP_BOLD) for t in texts[i:i + 8]], truncation=True, max_length=KOE_BUDGET + 2,
                          padding=True, return_tensors="pt")
            out.append(torch.log_softmax(koe_model(**enc).logits, -1).numpy())
    return np.concatenate(out)


def analyze_koe(text: str) -> dict:
    proba = dict(zip(KOE_CLASSES, np.exp(koe_logprobs([text])[0])))
    return {"proba": [{"name": c, "p": float(proba[c])} for c in ORDER]}


def analyze(text: str) -> dict:
    # 학습 때처럼 코드 블록은 뺌. 링크 주소도 뺌: 말투와 상관없고, images.openai.com처럼 회사 이름이 들어 있으면
    # KoELECTRA가 그 글자만 보고 판단함 (ChatGPT 이미지 링크가 든 글이 주소를 지우자 GPT 93%에서 Gemini 80%로 바뀜)
    text = URL.sub("", MD_URL.sub("]", strip_code_blocks(text or ""))).strip()
    if not text:
        return {"error": "글을 넣어 주세요."}

    toks = tokenize(text)
    keys = [norm(f"{t.form}/{t.tag}") for t in toks]
    x_tok = vectorizer.transform([style_only(keys)])
    x = hstack([x_tok, csr_matrix([[len_feature(len(text))]])]).tocsr()
    proba = {c: float(p) for c, p in zip(CLASSES, clf.predict_proba(x)[0])}

    # 단서별 기여 = 이 글에서의 TF-IDF 값 x 모델 쪽을 가리키는 정도. 가장 크게 가리키는 모델에 배정
    row = x_tok.toarray()[0]
    contrib = {}
    for k in set(keys):
        j = VOCAB.get(k)
        if j is not None:
            s = row[j] * PUSH[:, j]
            if s.max() >= MIN_CONTRIB:
                contrib[k] = (s.max(), CLASSES[s.argmax()])
    ranked = sorted(contrib.items(), key=lambda kv: -kv[1][0])

    # 형광펜: 기호와 이모지만. 하나만 있어도 눈으로 확인할 수 있는 단서라서
    marks = dict([kv for kv in ranked if is_symbol(kv[0])][:TOP_HIGHLIGHTS])
    labels = [None] * len(text)
    for t, k in zip(toks, keys):
        if k in marks:
            for i in range(t.start, t.start + t.len):
                labels[i] = labels[i] or marks[k][1]
    spans = []
    for ch, lab in zip(text, labels):
        if spans and spans[-1][1] == lab:
            spans[-1][0] += ch
        else:
            spans.append([ch, lab])

    # 판단을 세 덩어리로 나눔. 세 덩어리 점수를 더하면 최종 점수와 같고, 덩어리마다 확률로 바꿔 방향과 세기를 보여 줌
    lf = len_feature(len(text))
    groups = [
        ("문장부호, 서식 기호, 이모지", PUSH[:, SYMBOL_COLS] @ row[SYMBOL_COLS], "마침표, 쉼표, **, #, 번호, 이모지 같은 기호를 모두 합친 결과예요."),
        ("조사와 어미 같은 말투 표현", PUSH[:, ~SYMBOL_COLS] @ row[~SYMBOL_COLS], "조사, 어미 하나하나가 아니라 수백 가지 표현의 쓰임새를 합친 패턴이에요."),
        ("글 길이", LEN_PUSH * lf, f"이 글은 {len(text):,}자예요. 짧은 글일수록 {SHORT_MODEL}, 긴 글일수록 {LONG_MODEL} 쪽으로 봐요."),
    ]
    breakdown = []
    for label, z, note in groups:
        p = dict(zip(CLASSES, softmax(np.asarray(z, dtype=float))))
        breakdown.append({"label": label, "note": note, "probs": [{"name": c, "p": float(p[c])} for c in ORDER]})

    # 말투 지표: 이 글 vs 모델별 값
    endings = [[t.form for t in toks if t.tag == "EF"]]
    metrics = [
        ["길이 (글자 수, 모델은 중앙값)", f"{len(text):,}"] + [f"{REF[c]['len']:,.0f}" for c in ORDER],
        ["'-습니다' 비율 ('-요' 대비)", pct(formal_ratio(endings))] + [pct(REF[c]["formal"]) for c in ORDER],
        ["반말 어미 비율", pct(banmal_ratio(endings))] + [pct(REF[c]["banmal"]) for c in ORDER],
    ] + [
        [FORMAT_LABELS[k], "있음" if f(text) else "없음"] + [pct(REF[c][k]) for c in ORDER]
        for k, f in FORMAT_CHECKS.items()
    ]
    return {
        "proba": [{"name": c, "p": proba[c]} for c in ORDER],
        "breakdown": breakdown,
        "spans": spans,
        "has_marks": bool(marks),
        "metrics": metrics,
        "weak": len(toks) < 50 or max(proba.values()) < WEAK_PROBA,
        "koelectra": analyze_koe(text) if koe_model else None,
    }


app = FastAPI()


class Req(BaseModel):
    text: str


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE.read_text(encoding="utf-8")


@app.post("/api/analyze")
def api_analyze(req: Req):
    return analyze(req.text)


if __name__ == "__main__":
    print("http://127.0.0.1:7860 을 브라우저에서 여세요. 끌 때는 Ctrl+C")
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")
