"""KoELECTRA 파인튜닝으로 Claude, GPT, Gemini 답변 구별 (finetune_koelectra_colab.ipynb의 서버용 .py 버전).

보고서 분류기(TF-IDF + 로지스틱 회귀)와 같은 데이터, 같은 5겹 분할(battle_id 기준 GroupKFold)로 정확도를 재고,
서식(글머리표, 굵은 글씨, 제목, 이모지)이 없는 답변에서의 정확도도 따로 출력한다.

입력: data/arena_ko_balanced_tokenized.jsonl 또는 분석데이터.zip 안의 한국어_분석용_3000.csv (내용과 순서가 같음)
출력: --out 폴더에 cv_predictions.csv(답변별 예측), results.txt(요약), --save-model이면 model/ 폴더

실행 예:
  python finetune_koelectra.py --data 한국어_분석용_3000.csv                 # 5겹 전체 (GPU에서 30분~1시간)
  python finetune_koelectra.py --data 한국어_분석용_3000.csv --run-folds 1   # 1겹만 (대략적인 정확도)
  python finetune_koelectra.py --data 한국어_분석용_3000.csv --sample 150 --max-len 64 --epochs 1 --run-folds 1  # 코드 확인용
  python finetune_koelectra.py --data 한국어_분석용_3000.csv --save-model   # 끝나고 전체 데이터로 학습한 모델도 저장
  python finetune_koelectra.py --data 한국어_분석용_3000.csv --run-folds 0 --save-model  # 교차검증 없이 웹 시스템용 모델만 저장
  python finetune_koelectra.py --data 한국어_분석용_3000.csv --drop-bold --out koelectra_nobold --save-model  # ** 지우고 학습
"""
import argparse
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup)

LABELS = ["anthropic", "google", "openai"]
NAMES = {"anthropic": "Claude", "google": "Gemini", "openai": "GPT"}
CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")  # 보고서 3.3과 같은 이모지 범위
TFIDF_ALL, TFIDF_PLAIN = "0.8530 ± 0.0156", "78.3%"           # 보고서 분류기, 같은 5겹 분할


def clean(text: str, drop_bold: bool = False) -> str:
    """코드 블록 제거(보고서와 같음). 이모지는 절반쯤이 KoELECTRA 사전에 없어 모두 '[이모지]'로 바꿈.
    drop_bold: 굵은 글씨 기호(**)를 지움. 이게 있으면 모델이 ** 개수만 보고 Gemini로 판단하는 경향이 강했음"""
    text = CODE_FENCE.sub("", text)
    if drop_bold:
        text = text.replace("**", "")
    return EMOJI.sub(" [이모지] ", text).strip()


def has_format(s: str) -> bool:
    """보고서와 같은 서식 규칙: 글머리표, 굵은 글씨, 제목, 이모지"""
    return any(m in s for m in ("•", "\n- ", "\n* ")) or "**" in s or "#" in s or bool(EMOJI.search(s))


def set_seed(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="arena_ko_balanced_tokenized.jsonl 또는 한국어_분석용_3000.csv 경로")
    ap.add_argument("--out", default="koelectra_out", help="결과 저장 폴더")
    ap.add_argument("--model", default="monologg/koelectra-base-v3-discriminator")
    ap.add_argument("--max-len", type=int, default=512, help="한 답변에서 읽을 최대 토큰 수 (512토큰은 약 1,000자)")
    ap.add_argument("--batch", type=int, default=16, help="GPU 메모리가 부족하면 8로")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--run-folds", type=int, default=5, help="앞에서부터 몇 겹만 돌릴지")
    ap.add_argument("--sample", type=int, default=0, help="코드 확인용: 답변 N개만 무작위로 써서 빠르게 실행")
    ap.add_argument("--save-model", action="store_true", help="교차검증 뒤 전체 데이터로 학습한 모델 저장")
    ap.add_argument("--drop-bold", action="store_true", help="굵은 글씨 기호(**)를 지우고 학습")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = dev == "cuda"  # GPU에서는 16비트 연산으로 빠르게
    print("장치:", torch.cuda.get_device_name(0) if use_amp else "CPU (GPU 없음: 실제 크기로는 하루 넘게 걸릴 수 있음)")

    # 데이터
    if args.data.endswith(".jsonl"):
        df = pd.read_json(args.data, lines=True, dtype={"battle_id": str})
    else:
        df = pd.read_csv(args.data, keep_default_na=False, dtype={"battle_id": str})
    if args.sample:
        df = df.sample(args.sample, random_state=0).reset_index(drop=True)
    y = df["vendor"].map(LABELS.index).to_numpy()
    plain = ~df["response"].map(has_format).to_numpy()
    print(df["vendor"].value_counts().to_dict(), "| 서식 없는 답변:", int(plain.sum()))

    # 토큰화
    tok = AutoTokenizer.from_pretrained(args.model)
    enc = tok([clean(t, args.drop_bold) for t in df["response"]], truncation=True, max_length=args.max_len)
    n_cut = sum(len(ids) == args.max_len for ids in enc["input_ids"])
    print(f"{args.max_len} 토큰에서 잘린 답변: {n_cut}개 ({n_cut / len(df):.0%})")
    collate = DataCollatorWithPadding(tok)

    def loader(idx, shuffle):
        items = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "labels": int(y[i])}
                 for i in idx]
        return DataLoader(items, batch_size=args.batch, shuffle=shuffle, collate_fn=collate)

    def train_model(train_idx):
        set_seed(args.seed)
        # ignore_mismatched_sizes: --model로 다른 분류 모델을 받아 쓸 때 분류층 크기가 달라도 새로 만들게 함
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=len(LABELS), ignore_mismatched_sizes=True).to(dev)
        data = loader(train_idx, shuffle=True)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        steps = len(data) * args.epochs
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        scaler = torch.amp.GradScaler(enabled=use_amp)
        model.train()
        for ep in range(args.epochs):
            for b in tqdm(data, desc=f"epoch {ep + 1}/{args.epochs}", leave=False):
                b = {k: v.to(dev) for k, v in b.items()}
                with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
                    loss = model(**b).loss
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
        return model

    @torch.no_grad()
    def predict(model, idx):
        model.eval()
        res = []
        for b in loader(idx, shuffle=False):
            b = {k: v.to(dev) for k, v in b.items() if k != "labels"}
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
                logits = model(**b).logits
            res.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(res)

    # 5겹 교차검증 (보고서와 같은 battle_id 단위 분할)
    proba = np.full((len(df), len(LABELS)), np.nan)
    fold_acc = []
    for f, (tr, te) in enumerate(GroupKFold(n_splits=args.folds).split(df, y, groups=df["battle_id"])):
        if f >= args.run_folds:
            break
        model = train_model(tr)
        proba[te] = predict(model, te)
        fold_acc.append((proba[te].argmax(1) == y[te]).mean())
        print(f"{f + 1}번째 겹: 정확도 {fold_acc[-1]:.4f}", flush=True)
        del model
        if use_amp:
            torch.cuda.empty_cache()

    if fold_acc:  # --run-folds 0(모델 저장만)이면 지난 결과 파일을 덮어쓰지 않음
        report(df, y, plain, proba, fold_acc, args, out)

    if args.save_model:
        model = train_model(np.arange(len(df)))
        model.config.drop_bold = args.drop_bold  # 웹 시스템가 같은 전처리를 하도록 설정 파일에 남김
        model.save_pretrained(out / "model")
        tok.save_pretrained(out / "model")
        print("모델 저장:", out / "model")


def report(df, y, plain, proba, fold_acc, args, out):
    done = ~np.isnan(proba[:, 0])
    pred = proba.argmax(1)
    ok = (pred == y) & done

    def acc(mask):
        m = mask & done
        return f"{ok[m].sum() / m.sum():.1%} (n={m.sum()})" if m.sum() else "-"

    lines = [
        f"전체 정확도: {np.mean(fold_acc):.4f} ± {np.std(fold_acc):.4f}  ({len(fold_acc)}겹)  | TF-IDF 보고서 {TFIDF_ALL}",
        f"서식 있는 답변: {acc(~plain)}",
        f"서식 없는 답변: {acc(plain)}  | TF-IDF 보고서 {TFIDF_PLAIN}",
        "",
    ] + [f"{NAMES[v]:7s} 전체 {acc(y == i)}, 서식 없는 답변 {acc((y == i) & plain)}" for i, v in enumerate(LABELS)]
    lines.append(f"\n설정: model={args.model} max_len={args.max_len} batch={args.batch} epochs={args.epochs} "
                 f"lr={args.lr} seed={args.seed} sample={args.sample or '전체'} drop_bold={args.drop_bold}")
    print("\n" + "\n".join(lines))
    (out / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    df.loc[done, ["battle_id", "vendor"]].assign(
        pred=[LABELS[i] for i in pred[done]], plain=plain[done],
        **{f"p_{NAMES[v]}": proba[done, i].round(4) for i, v in enumerate(LABELS)},
    ).to_csv(out / "cv_predictions.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {out / 'results.txt'}, {out / 'cv_predictions.csv'}")


if __name__ == "__main__":
    main()
