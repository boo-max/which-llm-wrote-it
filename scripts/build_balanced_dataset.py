"""arena_ko.jsonl에서 3대 벤더(openai/anthropic/google) 레코드를 벤더당 N_PER_VENDOR개로
랜덤 다운샘플링해 균형 데이터셋을 만든다. 그 외 벤더는 제외.

출력: data/arena_{lang}_balanced.jsonl
사용: python build_balanced_dataset.py [lang]   (기본 ko)
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from config import N_PER_VENDOR, SEED
from model_vendor import classify_vendor

LANG = sys.argv[1] if len(sys.argv) > 1 else "ko"
IN_PATH = Path(__file__).resolve().parent.parent / "data" / f"arena_{LANG}.jsonl"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / f"arena_{LANG}_balanced.jsonl"


def main():
    by_vendor = defaultdict(list)
    with open(IN_PATH, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            v = classify_vendor(r["model"])
            if v:
                r["vendor"] = v
                by_vendor[v].append(r)

    rng = random.Random(SEED)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for vendor, records in by_vendor.items():
            if len(records) < N_PER_VENDOR:
                raise ValueError(f"{vendor}: {len(records)}건 < N_PER_VENDOR={N_PER_VENDOR}, 다운샘플링 불가")
            sample = rng.sample(records, N_PER_VENDOR)
            for r in sample:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{vendor}: {len(records)} -> {N_PER_VENDOR}")

    print(f"-> {OUT_PATH}")


if __name__ == "__main__":
    main()
