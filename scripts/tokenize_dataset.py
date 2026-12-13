"""arena_ko_balanced.jsonl의 response(모델 출력)를 형태소 토큰화해 캐싱한다.
매 분석마다 Kiwi를 재실행하지 않도록 tokens/endings를 미리 계산해 저장.

입력: data/arena_ko_balanced.jsonl
출력: data/arena_ko_balanced_tokenized.jsonl (+ tokens, endings 필드)
"""
import json
from pathlib import Path

from preprocess import extract_sentence_endings, strip_code_blocks, tokenize_for_tfidf

IN_PATH = Path(__file__).resolve().parent.parent / "data" / "arena_ko_balanced.jsonl"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "arena_ko_balanced_tokenized.jsonl"


def main():
    n = 0
    with open(IN_PATH, encoding="utf-8") as fin, open(OUT_PATH, "w", encoding="utf-8") as fout:
        for line in fin:
            r = json.loads(line)
            text = strip_code_blocks(r["response"])
            r["tokens"] = tokenize_for_tfidf(text)
            r["endings"] = extract_sentence_endings(text)
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
            if n % 500 == 0:
                print(n)
    print(f"done: {n} records -> {OUT_PATH}")


if __name__ == "__main__":
    main()
