"""arena-human-preference-140k에서 지정 언어(기본 'ko') 배틀을 추출해
모델별 (prompt, response) 레코드로 펼쳐 저장한다.

배틀 1건 = model_a 응답 1개 + model_b 응답 1개 → 레코드 2개로 분리.
멀티턴 대화는 각 턴의 (user, assistant) 쌍을 모두 펼친다.

출력: data/arena_{lang}.jsonl (1줄 1레코드: battle_id, turn_idx, model, prompt, response, timestamp)
사용: python extract_korean_arena.py [lang]   (예: en -> 4-5 영어 대조군)
"""
import ast
import json
import sys
from pathlib import Path

from datasets import load_dataset

LANG = sys.argv[1] if len(sys.argv) > 1 else "ko"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / f"arena_{LANG}.jsonl"


def extract_text(content):
    """content: list of {'type','text','image','mimeType'} → 텍스트만 이어붙임"""
    parts = [c.get("text") for c in content if c.get("type") == "text" and c.get("text")]
    return "\n".join(parts)


def conversation_to_turns(conv_str, model):
    """conversation_a/b 필드(문자열로 직렬화된 리스트)를 (user, assistant) 턴 리스트로 변환"""
    conv = ast.literal_eval(conv_str) if isinstance(conv_str, str) else conv_str
    turns = []
    pending_user = None
    for msg in conv:
        if msg["role"] == "user":
            pending_user = extract_text(msg["content"])
        elif msg["role"] == "assistant" and pending_user is not None:
            turns.append({
                "model": model,
                "prompt": pending_user,
                "response": extract_text(msg["content"]),
            })
            pending_user = None
    return turns


def main():
    OUT_PATH.parent.mkdir(exist_ok=True)
    ds = load_dataset("lmarena-ai/arena-human-preference-140k", split="train", streaming=True)

    n_battles = 0
    n_records = 0
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for row in ds:
            if row["language"] != LANG:
                continue
            n_battles += 1
            for side, model_col, conv_col in (("a", "model_a", "conversation_a"), ("b", "model_b", "conversation_b")):
                model = row[model_col]
                for turn_idx, turn in enumerate(conversation_to_turns(row[conv_col], model)):
                    record = {
                        "battle_id": row["id"],
                        "side": side,
                        "turn_idx": turn_idx,
                        "timestamp": str(row["timestamp"]),
                        "is_code": row["is_code"],
                        **turn,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    n_records += 1

    print(f"battles={n_battles} records={n_records} -> {OUT_PATH}")


if __name__ == "__main__":
    main()
