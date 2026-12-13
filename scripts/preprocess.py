"""Kiwi 기반 한국어 형태소 전처리. TF-IDF용 토큰화와 종결어미(EF) 추출을 한 곳에서 담당한다.

다른 스크립트는 이 모듈의 tokenize_for_tfidf() / extract_sentence_endings()만 호출한다.
"""
import re

from kiwipiepy import Kiwi

# 종결어미 판별에 쓰는 태그. Kiwi 품사 태그셋 기준(EF=종결어미). 여기만 고치면 전체에 반영됨.
SENTENCE_ENDING_TAG = "EF"

# ponytail: 펜스(```...```)만 제거하는 단순 정규식. 인라인 코드(`x`)나 중첩 펜스는 못 거름 -
# 어휘 분석에 실질적 영향 줄 정도로 남으면 markdown 파서로 교체.
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)

_kiwi = Kiwi()


def strip_code_blocks(text: str) -> str:
    """마크다운 코드펜스(```...```)를 제거해 자연어 부분만 남긴다."""
    return _CODE_FENCE_RE.sub("", text)


def tokenize(text: str):
    """text -> Kiwi Token 리스트 (form, tag 보유)"""
    return _kiwi.tokenize(text)


def tokenize_for_tfidf(text: str) -> list[str]:
    """TF-IDF 벡터라이저에 넣을 '형태/품사' 문자열 토큰 리스트로 변환"""
    return [f"{t.form}/{t.tag}" for t in tokenize(text)]


def extract_sentence_endings(text: str) -> list[str]:
    """텍스트에서 종결어미(EF) 형태만 뽑아 반환 (예: ['습니다', '해요', '죠'])"""
    return [t.form for t in tokenize(text) if t.tag == SENTENCE_ENDING_TAG]


if __name__ == "__main__":
    sample_formal = "안녕하세요. 도움이 필요하시면 말씀해 주세요."
    sample_casual = "안녕! 뭐 도와줄까?"
    sample_with_code = "설명입니다.\n```python\nprint('hi')\n```\n끝입니다."

    tokens = tokenize_for_tfidf(sample_formal)
    assert any("/EF" in t for t in tokens), "종결어미 토큰이 하나도 없음"

    stripped = strip_code_blocks(sample_with_code)
    assert "print" not in stripped and "설명입니다" in stripped and "끝입니다" in stripped

    endings_formal = extract_sentence_endings(sample_formal)
    endings_casual = extract_sentence_endings(sample_casual)
    assert "세요" in endings_formal or "요" in endings_formal
    assert len(endings_casual) >= 1

    print("preprocess self-check OK")
    print("formal endings:", endings_formal)
    print("casual endings:", endings_casual)
