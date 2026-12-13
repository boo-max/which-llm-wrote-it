"""모델명 -> 벤더(OpenAI/Anthropic/Google) 매핑 SSOT.

arena-human-preference-140k의 model_a/model_b 값(예: 'chatgpt-4o-latest-20250326',
'claude-3-7-sonnet-20250219', 'gemini-2.5-pro')을 3대 벤더로 분류한다.
다른 스크립트는 이 모듈의 classify_vendor()만 호출하고, 접두어 목록을 따로 두지 않는다.
"""

# 접두어 매칭 순서 중요 없음 (모델명이 겹치지 않음). 새 모델 추가 시 여기만 수정.
VENDOR_PREFIXES = {
    "openai": ("gpt-", "chatgpt-", "o1", "o3", "o4"),
    "anthropic": ("claude-",),
    "google": ("gemini-",),
}


def classify_vendor(model_name: str) -> str | None:
    """모델명을 벤더 키('openai'/'anthropic'/'google')로 분류. 매칭 안 되면 None."""
    name = model_name.lower()
    for vendor, prefixes in VENDOR_PREFIXES.items():
        if name.startswith(prefixes):
            return vendor
    return None


if __name__ == "__main__":
    assert classify_vendor("chatgpt-4o-latest-20250326") == "openai"
    assert classify_vendor("gpt-4.1-2025-04-14") == "openai"
    assert classify_vendor("o3-mini") == "openai"
    assert classify_vendor("claude-3-7-sonnet-20250219") == "anthropic"
    assert classify_vendor("gemini-2.5-pro") == "google"
    assert classify_vendor("llama-4-maverick-17b-128e-instruct") is None
    print("model_vendor self-check OK")
