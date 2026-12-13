"""프로젝트 공용 상수. 재현성이 필요한 랜덤 시드, 샘플 크기 등을 여기서만 정의."""

SEED = 42
N_PER_VENDOR = 1000  # build_balanced_dataset.py에서 벤더당 다운샘플링 크기
TEST_SIZE = 0.2  # classify_vendor_tfidf.py에서 train/test 분할 비율
