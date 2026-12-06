"""
출제용 데이터 생성 스크립트 (출제자만 실행)

원본 raw_data/bank-additional-full.csv 에서 duration 컬럼을 제거하고,
실습과제와 같은 형식의 파일로 나눈다.
  - data/train.csv              : 학습용, 정답(target) 포함        → 문제 (공개)
  - data/test_x.csv             : 평가용 입력, 정답 제거            → 문제 (공개)
  - data/sample_submission.csv  : 제출 양식 (index, target=-1)      → 문제 (공개)
  - answer/test_y.csv           : test_x 의 정답                    → 채점용

실행:  python make_dataset.py
같은 random_state 를 쓰므로 몇 번을 실행해도 같은 파일이 만들어진다.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "raw_data" / "bank-additional-full.csv"
DATA_DIR = BASE_DIR / "data"
ANSWER_DIR = BASE_DIR / "answer"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def main():
    DATA_DIR.mkdir(exist_ok=True)
    ANSWER_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(RAW_PATH, sep=";")

    # 완전히 같은 행이 train/test 양쪽에 들어가면 정보가 새므로 분할 전에 제거
    df = df.drop_duplicates().reset_index(drop=True)

    # 타깃 이름과 값을 실습과제 형식(target, 0/1)으로 통일
    df["target"] = (df.pop("y") == "yes").astype(int)

    # duration(마지막 통화 시간)은 통화가 끝나야 알 수 있는 값이라
    # "전화를 걸기 전에 예측한다"는 문제 정의와 맞지 않으므로 출제 단계에서 제거한다.
    df = df.drop(columns=["duration"])

    # 나머지 컬럼(unknown, pdays=999 등)은 원본 그대로 둔다.
    # 이것들을 어떻게 처리할지가 문제를 푸는 사람의 몫이다.

    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["target"], random_state=RANDOM_STATE
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    train.to_csv(DATA_DIR / "train.csv", index=False)
    test.drop(columns="target").to_csv(DATA_DIR / "test_x.csv", index=False)
    pd.DataFrame({"index": test.index, "target": -1}).to_csv(
        DATA_DIR / "sample_submission.csv", index=False
    )
    pd.DataFrame({"index": test.index, "target": test["target"]}).to_csv(
        ANSWER_DIR / "test_y.csv", index=False
    )

    print(f"원본(중복 제거 후): {len(df):,}행")
    print(f"train : {len(train):,}행, 가입률 {train['target'].mean():.3%}")
    print(f"test  : {len(test):,}행, 가입률 {test['target'].mean():.3%}")


if __name__ == "__main__":
    main()
