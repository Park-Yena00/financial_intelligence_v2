"""원본 무결성 검사: 기본 실행은 Warmup·Train만 검사해 Test를 격리한다.

최종평가 허용 단계에서만 명시적으로 --include-test를 사용한다.
해시 검사는 파일 내용의 통계 분석이 아니지만, 개발 단계에는 Test 파일을 읽지 않는다.
"""
import argparse
import hashlib
from pathlib import Path


def verify_checksums(*, include_test: bool = False, data_dir: str = "data/raw") -> bool:
    manifest = Path("data/CHECKSUMS.txt")
    folder = Path(data_dir)
    all_ok = True
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        if name.startswith("test_2022_2025__") and not include_test:
            print("SKIP sealed Test:", name)
            continue
        path = folder / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "파일 없음"
        ok = actual == expected
        all_ok = all_ok and ok
        print("OK  " if ok else "FAIL", name)
    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="교수님 제공 CSV 무결성 확인")
    parser.add_argument("--include-test", action="store_true", help="최종평가 허용 단계에서만 사용")
    args = parser.parse_args()
    raise SystemExit(0 if verify_checksums(include_test=args.include_test) else 1)
