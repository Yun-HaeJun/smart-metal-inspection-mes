import time
from pathlib import Path
import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from vision_engine.preprocess import load_image_bgr, preprocess_image

DATA_ROOT = Path("data/mvtec_ad/metal_nut")


def build_golden_template(train_paths: list[Path], use_clahe: bool) -> np.ndarray:
    """정상 학습 이미지 220장의 평균 그레이스케일 템플릿을 생성합니다."""
    stack = []
    for p in train_paths:
        img = preprocess_image(load_image_bgr(p), use_clahe=use_clahe, brightness_factor=1.0)
        stack.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32))
    return np.mean(stack, axis=0).astype(np.uint8)


def calc_rule_score(bgr_img: np.ndarray, template_gray: np.ndarray) -> float:
    """평균 템플릿과의 차영상 상위 2% 강도(98백분위수)를 이상 점수로 계산합니다."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray, template_gray)
    diff_blur = cv2.GaussianBlur(diff, (5, 5), 0)
    return float(np.percentile(diff_blur, 98))


def load_test_dataset(root: Path) -> list[tuple[Path, int, str]]:
    """테스트 이미지 경로, 정답 라벨(0=정상, 1=불량), 결함 유형명을 반환합니다."""
    items = []
    for sub in sorted((root / "test").iterdir()):
        if not sub.is_dir():
            continue
        label = 0 if sub.name == "good" else 1
        for img_path in sorted(sub.glob("*.png")):
            items.append((img_path, label, sub.name))
    return items


def run_benchmark(use_clahe: bool, train_paths: list[Path], test_items: list[tuple[Path, int, str]]) -> None:
    mode_name = "OpenCV 규칙 기반 + CLAHE 적용" if use_clahe else "OpenCV 규칙 기반 (CLAHE 미적용)"
    print(f"\n==================== {mode_name} ====================")

    template = build_golden_template(train_paths, use_clahe=use_clahe)

    # 정상 학습 데이터 상위 95% 지점을 기본 임계치로 설정 (데이터 누수 방지)
    train_scores = []
    for p in train_paths:
        img = preprocess_image(load_image_bgr(p), use_clahe=use_clahe, brightness_factor=1.0)
        train_scores.append(calc_rule_score(img, template))
    threshold = float(np.percentile(train_scores, 95))
    print(f"설정 임계치(정상 95% 기준): {threshold:.2f}")
    print(f"{'조명 조건':<14} | {'AUROC':>7} | {'과검률(FP)':>10} | {'미탐률(FN)':>10} | {'평균 추론(ms)':>12}")
    print("-" * 66)

    for label_text, factor in [("기본 (1.0)", 1.0), ("어두움 (-20%)", 0.8), ("밝음 (+20%)", 1.2)]:
        y_true, scores, defect_types = [], [], []
        t0 = time.perf_counter()

        for path, label, dtype in test_items:
            raw = load_image_bgr(path)
            proc = preprocess_image(raw, use_clahe=use_clahe, brightness_factor=factor)
            score = calc_rule_score(proc, template)
            y_true.append(label)
            scores.append(score)
            defect_types.append(dtype)

        avg_ms = (time.perf_counter() - t0) * 1000.0 / len(test_items)
        y_true_arr = np.array(y_true)
        scores_arr = np.array(scores)
        preds = (scores_arr > threshold).astype(int)

        auroc = roc_auc_score(y_true_arr, scores_arr)
        good_mask = y_true_arr == 0
        ng_mask = y_true_arr == 1

        fpr = float(np.mean(preds[good_mask] == 1)) * 100.0
        fnr = float(np.mean(preds[ng_mask] == 0)) * 100.0

        print(f"{label_text:<14} | {auroc:>7.4f} | {fpr:>9.1f}% | {fnr:>9.1f}% | {avg_ms:>10.2f} ms")

        # 기본 조명에서 결함 유형별 검출률(Recall) 출력
        if factor == 1.0:
            print("  └─ 유형별 검출률(기본 조명): ", end="")
            parts = []
            for d in ["bent", "color", "flip", "scratch"]:
                idx = [i for i, dt in enumerate(defect_types) if dt == d]
                recall = float(np.mean(preds[idx] == 1)) * 100.0 if idx else 0.0
                parts.append(f"{d}={recall:.1f}%")
            print(", ".join(parts))


if __name__ == "__main__":
    train_good = sorted((DATA_ROOT / "train" / "good").glob("*.png"))
    test_items = load_test_dataset(DATA_ROOT)
    print(f"학습 정상 이미지: {len(train_good)}장 / 테스트 이미지: {len(test_items)}장")

    run_benchmark(use_clahe=False, train_paths=train_good, test_items=test_items)
    run_benchmark(use_clahe=True, train_paths=train_good, test_items=test_items)