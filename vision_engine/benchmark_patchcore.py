import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import roc_auc_score

from vision_engine.baseline_opencv import load_test_dataset
from vision_engine.preprocess import load_image_bgr, preprocess_image, save_image_bgr
from vision_engine.train_patchcore import (
    DATA_ROOT,
    MODEL_DIR,
    PatchCoreBackbone,
    bgr_to_tensor_np,
    feature_map_to_patches,
    score_patches,
)


def create_heatmap_overlay(
    bgr_img: np.ndarray,
    anomaly_map: np.ndarray,
    threshold_review: float,
    threshold_ng: float,
) -> np.ndarray:
    """고정 임계치 스케일 기반 결함 히트맵 오버레이 이미지를 생성합니다."""
    vmin = threshold_review * 0.65
    vmax = threshold_ng * 1.45
    norm_map = np.clip((anomaly_map - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)
    resized = cv2.resize(norm_map, (bgr_img.shape[1], bgr_img.shape[0]), interpolation=cv2.INTER_CUBIC)
    blurred = cv2.GaussianBlur(resized, (15, 15), 0)
    heat_uint8 = np.clip(blurred * 255.0, 0, 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr_img, 0.60, heat_color, 0.40, 0)


def run_benchmark() -> None:
    meta = json.loads((MODEL_DIR / "patchcore_meta.json").read_text(encoding="utf-8"))
    memory_bank = np.load(MODEL_DIR / "memory_bank.npy")
    onnx_path = MODEL_DIR / "patchcore_backbone.onnx"
    input_size = tuple(meta["input_size"])
    th_review = float(meta["threshold_review"])
    th_ng = float(meta["threshold_ng"])

    # 물리 코어 기준 스레드 수 통일 (OpenMP/ORT 스레드 경합 방지)
    n_threads = max(1, (os.cpu_count() or 4) // 2)
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = n_threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    ort_session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_name = ort_session.get_inputs()[0].name
    test_items = load_test_dataset(DATA_ROOT)

    print("==================== [실험 1] PatchCore ONNX + CLAHE 조명 변동 강건성 ====================")
    print(f"설정 임계치 -> OK < {th_review:.4f} <= REVIEW < {th_ng:.4f} <= NG (CPU 스레드: {n_threads})")
    print(f"{'조명 조건':<14} | {'AUROC':>7} | {'과검(FP, >=REV)':>15} | {'미탐(FN, ==OK)':>15} | {'평균 추론(ms)':>12}")
    print("-" * 76)

    saved_types = set()
    base_results = []

    for label_text, factor in [("기본 (1.0)", 1.0), ("어두움 (-20%)", 0.8), ("밝음 (+20%)", 1.2)]:
        y_true, scores, defect_types = [], [], []
        t0 = time.perf_counter()

        for path, label, dtype in test_items:
            raw = load_image_bgr(path)
            proc = preprocess_image(raw, size=input_size, use_clahe=True, brightness_factor=factor)
            inp = bgr_to_tensor_np(proc)
            feat = ort_session.run(None, {input_name: inp})[0]
            score, amap = score_patches(feature_map_to_patches(feat), memory_bank)

            y_true.append(label)
            scores.append(score)
            defect_types.append(dtype)

            if factor == 1.0:
                base_results.append((label, dtype, score))
                if dtype not in saved_types:
                    saved_types.add(dtype)
                    overlay = create_heatmap_overlay(proc, amap, th_review, th_ng)
                    pair = np.hstack([proc, overlay])
                    save_image_bgr(f"mes_server/static/snapshots/sample_heatmap_{dtype}.png", pair)

        avg_ms = (time.perf_counter() - t0) * 1000.0 / len(test_items)
        y_arr = np.array(y_true)
        s_arr = np.array(scores)
        auroc = roc_auc_score(y_arr, s_arr)

        flagged = (s_arr >= th_review).astype(int)
        fpr = float(np.mean(flagged[y_arr == 0] == 1)) * 100.0
        fnr = float(np.mean(flagged[y_arr == 1] == 0)) * 100.0

        print(f"{label_text:<14} | {auroc:>7.4f} | {fpr:>14.1f}% | {fnr:>14.1f}% | {avg_ms:>10.2f} ms")

        if factor == 1.0:
            print("  └─ 유형별 검출률(REVIEW 이상): ", end="")
            parts = []
            for d in ["bent", "color", "flip", "scratch"]:
                idx = [i for i, dt in enumerate(defect_types) if dt == d]
                recall = float(np.mean(flagged[idx] == 1)) * 100.0 if idx else 0.0
                parts.append(f"{d}={recall:.1f}%")
            print(", ".join(parts))

    print("\n==================== [실험 3] 3단계 판정 분포 (기본 조명 115장) ====================")
    good_scores = [s for lbl, _, s in base_results if lbl == 0]
    ng_scores = [s for lbl, _, s in base_results if lbl == 1]

    def count_buckets(vals: list[float]) -> tuple[int, int, int]:
        ok_c = sum(v < th_review for v in vals)
        rev_c = sum(th_review <= v < th_ng for v in vals)
        ng_c = sum(v >= th_ng for v in vals)
        return ok_c, rev_c, ng_c

    g_ok, g_rev, g_ng = count_buckets(good_scores)
    d_ok, d_rev, d_ng = count_buckets(ng_scores)
    print(f"실제 양품({len(good_scores):>2}장) -> OK: {g_ok:>2}장 | REVIEW: {g_rev:>2}장 | NG: {g_ng:>2}장")
    print(f"실제 불량({len(ng_scores):>2}장) -> OK(미탐): {d_ok:>2}장 | REVIEW(재확인): {d_rev:>2}장 | NG(자동배출): {d_ng:>2}장")

    print("\n==================== [실험 2] PyTorch vs ONNX Runtime 순수 추론 속도 ====================")
    sample_inputs = []
    for path, _, _ in test_items[:40]:
        proc = preprocess_image(load_image_bgr(path), size=input_size, use_clahe=True)
        sample_inputs.append(bgr_to_tensor_np(proc))

    # 1) PyTorch 스레드 간섭 전에 ONNX Runtime 먼저 측정
    _ = ort_session.run(None, {input_name: sample_inputs[0]})
    t_ort0 = time.perf_counter()
    for inp in sample_inputs:
        feat = ort_session.run(None, {input_name: inp})[0]
        _ = score_patches(feature_map_to_patches(feat), memory_bank)
    ort_ms = (time.perf_counter() - t_ort0) * 1000.0 / len(sample_inputs)

    # 2) 동일 스레드 수로 PyTorch 측정
    torch.set_num_threads(n_threads)
    pt_model = PatchCoreBackbone().eval()
    with torch.no_grad():
        _ = pt_model(torch.from_numpy(sample_inputs[0]))
        t_pt0 = time.perf_counter()
        for inp in sample_inputs:
            feat = pt_model(torch.from_numpy(inp)).numpy()
            _ = score_patches(feature_map_to_patches(feat), memory_bank)
    pt_ms = (time.perf_counter() - t_pt0) * 1000.0 / len(sample_inputs)

    speedup = ((pt_ms - ort_ms) / pt_ms) * 100.0
    print(f"PyTorch CPU      ({n_threads} threads): {pt_ms:>6.2f} ms/장 (예상 {1000.0 / pt_ms:>5.1f} FPS)")
    print(f"ONNX Runtime CPU ({n_threads} threads): {ort_ms:>6.2f} ms/장 (예상 {1000.0 / ort_ms:>5.1f} FPS)")
    print(f"속도 개선율                 : {speedup:+.1f}%")
    print("\n대표 히트맵 저장 위치: mes_server/static/snapshots/sample_heatmap_*.png")


if __name__ == "__main__":
    run_benchmark()