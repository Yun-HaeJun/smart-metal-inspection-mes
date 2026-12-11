import inspect
import json
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from vision_engine.preprocess import load_image_bgr, preprocess_image

DATA_ROOT = Path("data/mvtec_ad/metal_nut")
MODEL_DIR = Path("vision_engine/models")
INPUT_SIZE = (224, 224)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class PatchCoreBackbone(nn.Module):
    """ResNet34 layer2(28x28) + layer3(14x14->28x28) 결합 특징 추출기."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "resnet34",
            pretrained=True,
            features_only=True,
            out_indices=(2, 3),
        )
        self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f2, f3 = self.backbone(x)
        f2 = self.pool(f2)
        f3 = self.pool(f3)
        f3_up = F.interpolate(f3, size=(28, 28), mode="bilinear", align_corners=False)
        return torch.cat([f2, f3_up], dim=1)  # (B, 384, 28, 28)


def bgr_to_tensor_np(bgr_img: np.ndarray) -> np.ndarray:
    """전처리된 BGR 이미지를 ONNX/PyTorch 입력 텐서(1, 3, 224, 224)로 변환합니다."""
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(norm, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def feature_map_to_patches(feat_map: np.ndarray) -> np.ndarray:
    """(1, C, H, W) 특징맵을 L2 정규화된 (H*W, C) 패치 벡터로 변환합니다."""
    _, c, h, w = feat_map.shape
    patches = feat_map[0].reshape(c, h * w).T  # (784, 384)
    norms = np.linalg.norm(patches, axis=1, keepdims=True) + 1e-8
    return (patches / norms).astype(np.float32)


def score_patches(patches: np.ndarray, memory_bank: np.ndarray, top_k: int = 5) -> tuple[float, np.ndarray]:
    """메모리 뱅크와의 최소 코사인 거리 기반 이미지 이상 점수와 28x28 이상 맵을 계산합니다."""
    sim = patches @ memory_bank.T  # (784, N_bank)
    min_dist = 1.0 - np.max(sim, axis=1)
    min_dist = np.clip(min_dist, 0.0, 2.0)
    image_score = float(np.mean(np.sort(min_dist)[-top_k:]))
    anomaly_map = min_dist.reshape(28, 28)
    return image_score, anomaly_map


def greedy_coreset_selection(
    all_patches: np.ndarray,
    target_size: int = 2000,
    candidate_size: int = 20000,
    seed: int = 42,
) -> np.ndarray:
    """CPU에서도 빠르게 동작하는 Greedy k-Center Coreset 샘플링."""
    rng = np.random.default_rng(seed)
    n_total = all_patches.shape[0]
    if n_total > candidate_size:
        cand_idx = rng.choice(n_total, size=candidate_size, replace=False)
        candidates = all_patches[cand_idx]
    else:
        candidates = all_patches

    n_cand = candidates.shape[0]
    target_size = min(target_size, n_cand)

    first_idx = int(rng.integers(0, n_cand))
    selected = [first_idx]
    min_dist = 1.0 - (candidates @ candidates[first_idx])

    for _ in range(target_size - 1):
        next_idx = int(np.argmax(min_dist))
        selected.append(next_idx)
        dist = 1.0 - (candidates @ candidates[next_idx])
        min_dist = np.minimum(min_dist, dist)

    return candidates[selected].astype(np.float32)


def export_to_onnx(model: nn.Module, onnx_path: Path) -> None:
    """PyTorch 백본을 CPU 최적화 ONNX 모델로 내보냅니다."""
    dummy = torch.randn(1, 3, INPUT_SIZE[1], INPUT_SIZE[0], dtype=torch.float32)
    export_kwargs = dict(
        input_names=["input"],
        output_names=["features"],
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)


def main() -> None:
    t_start = time.perf_counter()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_paths = sorted((DATA_ROOT / "train" / "good").glob("*.png"))
    if len(train_paths) < 50:
        raise RuntimeError(f"정상 학습 이미지가 부족합니다: {len(train_paths)}장")

    # 데이터 누수 방지를 위해 190장(메모리 뱅크) / 30장(임계치 캘리브레이션) 분리
    rng = np.random.default_rng(42)
    shuffled = [train_paths[i] for i in rng.permutation(len(train_paths))]
    bank_paths = shuffled[:-30]
    calib_paths = shuffled[-30:]
    print(f"정상 이미지 분할: 메모리 뱅크 {len(bank_paths)}장 / 임계치 검증 {len(calib_paths)}장")

    model = PatchCoreBackbone().eval()

    print("1/4. 정상 이미지 특징 추출 중...")
    bank_patch_list = []
    with torch.no_grad():
        for p in bank_paths:
            img = preprocess_image(load_image_bgr(p), size=INPUT_SIZE, use_clahe=True)
            tensor = torch.from_numpy(bgr_to_tensor_np(img))
            feat = model(tensor).numpy()
            bank_patch_list.append(feature_map_to_patches(feat))

    all_patches = np.concatenate(bank_patch_list, axis=0)
    print(f"  - 전체 추출 패치: {all_patches.shape}")

    print("2/4. Coreset 메모리 뱅크 압축 중 (2,000 패치)...")
    memory_bank = greedy_coreset_selection(all_patches, target_size=2000, candidate_size=20000)
    bank_path = MODEL_DIR / "memory_bank.npy"
    np.save(bank_path, memory_bank)

    print("3/4. 미학습 정상 30장으로 이중 임계치(OK / REVIEW / NG) 캘리브레이션 중...")
    calib_scores = []
    with torch.no_grad():
        for p in calib_paths:
            img = preprocess_image(load_image_bgr(p), size=INPUT_SIZE, use_clahe=True)
            tensor = torch.from_numpy(bgr_to_tensor_np(img))
            feat = model(tensor).numpy()
            score, _ = score_patches(feature_map_to_patches(feat), memory_bank)
            calib_scores.append(score)

    calib_arr = np.array(calib_scores, dtype=np.float32)
    val_p95 = float(np.percentile(calib_arr, 95))
    val_max = float(np.max(calib_arr))
    threshold_review = round(val_p95, 4)
    threshold_ng = round(max(val_max * 1.08, val_p95 + 0.025), 4)

    print(f"  - 정상 검증 점수 범위: min={calib_arr.min():.4f}, p95={val_p95:.4f}, max={val_max:.4f}")
    print(f"  - 설정 임계치 -> REVIEW(재검토): {threshold_review:.4f} / NG(자동배출): {threshold_ng:.4f}")

    print("4/4. ONNX 모델 변환 및 메타데이터 저장 중...")
    onnx_path = MODEL_DIR / "patchcore_backbone.onnx"
    export_to_onnx(model, onnx_path)

    meta = {
        "model_name": "patchcore_resnet34_onnx",
        "input_size": list(INPUT_SIZE),
        "use_clahe": True,
        "bank_size": int(memory_bank.shape[0]),
        "feature_dim": int(memory_bank.shape[1]),
        "threshold_review": threshold_review,
        "threshold_ng": threshold_ng,
        "calib_min": round(float(calib_arr.min()), 4),
        "calib_max": round(val_max, 4),
    }
    meta_path = MODEL_DIR / "patchcore_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = time.perf_counter() - t_start
    print(f"\n학습 및 ONNX 변환 완료! (총 소요 시간: {elapsed:.1f}초)")
    print(f"  - ONNX 모델: {onnx_path} ({onnx_path.stat().st_size / (1024 * 1024):.1f} MB)")
    print(f"  - 메모리 뱅크: {bank_path} ({bank_path.stat().st_size / (1024 * 1024):.1f} MB)")
    print(f"  - 메타데이터: {meta_path}")


if __name__ == "__main__":
    main()