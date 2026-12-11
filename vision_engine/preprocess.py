from pathlib import Path
import cv2
import numpy as np


def load_image_bgr(path: str | Path) -> np.ndarray:
    """한글 경로에서도 안전하게 BGR 이미지를 로드합니다."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"이미지를 불러올 수 없습니다: {path}")
    return img


def save_image_bgr(path: str | Path, img: np.ndarray) -> None:
    """한글 경로에서도 안전하게 이미지를 저장합니다."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix or ".png"
    ok, encoded = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"이미지 인코딩 실패: {out_path}")
    encoded.tofile(str(out_path))


def adjust_brightness(bgr_img: np.ndarray, factor: float = 1.0) -> np.ndarray:
    """공장 조명 편차(±20% 등)를 시뮬레이션합니다."""
    if factor == 1.0:
        return bgr_img
    return np.clip(bgr_img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_clahe(
    bgr_img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """LAB 색공간에서 밝기(L) 채널만 CLAHE 보정해 금속 변색 정보는 보존합니다."""
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def extract_roi_mask(bgr_img: np.ndarray) -> np.ndarray:
    """윤곽선(Contour) 검출로 배경을 분리하고 부품 영역 마스크를 생성합니다."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(gray)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)
    return mask


def preprocess_image(
    bgr_img: np.ndarray,
    size: tuple[int, int] = (256, 256),
    use_clahe: bool = True,
    brightness_factor: float = 1.0,
) -> np.ndarray:
    """
    표준 전처리 파이프라인:
    1) 크기 정규화 -> 2) (실험용) 조명 변동 적용 -> 3) CLAHE 조명 보정
    """
    resized = cv2.resize(bgr_img, size, interpolation=cv2.INTER_AREA)
    lit = adjust_brightness(resized, brightness_factor)
    if use_clahe:
        return apply_clahe(lit)
    return lit


if __name__ == "__main__":
    sample_dir = Path("data/mvtec_ad/metal_nut/test/scratch")
    sample_img_path = sorted(sample_dir.glob("*.png"))[0]
    raw = load_image_bgr(sample_img_path)

    img_normal = preprocess_image(raw, use_clahe=False, brightness_factor=1.0)
    img_dark_raw = preprocess_image(raw, use_clahe=False, brightness_factor=0.8)
    img_dark_clahe = preprocess_image(raw, use_clahe=True, brightness_factor=0.8)
    mask_bgr = cv2.cvtColor(extract_roi_mask(img_dark_clahe), cv2.COLOR_GRAY2BGR)

    preview = np.hstack([img_normal, img_dark_raw, img_dark_clahe, mask_bgr])
    out_file = Path("mes_server/static/snapshots/preprocess_preview.png")
    save_image_bgr(out_file, preview)
    print(f"전처리 비교 이미지 저장 완료: {out_file}")