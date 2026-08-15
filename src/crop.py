"""
Industrial Button Localization and Shape Analysis Module.

Universal button detector:
- Finds button regardless of camera angle (top-down or tabletop standing view)
- Robust to light walls, dark tables, reflections, and textured backgrounds
- Accurately centers the button in the crop box
- Extracts geometric features (circularity, solidity, rim chip depth) for defect analysis
"""
import math
import cv2
import numpy as np
from PIL import Image


def find_button_universal(img_np: np.ndarray) -> tuple:
    """
    Locates the button's exact center and radius.
    Returns (center_x, center_y, radius).
    """
    h, w = img_np.shape[:2]
    img_area = h * w
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 2)

    best_candidate = None
    best_score = -1

    # 4 Complementary segmentation maps
    binaries = []

    # 1. Adaptive Threshold (best for tabletop standing buttons with wall lighting gradients)
    adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 101, 5
    )
    binaries.append(adaptive)

    # 2. Otsu (best for dark background top-down)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binaries.append(otsu)

    # 3. Otsu Inverted (for light backgrounds)
    binaries.append(cv2.bitwise_not(otsu))

    # 4. Multi-level Canny edges (boundary edges)
    edges = cv2.Canny(blurred, 30, 100)
    kernel_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binaries.append(cv2.dilate(edges, kernel_d, iterations=2))

    for binary_map in binaries:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed = cv2.morphologyEx(binary_map, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c in contours:
            area = cv2.contourArea(c)
            # Button is between 0.05% and 25% of image area
            if area < img_area * 0.0005 or area > img_area * 0.25:
                continue

            peri = cv2.arcLength(c, True)
            if peri == 0:
                continue

            circ = 4 * np.pi * area / (peri * peri)
            if circ < 0.20:
                continue

            (cx, cy), r = cv2.minEnclosingCircle(c)
            if r < min(h, w) * 0.02 or r > min(h, w) * 0.35:
                continue

            bx, by, bw, bh = cv2.boundingRect(c)
            aspect = float(min(bw, bh)) / max(bw, bh)
            if aspect < 0.50:
                continue

            score = (circ ** 2) * aspect * (area ** 0.5)
            if score > best_score:
                best_score = score
                best_candidate = (int(cx), int(cy), int(r))

    if best_candidate is not None:
        return best_candidate

    return w // 2, h // 2, int(min(h, w) * 0.15)


def auto_crop_button(img: Image.Image, padding_ratio: float = 0.08) -> Image.Image:
    """
    Accurately detects and tightly crops the button, centering it with sub-pixel precision.
    """
    from src.perfect_crop import perfect_button_crop
    crop_pil, _, _ = perfect_button_crop(img, padding_ratio=padding_ratio)
    return crop_pil


def compute_shape_features(img: Image.Image) -> dict:
    """
    Extracts geometric features from a cropped button image.
    Calculates circularity, solidity, aspect ratio, extent, edge roughness,
    and rim chip depth for defect detection.
    """
    img_np = np.array(img)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    contour = None
    for method in ['adaptive', 'otsu', 'otsu_inv']:
        if method == 'adaptive':
            binary = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 51, 3
            )
        elif method == 'otsu':
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) > 100:
                contour = c
                break

    features = {
        'circularity': 1.0,
        'solidity': 1.0,
        'aspect_ratio': 1.0,
        'extent': 1.0,
        'edge_roughness': 0.0,
        'edge_smoothness': 0.0,
        'max_chip_depth': 0.0,
        'has_geometric_defect': False,
        'defect_reasons': []
    }

    if contour is None:
        return features

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0 or area < 100:
        return features

    # Circularity: 1.0 = perfect circle
    circ = 4 * math.pi * area / (perimeter * perimeter)
    features['circularity'] = circ

    # Solidity: area / convex hull area
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 1.0
    features['solidity'] = solidity

    # Aspect ratio & extent
    bx, by, bw, bh = cv2.boundingRect(contour)
    features['aspect_ratio'] = float(bw) / bh if bh > 0 else 1.0
    features['extent'] = area / (bw * bh) if (bw * bh) > 0 else 0

    # Edge roughness
    (cx, cy), enc_radius = cv2.minEnclosingCircle(contour)
    if enc_radius > 0:
        pts = contour.reshape(-1, 2)
        distances = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
        if len(distances) > 0:
            features['edge_roughness'] = float(np.std(distances) / enc_radius)
            features['edge_smoothness'] = features['edge_roughness']

    # Convexity defects (notch & chip depth on rim)
    hull_idx = cv2.convexHull(contour, returnPoints=False)
    if len(hull_idx) > 3 and enc_radius > 0:
        try:
            defects = cv2.convexityDefects(contour, hull_idx)
            if defects is not None:
                depths = defects[:, 0, 3] / 256.0
                features['max_chip_depth'] = float(np.max(depths) / enc_radius)
        except Exception:
            pass

    # Physical Defect Criteria:
    if features['max_chip_depth'] > 0.045:
        features['has_geometric_defect'] = True
        features['defect_reasons'].append(f"Rim chip/notch detected (depth: {features['max_chip_depth']:.1%})")

    if features['solidity'] < 0.982:
        features['has_geometric_defect'] = True
        features['defect_reasons'].append(f"Missing material / concave deformity (solidity: {features['solidity']:.3f})")

    if features['circularity'] < 0.83:
        features['has_geometric_defect'] = True
        features['defect_reasons'].append(f"Perimeter deformity (circularity: {features['circularity']:.3f})")

    return features
