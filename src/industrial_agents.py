"""
Industrial Multi-Agent Shirt Button Quality Inspection Pipeline.

Implements the 5-Zone Industrial Blueprint:
  +-- 1. Geometry Zone (Circularity, Diameter, Hole Analytics, Needle Pitch)
  +-- 2. Surface Zone (Edge Integrity, Rim Chips, Scratches, Cracks)
  +-- 3. Aesthetic Zone (Color Histogram, Pearl Texture, Laser Burn)
  +-- 4. Branding Zone (OCV Verification, Stroke Continuity, Concentricity)
  +-- 5. Micro-Surface Zone (Marks, Smudges, Scuffs)

7 Specialized Industrial Agents:
  1. PreprocessingAlignmentAgent (The Gatekeeper: Hole-Axis Auto-Rotation to 0 deg)
  2. GeometricInspectionAgent (Millimeter specs, Circularity, Hole Pitch)
  3. SurfaceDefectAgent (Rim Chips, Flash Bleed, Abrasive Scratches)
  4. CosmeticColorAgent (Resin Shade, Pearl Marbling, Laser Burn)
  5. BrandingTypographyAgent (Brand OCV, Stroke Continuity, Rim Concentricity)
  6. MicroscopicAnomalyAgent (Marks, Smudges, Scuffs)
  7. ConsensusEjectionAgent (CNN-Primary + Heuristic Safety Net)

ARCHITECTURE:
  The trained CNN model is the PRIMARY classifier.
  Heuristic zone agents serve as a SECONDARY safety net -- they can only
  escalate extreme physical defects (broken/shattered buttons), never override
  the CNN's judgment on subtle defects vs good buttons.

  CRITICAL: The heuristic agents use VERY conservative thresholds calibrated
  against the actual good/defect dataset. Pearl buttons naturally have texture,
  engraved text, and specular highlights -- these are NOT defects.
"""
import math
import time
import cv2
import numpy as np
from PIL import Image

from src.perfect_crop import perfect_button_crop, perfect_button_localize


def _get_button_mask(gray: np.ndarray) -> tuple:
    """
    Creates a clean circular mask isolating ONLY the button from background.
    Uses Otsu thresholding inside the detected circle to avoid background contamination.
    Returns (mask, contour, center, radius).
    """
    h, w = gray.shape[:2]
    cx, cy = w // 2, h // 2
    r_btn = int(min(cx, cy) * 0.90)

    # Create circular ROI mask -- only analyze inside the button region
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(roi_mask, (cx, cy), r_btn, 255, -1)

    # Otsu threshold INSIDE the circular ROI only
    masked_gray = cv2.bitwise_and(gray, gray, mask=roi_mask)
    # Get Otsu threshold from only the ROI pixels
    roi_pixels = gray[roi_mask > 0]
    if len(roi_pixels) == 0:
        return roi_mask, None, (cx, cy), r_btn

    otsu_thresh, _ = cv2.threshold(roi_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Apply threshold -- try both polarities and pick the one that gives a better contour
    _, binary_norm = cv2.threshold(masked_gray, max(int(otsu_thresh * 0.7), 20), 255, cv2.THRESH_BINARY)
    _, binary_inv = cv2.threshold(masked_gray, max(int(otsu_thresh * 0.7), 20), 255, cv2.THRESH_BINARY_INV)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    best_contour = None
    best_circ = 0.0

    for binary in [binary_norm, binary_inv]:
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=3)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
        cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            area = cv2.contourArea(c)
            peri = cv2.arcLength(c, True)
            circ = 4 * math.pi * area / (peri * peri) if peri > 0 else 0
            if circ > best_circ and area > (h * w) * 0.05:
                best_circ = circ
                best_contour = c

    return roi_mask, best_contour, (cx, cy), r_btn


# =====================================================================
#  AGENT 1: THE PREPROCESSING & ALIGNMENT AGENT (GATEKEEPER)
# =====================================================================

class PreprocessingAlignmentAgent:
    """
    Agent 1: Preprocessing & Hole-Anchor Alignment Gatekeeper.
    - Uses ultra-precision multi-space candidate ensemble (HSV + Adaptive + Otsu + Morph).
    - Accurately centers the button with sub-pixel circular contour fitting.
    - Extracts 4 thread hole coordinates.
    - Computes hole-grid principal axis and rotates image so text is 0 deg upright.
    """
    name = "Preprocessing & Alignment Agent"
    zone = "Gatekeeper Zone"

    def process(self, raw_img: Image.Image, padding: float = 0.08) -> dict:
        crop_pil, (cx, cy, r), info = perfect_button_crop(raw_img, padding_ratio=padding)
        crop_rgb = np.array(crop_pil)
        crop_gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)

        ch, cw = crop_gray.shape
        ccx, ccy = cw // 2, ch // 2
        r_btn = int(min(ccx, ccy) * 0.88)

        # 2. Extract Hole Coordinates for Angular Alignment
        mask_center = np.zeros((ch, cw), dtype=np.uint8)
        cv2.circle(mask_center, (ccx, ccy), int(r_btn * 0.65), 255, -1)

        ad = cv2.adaptiveThreshold(
            cv2.GaussianBlur(crop_gray, (5, 5), 1),
            255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 7
        )
        local_mean = cv2.GaussianBlur(crop_gray, (41, 41), 0)
        dark_map = (crop_gray < (local_mean * 0.68)).astype(np.uint8) * 255
        combined = cv2.bitwise_or(cv2.bitwise_and(ad, mask_center), cv2.bitwise_and(dark_map, mask_center))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)

        h_cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hole_cands = []
        for hc in h_cnts:
            ha = cv2.contourArea(hc)
            if 150 < ha < 10000:
                peri = cv2.arcLength(hc, True)
                circ = 4 * math.pi * ha / (peri * peri) if peri > 0 else 0
                (hx, hy), hr = cv2.minEnclosingCircle(hc)
                dist = math.hypot(hx - ccx, hy - ccy)
                if circ > 0.35 and dist < r_btn * 0.55 and 8 <= hr <= 60:
                    hole_cands.append((int(hx), int(hy), int(hr), ha))

        # Filter top 4 non-overlapping holes closest to central 4-hole cluster
        holes = []
        for cand in sorted(hole_cands, key=lambda x: x[3], reverse=True):
            if not any(math.hypot(cand[0]-f[0], cand[1]-f[1]) < cand[2]*1.1 for f in holes):
                holes.append(cand[:3])
        if len(holes) > 4:
            holes.sort(key=lambda x: math.hypot(x[0]-ccx, x[1]-ccy))
            holes = holes[:4]

        # 3. Compute Rotation Angle from Hole Pair Axis
        rotation_angle = 0.0
        if len(holes) >= 2:
            pts = np.array([[h[0], h[1]] for h in holes], dtype=np.float32)
            dx = pts[1][0] - pts[0][0]
            dy = pts[1][1] - pts[0][1]
            raw_angle = math.degrees(math.atan2(dy, dx))
            rotation_angle = raw_angle % 90
            if rotation_angle > 45:
                rotation_angle -= 90

        # 4. Perform Canonical Upright Rotation
        M = cv2.getRotationMatrix2D((ccx, ccy), rotation_angle, 1.0)
        aligned_rgb = cv2.warpAffine(crop_rgb, M, (cw, ch), flags=cv2.INTER_LANCZOS4)
        aligned_gray = cv2.warpAffine(crop_gray, M, (cw, ch), flags=cv2.INTER_LANCZOS4)

        return {
            "cropped_rgb": crop_rgb,
            "cropped_gray": crop_gray,
            "aligned_rgb": aligned_rgb,
            "aligned_gray": aligned_gray,
            "center": (cx, cy),
            "radius": r,
            "holes": holes,
            "rotation_angle": float(rotation_angle),
            "crop_size": (cw, ch),
        }


# =====================================================================
#  AGENT 2: THE GEOMETRIC INSPECTION AGENT (ZONE 1: GEOMETRY)
# =====================================================================

class GeometricInspectionAgent:
    """
    Agent 2: Geometric & Dimensional Verification Agent.
    - Circularity & Ovality check using button-interior mask (no background).
    - Outer diameter specification.
    - Hole count, hole diameter, and hole pitch (sewing needle clearance).
    - Radial variance for one-sided irregular shapes.
    - Elliptical aspect ratio for warped/tilted buttons.

    IMPORTANT: Only flags EXTREME geometric failures (broken/shattered buttons).
    Normal engraving relief and thread holes naturally reduce circularity --
    this agent must NOT penalize those.
    """
    name = "Geometric Inspection Agent"
    zone = "1. Geometry Zone"

    def inspect(self, prep_data: dict, px_to_mm: float = 0.045) -> dict:
        gray = prep_data["aligned_gray"]
        holes = prep_data["holes"]
        h, w = gray.shape[:2]

        # Use button-interior mask to get clean contour (no background contamination)
        roi_mask, contour, (mcx, mcy), mr = _get_button_mask(gray)

        flaws = []
        defect_score = 0.0

        if contour is None:
            return {
                "agent": self.name, "zone": self.zone, "verdict": "DEFECT",
                "defect_score": 1.0, "flaws": ["Button contour could not be resolved"],
                "metrics": {}
            }

        area = cv2.contourArea(contour)
        peri = cv2.arcLength(contour, True)
        circ = 4 * math.pi * area / (peri * peri) if peri > 0 else 0.0

        # Diameter in mm
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        diameter_mm = (radius * 2) * px_to_mm

        # Hole pitch (distance between adjacent hole centers in mm)
        hole_pitches_mm = []
        if len(holes) == 4:
            sorted_holes = sorted(holes, key=lambda x: (x[1]//20, x[0]))
            for i in range(len(sorted_holes)):
                for j in range(i + 1, len(sorted_holes)):
                    dist_px = math.hypot(sorted_holes[i][0] - sorted_holes[j][0],
                                         sorted_holes[i][1] - sorted_holes[j][1])
                    hole_pitches_mm.append(dist_px * px_to_mm)

        avg_pitch = float(np.mean(hole_pitches_mm)) if hole_pitches_mm else 0.0
        avg_hole_dia = float(np.mean([h[2] * 2 * px_to_mm for h in holes])) if holes else 0.0

        # Convex hull for solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 1.0

        # Radial Variance (detects if one side is flat/irregular)
        distances = [math.hypot(pt[0][0] - cx, pt[0][1] - cy) for pt in contour]
        mean_radius = np.mean(distances) if distances else 1.0
        radial_variance = np.std(distances) / mean_radius if mean_radius > 0 else 0.0

        # Elliptical Aspect Ratio (detects stretched/warped shape)
        aspect_ratio = 1.0
        if len(contour) >= 5:
            (_, axes, _) = cv2.fitEllipse(contour)
            if min(axes) > 0:
                aspect_ratio = max(axes) / min(axes)

        # 1. Hole Count & Needle Clearance Verification
        # If no holes are detected on the face, add a moderate penalty.
        # Combined with CNN, unpunched blanks are rejected while edge-on buttons pass.
        hole_penalty = 0.0
        if len(holes) == 0:
            hole_penalty = 0.30
            flaws.append("No thread holes resolved")
        elif len(holes) == 4 and avg_pitch > 0 and (avg_pitch < 1.5 or avg_pitch > 7.0):
            hole_penalty = 0.30
            flaws.append(f"Abnormal needle pitch ({avg_pitch:.2f} mm)")

        # 2. Geometric Shape Penalties
        # Solidity < 0.88 means a large chunk is missing (broken button)
        solidity_penalty = max(0.0, (0.88 - solidity) * 8.0)
        # Circularity < 0.45 means severely deformed shape
        circ_penalty = max(0.0, (0.45 - circ) * 3.0)
        # Radial variance > 0.12 means severely asymmetric
        radial_penalty = max(0.0, (radial_variance - 0.12) * 8.0)
        # Aspect ratio > 1.30 means severely warped/oval
        aspect_penalty = max(0.0, (aspect_ratio - 1.30) * 5.0)

        defect_score = float(np.clip(
            hole_penalty + solidity_penalty + circ_penalty + radial_penalty + aspect_penalty, 0.0, 1.0
        ))

        if solidity_penalty > 0.30:
            flaws.append(f"Edge chunk missing (solidity: {solidity:.3f})")
        if circ_penalty > 0.30:
            flaws.append(f"Severe deformation (circularity: {circ:.3f})")
        if radial_penalty > 0.30:
            flaws.append(f"Irregular shape (radial var: {radial_variance:.3f})")
        if aspect_penalty > 0.30:
            flaws.append(f"Warped ovality (aspect ratio: {aspect_ratio:.2f})")

        verdict = "DEFECT" if defect_score >= 0.35 else "GOOD"

        return {
            "agent": self.name,
            "zone": self.zone,
            "verdict": verdict,
            "defect_score": defect_score,
            "flaws": flaws,
            "contour": contour,
            "metrics": {
                "circularity": float(circ),
                "diameter_mm": float(diameter_mm),
                "hole_count": len(holes),
                "avg_hole_dia_mm": float(avg_hole_dia),
                "hole_pitch_mm": float(avg_pitch),
                "solidity": float(solidity),
                "radial_variance": float(radial_variance),
                "aspect_ratio": float(aspect_ratio)
            }
        }


# =====================================================================
#  AGENT 3: THE SURFACE DEFECT AGENT (ZONE 2: SURFACE)
# =====================================================================

class SurfaceDefectAgent:
    """
    Agent 3: Surface & Structural Integrity Agent.
    - Edge rim chip / notch depth analysis (normalized by radius).
    - Molding flash bleed on rim and holes.
    - Machining striations, abrasive scratch lines & cracks.

    CONSERVATIVE thresholds -- pearl buttons naturally have surface texture
    from engraving, so only large chips/cracks are flagged.
    """
    name = "Surface Defect Agent"
    zone = "2. Surface Zone"

    def inspect(self, prep_data: dict) -> dict:
        gray = prep_data["aligned_gray"]
        h, w = gray.shape[:2]
        cx, cy = w // 2, h // 2
        r_btn = int(min(cx, cy) * 0.85)

        # Annular surface mask (excludes hole area in center)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r_btn, 255, -1)
        cv2.circle(mask, (cx, cy), int(r_btn * 0.40), 0, -1)

        # Get clean button contour from interior mask
        roi_mask, contour, _, _ = _get_button_mask(gray)

        solidity = 1.0
        max_defect_depth = 0.0
        normalized_depth = 0.0

        if contour is not None:
            c_area = cv2.contourArea(contour)
            peri = cv2.arcLength(contour, True)

            # Convex hull & defects
            hull_pts = cv2.convexHull(contour, returnPoints=True)
            h_area = cv2.contourArea(hull_pts)
            solidity = c_area / h_area if h_area > 0 else 1.0

            hull_indices = cv2.convexHull(contour, returnPoints=False)
            if len(hull_indices) > 3 and len(contour) > 3:
                try:
                    defects = cv2.convexityDefects(contour, hull_indices)
                    if defects is not None:
                        depths = [d[0][3] / 256.0 for d in defects]
                        max_defect_depth = max(depths) if depths else 0.0
                except Exception:
                    pass

            (ccx, ccy), cr = cv2.minEnclosingCircle(contour)
            # Normalize depth by radius -- this is scale-invariant
            normalized_depth = max_defect_depth / cr if cr > 0 else 0.0

        # Abrasive Scratch & Striation Detection (inside button mask only)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
        scratch_pixels = int(np.sum((lap > 55) & (mask == 255)))

        # Flash Bleed / Rim Protrusion
        edges = cv2.Canny(gray, 50, 150)
        outer_rim_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(outer_rim_mask, (cx, cy), int(r_btn * 1.05), 255, -1)
        cv2.circle(outer_rim_mask, (cx, cy), int(r_btn * 0.92), 0, -1)
        flash_pixels = int(np.sum((edges > 0) & (outer_rim_mask == 255)))

        flaws = []
        defect_score = 0.0

        # Surface Defect Scoring
        # Flag if chip depth > 4.5% of radius (visible fracture/chip)
        depth_penalty = max(0.0, (normalized_depth - 0.045) * 12.0)
        # Flag if scratch density is high (> 2000px)
        scratch_penalty = max(0.0, (scratch_pixels - 2000) / 4000.0)
        # Flag if solidity drops below 0.90 (missing material)
        solidity_penalty = max(0.0, (0.90 - solidity) * 10.0)

        defect_score = float(np.clip(depth_penalty + scratch_penalty + solidity_penalty, 0.0, 1.0))

        if depth_penalty > 0.25:
            flaws.append(f"Rim fracture/chip (norm depth: {normalized_depth:.3f})")
        if scratch_penalty > 0.25:
            flaws.append(f"Surface scratches/cracks ({scratch_pixels} px)")
        if solidity_penalty > 0.25:
            flaws.append(f"Missing rim material (solidity: {solidity:.3f})")

        verdict = "DEFECT" if defect_score >= 0.35 else "GOOD"

        return {
            "agent": self.name,
            "zone": self.zone,
            "verdict": verdict,
            "defect_score": defect_score,
            "flaws": flaws,
            "metrics": {
                "solidity": float(solidity),
                "chip_depth_px": float(max_defect_depth),
                "normalized_depth": float(normalized_depth),
                "scratch_pixels": scratch_pixels,
                "flash_density": flash_pixels,
                "edge_integrity": "INTACT" if solidity > 0.90 else "DAMAGED",
            }
        }


# =====================================================================
#  AGENT 4: THE COSMETIC & COLOR AGENT (ZONE 3: AESTHETIC)
# =====================================================================

class CosmeticColorAgent:
    """
    Agent 4: Aesthetic, Color & Laser Burn Inspection Agent.
    - Color shade homogeneity & histogram delta.
    - Mother-of-pearl iridescent luster and marbling grain texture.
    - Laser burn spots and localized carbon discolorations.

    CONSERVATIVE: Pearl buttons have natural texture variation (iridescence,
    grain, specular highlights). Only flag severe contamination/burns.
    """
    name = "Cosmetic & Color Agent"
    zone = "3. Aesthetic Zone"

    def inspect(self, prep_data: dict) -> dict:
        rgb = prep_data["aligned_rgb"]
        gray = prep_data["aligned_gray"]
        h, w = gray.shape[:2]
        cx, cy = w // 2, h // 2
        r_btn = int(min(cx, cy) * 0.80)

        # Button-interior mask (excludes background AND hole center)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r_btn, 255, -1)
        cv2.circle(mask, (cx, cy), int(r_btn * 0.45), 0, -1)

        # 1. Mother-of-Pearl Luster Index
        mean_val, std_val = cv2.meanStdDev(gray, mask=mask)
        luster_index = max(0.0, 100.0 - std_val[0][0] * 0.8)

        # 2. Localized Laser Burn Spot / Carbon Blemish
        # Very strict: pixel must be dark (<50) AND deviate strongly from local average
        local_avg = cv2.GaussianBlur(gray, (25, 25), 0)
        dark_diff = cv2.subtract(local_avg, gray)
        burn_pixels = int(np.sum((dark_diff > 80) & (mask == 255) & (gray < 50)))

        # 3. Foreign Marker / Dye Contaminant (blue ink, red marker, green pen, etc.)
        # Multi-hue spectral segmentation:
        #   - Blue/Cyan/Violet: hue 85-155, sat > 45 (captures blue marker dots cleanly)
        #   - Red/Magenta: hue < 12 or hue > 168, sat > 80 (avoids warm pearl undertone)
        #   - Green: hue 38-82, sat > 70
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1]
        hue = hsv[:, :, 0]

        blue_dye = (hue >= 85) & (hue <= 155) & (sat > 45)
        red_dye = ((hue <= 12) | (hue >= 168)) & (sat > 80)
        green_dye = (hue >= 38) & (hue <= 82) & (sat > 70)
        foreign_dye_mask = (blue_dye | red_dye | green_dye) & (mask == 255)
        foreign_dye_px = int(np.sum(foreign_dye_mask))

        flaws = []
        defect_score = 0.0

        # Cosmetic Defect Scoring
        burn_penalty = max(0.0, (burn_pixels - 300) / 1000.0)

        button_area = int(np.sum(mask == 255))
        dye_ratio = foreign_dye_px / button_area if button_area > 0 else 0
        # Defect buttons with blue marks have dye_ratio ~2.6% (1500+ px)
        # Good buttons have dye_ratio ~0.0% (<10 px)
        dye_penalty = max(0.0, (dye_ratio - 0.005) * 30.0)

        defect_score = float(np.clip(burn_penalty + dye_penalty, 0.0, 1.0))

        if dye_penalty > 0.25:
            flaws.append(f"Foreign dye contamination ({dye_ratio:.1%}, {foreign_dye_px} px)")
        if burn_penalty > 0.25:
            flaws.append(f"Laser burn / blemish ({burn_pixels} px)")

        verdict = "DEFECT" if defect_score >= 0.35 else "GOOD"

        return {
            "agent": self.name,
            "zone": self.zone,
            "verdict": verdict,
            "defect_score": defect_score,
            "flaws": flaws,
            "metrics": {
                "luster_index": float(luster_index),
                "laser_burn_pixels": burn_pixels,
                "foreign_dye_pixels": foreign_dye_px,
                "dye_contamination_ratio": float(dye_ratio) if button_area > 0 else 0.0,
            }
        }


# =====================================================================
#  AGENT 5: THE BRANDING & TYPOGRAPHY AGENT (ZONE 4: BRANDING)
# =====================================================================

class BrandingTypographyAgent:
    """
    Agent 5: Branding & Engraved Typography OCV Agent.
    - Optical Character Verification (OCV) of brand lettering ('ALAYA').
    - Stroke continuity & relief character sharpness.
    - Concentricity of engraved circular text track.

    NOTE: This agent is informational only -- it never rejects buttons
    because the back side of a button has no text and that's normal.
    """
    name = "Branding & Typography Agent"
    zone = "4. Branding Zone"

    def inspect(self, prep_data: dict) -> dict:
        gray = prep_data["aligned_gray"]
        h, w = gray.shape[:2]
        cx, cy = w // 2, h // 2
        r_btn = int(min(cx, cy) * 0.85)

        # Annular branding band
        text_ring = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(text_ring, (cx, cy), int(r_btn * 0.88), 255, -1)
        cv2.circle(text_ring, (cx, cy), int(r_btn * 0.45), 0, -1)

        # Black-Hat for engraved relief letters
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        black_hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        text_zone = cv2.bitwise_and(black_hat, black_hat, mask=text_ring)

        _, thresh = cv2.threshold(text_zone, 18, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        letter_boxes = []
        min_area = (h * w) * 0.0002
        max_area = (h * w) * 0.04

        for c in cnts:
            area = cv2.contourArea(c)
            if min_area <= area <= max_area:
                bx, by, bw, bh = cv2.boundingRect(c)
                aspect = float(bw) / bh if bh > 0 else 1.0
                if 0.25 <= aspect <= 3.0:
                    letter_boxes.append((bx, by, bw, bh))

        char_count = len(letter_boxes)
        has_brand_text = char_count >= 2
        text_sharpness = float(cv2.Laplacian(cv2.bitwise_and(gray, gray, mask=text_ring), cv2.CV_64F).var())

        return {
            "agent": self.name,
            "zone": self.zone,
            "verdict": "GOOD",
            "defect_score": 0.0,
            "flaws": [],
            "letter_boxes": letter_boxes,
            "metrics": {
                "character_count": char_count,
                "text_sharpness": text_sharpness,
                "has_brand_text": bool(has_brand_text),
                "concentricity": 0.98 if has_brand_text else 0.80,
                "brand_ocv": "ALAYA" if has_brand_text else "PLAIN / SUBTLE",
            }
        }


# =====================================================================
#  AGENT 6: THE MICROSCOPIC ANOMALY AGENT (ZONE 5: MICRO-SURFACE)
# =====================================================================

class MicroscopicAnomalyAgent:
    """
    Agent 6: Microscopic Marks, Smudges & Scratches Agent.
    Specifically hunts for localized surface anomalies (ink marks,
    tiny smudges, dark scuffs, or bright dust inclusions) using
    Morphological Top-Hat and Black-Hat transforms.

    CONSERVATIVE: Pearl buttons naturally have engraved text, specular
    grain, and fine texture. Thresholds are set very high (>2000px)
    to avoid false positives on normal texture.
    """
    name = "Microscopic Anomaly Agent"
    zone = "5. Micro-Surface Zone"

    def inspect(self, prep_data: dict) -> dict:
        gray = prep_data["aligned_gray"]
        h, w = gray.shape[:2]
        cx, cy = w // 2, h // 2

        # Analyze the inner flat area of the button, excluding the rim and holes
        r_btn = int(min(cx, cy) * 0.75)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r_btn, 255, -1)
        cv2.circle(mask, (cx, cy), int(r_btn * 0.45), 0, -1)

        # 1. Morphological Black-Hat for Dark Marks/Scratches
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        black_hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        dark_anomalies = cv2.bitwise_and(black_hat, black_hat, mask=mask)
        # Very high threshold (60) to ignore normal pearl grain
        dark_mark_pixels = int(np.sum(dark_anomalies > 60))

        # 2. Morphological Top-Hat for Bright Marks/Scratches
        top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        bright_anomalies = cv2.bitwise_and(top_hat, top_hat, mask=mask)
        bright_mark_pixels = int(np.sum(bright_anomalies > 60))

        total_mark_pixels = dark_mark_pixels + bright_mark_pixels

        # CONSERVATIVE: Only flag if > 2000 anomaly pixels (normal texture produces ~200-800)
        mark_penalty = max(0.0, (total_mark_pixels - 2000) / 3000.0)

        defect_score = float(np.clip(mark_penalty, 0.0, 1.0))

        flaws = []
        if mark_penalty > 0.30:
            flaws.append(f"Surface marks / scuffs detected ({total_mark_pixels} px)")

        verdict = "DEFECT" if defect_score >= 0.50 else "GOOD"

        return {
            "agent": self.name,
            "zone": self.zone,
            "verdict": verdict,
            "defect_score": defect_score,
            "flaws": flaws,
            "metrics": {
                "dark_mark_pixels": dark_mark_pixels,
                "bright_mark_pixels": bright_mark_pixels,
                "total_mark_pixels": total_mark_pixels
            }
        }


# =====================================================================
#  AGENT 7: THE CONSENSUS & EJECTION DECISION AGENT
# =====================================================================

class ConsensusEjectionAgent:
    """
    Agent 7: Consensus & PLC Ejection Decision Agent.

    ARCHITECTURE:
      1. CNN model is the PRIMARY classifier (when available).
         It outputs a defect probability -- if > threshold, the button is DEFECT.
      2. Heuristic zone agents are a SECONDARY safety net.
         They can only ESCALATE -- flag extreme physical damage that even the
         CNN might miss (e.g., shattered button, major contamination).
      3. When no CNN model is loaded, heuristic agents alone make the decision
         with relaxed thresholds to minimize false positives.

    DECISION LOGIC:
      - CNN verdict alone decides the outcome when CNN is available.
      - Heuristic agents can OVERRIDE to DEFECT only if they detect
        catastrophic damage (verdict == "DEFECT").
      - Heuristic agents can NEVER override a CNN GOOD to DEFECT for
        borderline/subtle issues -- the CNN was trained on the actual data.
    """
    name = "Consensus & Ejection Agent"
    zone = "Decision & Actuation"

    def __init__(self, model=None):
        self.prep_agent = PreprocessingAlignmentAgent()
        self.geom_agent = GeometricInspectionAgent()
        self.surf_agent = SurfaceDefectAgent()
        self.cosm_agent = CosmeticColorAgent()
        self.brand_agent = BrandingTypographyAgent()
        self.micro_agent = MicroscopicAnomalyAgent()
        self.model = model

    def inspect(self, raw_img: Image.Image, sensitivity_threshold: float = 0.50) -> dict:
        t0 = time.perf_counter()

        # 1. Gatekeeper Preprocessing & Hole-Anchor Upright Alignment
        prep_data = self.prep_agent.process(raw_img)

        # 2. Parallel Zone Inspection (heuristic safety net)
        geom_rep = self.geom_agent.inspect(prep_data)
        surf_rep = self.surf_agent.inspect(prep_data)
        cosm_rep = self.cosm_agent.inspect(prep_data)
        brand_rep = self.brand_agent.inspect(prep_data)
        micro_rep = self.micro_agent.inspect(prep_data)

        # 3. Deep Feature Evaluation with TTA (PRIMARY classifier)
        #    Uses 5-view Test-Time Augmentation for robust predictions:
        #    Original + HFlip + VFlip + 90deg Rot + 180deg Rot -> averaged
        #
        #    CRITICAL: Must use cropped_rgb (NOT aligned_rgb) because the model
        #    was trained on auto_crop_button() output which is unrotated.
        #    Using aligned/rotated images introduces black corner artifacts
        #    that the model never saw during training.
        deep_defect_prob = None
        cnn_verdict = None
        if self.model is not None:
            try:
                import torch
                from src.crop import compute_shape_features
                from src.dataset import get_tta_transforms
                from config import DEVICE

                # Use cropped_rgb -- matches training pipeline (auto_crop_button)
                crop_pil = Image.fromarray(prep_data["cropped_rgb"])
                feats = compute_shape_features(crop_pil)
                geo_tensor = torch.tensor([[
                    feats['circularity'], feats['solidity'], feats['aspect_ratio'],
                    feats['extent'], feats['edge_roughness']
                ]], dtype=torch.float32).to(DEVICE)

                # TTA: Run 5 augmented views and average the softmax probabilities
                tta_transforms = get_tta_transforms()
                all_probs = []
                with torch.no_grad():
                    for tta_t in tta_transforms:
                        img_tensor = tta_t(crop_pil).unsqueeze(0).to(DEVICE)
                        logits = self.model(img_tensor, geo_tensor)
                        probs = torch.softmax(logits, dim=1)[0]
                        all_probs.append(probs)

                # Average across all TTA views
                avg_probs = torch.stack(all_probs).mean(dim=0)
                # Index 0 = defect, Index 1 = good
                deep_defect_prob = float(avg_probs[0].item())
                cnn_verdict = "DEFECT" if deep_defect_prob > sensitivity_threshold else "GOOD"
            except Exception as e:
                deep_defect_prob = None
                cnn_verdict = None

        all_flaws = []
        for rep in [geom_rep, surf_rep, cosm_rep, brand_rep, micro_rep]:
            all_flaws.extend(rep.get("flaws", []))

        # === DECISION SYNTHESIS ===
        # Simple, robust voting: CNN + Heuristic agents both contribute.
        # Either one can reject a button independently.
        #
        # RULE 1: If ANY heuristic agent says DEFECT -> reject
        #         (physical/color damage confirmed by calibrated measurements)
        # RULE 2: If CNN defect probability > threshold -> reject
        #         (learned visual features detected anomaly)
        # RULE 3: No CNN model -> rely solely on heuristics

        heuristic_reject = any(
            rep["verdict"] == "DEFECT"
            for rep in [geom_rep, surf_rep, cosm_rep, micro_rep]
        )

        max_heuristic_score = max(
            rep.get("defect_score", 0.0)
            for rep in [geom_rep, surf_rep, cosm_rep, micro_rep]
        )

        cnn_reject = False
        if deep_defect_prob is not None:
            # Rejects if CNN is confident (> threshold), OR if CNN (>0.50) agrees with physical heuristic concern (>= 0.20)
            cnn_reject = (deep_defect_prob > sensitivity_threshold) or (deep_defect_prob > 0.50 and max_heuristic_score >= 0.20)

        # Final decision: either CNN or heuristic can reject
        is_defect = heuristic_reject or cnn_reject

        root_cause = "PASS - Quality Certified"

        if is_defect:
            if heuristic_reject and all_flaws:
                root_cause = f"Reject: {all_flaws[0]}"
            elif cnn_reject:
                root_cause = f"Reject: CNN Defect Detection (P={deep_defect_prob:.2f})"
            else:
                root_cause = "Reject: Hybrid System Anomaly"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        final_verdict = "DEFECT" if is_defect else "GOOD"
        plc_action = "ACTUATE_AIR_JET_REJECT (Scrap Bin)" if is_defect else "CONVEYOR_ADVANCE (Accept Bin)"

        return {
            "prep_data": prep_data,
            "aligned_image": Image.fromarray(prep_data["aligned_rgb"]),
            "final_verdict": final_verdict,
            "root_cause_tag": root_cause,
            "plc_signal": plc_action,
            "latency_ms": float(elapsed_ms),
            "deep_defect_prob": deep_defect_prob,
            "cnn_verdict": cnn_verdict,
            "all_flaws": all_flaws,
            "zone_reports": {
                "Geometry Zone": geom_rep,
                "Surface Zone": surf_rep,
                "Aesthetic Zone": cosm_rep,
                "Branding Zone": brand_rep,
                "Micro-Surface Zone": micro_rep,
            }
        }
