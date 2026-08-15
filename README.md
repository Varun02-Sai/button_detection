# Industrial Branded Shirt Button Quality Inspection System

Automated quality inspection system for shirt button manufacturing using a **Hybrid CNN + Multi-Agent Heuristic** pipeline.

## Architecture

```
Raw Image -> Preprocessing & Alignment (Agent 1)
                    |
          +---------+---------+------------------+------------------+------------------+
          |         |         |                  |                  |                  |
     Geometry   Surface   Aesthetic          Branding         Micro-Surface        CNN Model
     (Agent 2)  (Agent 3) (Agent 4)          (Agent 5)        (Agent 6)           (Primary)
          |         |         |                  |                  |                  |
          +---------+---------+------------------+------------------+------------------+
                    |
          Consensus & Ejection Decision (Agent 7)
                    |
           PASS / DEFECT Verdict
```

### 7 Specialized Industrial Agents

| Agent | Zone | Function |
|-------|------|----------|
| 1. Preprocessing & Alignment | Gatekeeper | Hole-axis rotation to 0 deg upright |
| 2. Geometric Inspection | Geometry | Circularity, diameter, hole count/pitch, radial variance |
| 3. Surface Defect | Surface | Rim chips, scratch detection, solidity analysis |
| 4. Cosmetic & Color | Aesthetic | Pearl luster, laser burns, foreign dye contamination |
| 5. Branding & Typography | Branding | OCV of "ALAYA" brand text, stroke continuity |
| 6. Microscopic Anomaly | Micro-Surface | Marks, smudges, scuffs via morphological transforms |
| 7. Consensus & Ejection | Decision | CNN-Primary + Heuristic Safety Net fusion |

## Project Structure

```
button_detection/
+-- app.py                  # Streamlit web dashboard (batch inspection UI)
+-- config.py               # Central configuration (paths, hyperparameters)
+-- prepare_data.py         # Dataset split script (train/val/test)
+-- requirements.txt        # Python dependencies
+-- README.md               # This file
+-- good/                   # Raw good button images (245 images)
+-- defect/                 # Raw defect button images (203 images)
+-- dataset/                # Processed train/val/test splits
+-- models/                 # Trained CNN model weights
|   +-- button_classifier_best.pth
+-- src/
    +-- __init__.py
    +-- industrial_agents.py  # 7-Agent inspection pipeline
    +-- model.py              # ButtonClassifier (ResNet18 + GeM + Geometric Features)
    +-- dataset.py            # PyTorch Dataset with augmentation
    +-- crop.py               # Button localization & shape feature extraction
    +-- perfect_crop.py       # Ultra-precision multi-space button cropper
    +-- train.py              # Training pipeline with early stopping
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the inspection dashboard
streamlit run app.py
```

## How It Works

1. **CNN Model (Primary)**: ResNet18 backbone with GeM pooling and geometric feature fusion. Trained on 245 good + 203 defect button images. This is the primary decision maker.

2. **Heuristic Safety Net (Secondary)**: 5 specialized agents analyze physical properties (shape, surface, texture, branding, micro-anomalies). They only override to DEFECT for catastrophic damage (broken buttons, severe chips).

3. **Decision Logic**: CNN verdict decides the outcome. Heuristic agents can escalate to DEFECT but never downgrade a CNN rejection.

## Dataset

- **Good buttons**: 245 images of perfect ALAYA branded pearl buttons
- **Defect buttons**: 203 images showing chips, cracks, missing holes, irregular shapes
- All images captured on dark inspection fixtures with industrial cameras
