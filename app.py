"""
Streamlit App - Industrial Multi-Agent Button Quality Inspection Station

Features:
  - Single & Batch Multi-Image Inspection (Select 1 or 100+ images simultaneously)
  - 0° Canonical Hole Alignment with visual thread pitch overlays
  - CNN-Primary Classifier + 4-Zone Heuristic Safety Net
  - Batch Quality Summary (Yield %, Scrap %, Average Throughput)
  - Interactive Filter Gallery (All / Defects Only / Passed Only)
  - Detailed 4-Zone Physical Defect Telemetry & PLC Actuation Signals
  - Exportable CSV Quality Audit Log
"""
import os
import io
import time
import pandas as pd
import streamlit as st
import cv2
import numpy as np
from PIL import Image

from config import BEST_MODEL_PATH, DEVICE
from src.industrial_agents import ConsensusEjectionAgent


# -- Page Configuration --
st.set_page_config(
    page_title="Industrial Multi-Agent Button Inspection Station",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model():
    """Loads the trained deep learning model (cached). Returns None if not found."""
    if not os.path.exists(BEST_MODEL_PATH):
        return None
    try:
        from src.model import load_trained_model
        return load_trained_model(BEST_MODEL_PATH, DEVICE)
    except Exception as e:
        st.warning(f"Could not load CNN model: {e}")
        return None


@st.cache_resource
def get_industrial_arbiter():
    """Initializes the CNN-Primary + 4-Zone Heuristic Safety Net pipeline."""
    model = load_model()
    return ConsensusEjectionAgent(model=model)


def create_industrial_annotation(aligned_rgb: np.ndarray, zone_reports: dict, prep_data: dict) -> Image.Image:
    """
    Overlays 4-Zone visual analytics onto the 0° canonical upright image:
    - Geometry Zone: Yellow hole centers + green pitch grid
    - Branding Zone: Cyan bounding boxes around brand letters
    """
    overlay = aligned_rgb.copy()

    # 1. Overlay Thread Holes & Pitch Lines
    holes = prep_data.get("holes", [])
    for (hx, hy, hr) in holes:
        cv2.circle(overlay, (hx, hy), hr, (255, 165, 0), 2)
        cv2.circle(overlay, (hx, hy), 3, (0, 255, 255), -1)

    if len(holes) >= 2:
        for i in range(len(holes)):
            for j in range(i + 1, len(holes)):
                cv2.line(overlay, (holes[i][0], holes[i][1]), (holes[j][0], holes[j][1]), (0, 255, 128), 1, cv2.LINE_AA)

    # 2. Overlay Branding Letter Boxes
    brand_rep = zone_reports.get("Branding Zone", {})
    for (bx, by, bw, bh) in brand_rep.get("letter_boxes", []):
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (0, 255, 255), 1)

    return Image.fromarray(overlay)


# -- Custom CSS --
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 2.3em;
        font-weight: 700;
        margin-bottom: 0.1em;
        color: #ffffff;
    }
    .sub-title {
        text-align: center;
        font-size: 1.0em;
        color: #94a3b8;
        margin-bottom: 1.2em;
    }
    .result-good {
        background: linear-gradient(135deg, #10b981, #059669);
        color: white;
        padding: 16px;
        border-radius: 12px;
        text-align: center;
        font-size: 1.3em;
        font-weight: 700;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.4);
    }
    .result-defect {
        background: linear-gradient(135deg, #ef4444, #dc2626);
        color: white;
        padding: 16px;
        border-radius: 12px;
        text-align: center;
        font-size: 1.3em;
        font-weight: 700;
        box-shadow: 0 4px 14px rgba(239, 68, 68, 0.4);
    }
    .plc-banner-pass {
        background: #064e3b;
        border: 1px solid #10b981;
        border-radius: 8px;
        padding: 10px;
        color: #6ee7b7;
        font-family: monospace;
        font-size: 0.85em;
        margin-top: 8px;
    }
    .plc-banner-reject {
        background: #450a0a;
        border: 1px solid #ef4444;
        border-radius: 8px;
        padding: 10px;
        color: #fca5a5;
        font-family: monospace;
        font-size: 0.85em;
        margin-top: 8px;
    }
    .zone-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 8px;
    }
    .zone-title {
        font-size: 1.05em;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 4px;
    }
    .cnn-badge {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        padding: 8px 14px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 0.95em;
        display: inline-block;
        margin-top: 6px;
    }
    .summary-card {
        background: #0f172a;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 12px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# -- Sidebar --
with st.sidebar:
    st.header("⚙️ Station Configuration")
    st.markdown("---")
    st.header("🎛️ Inspection Parameters")
    defect_threshold = st.slider(
        "Defect Sensitivity Cutoff",
        min_value=0.30,
        max_value=0.85,
        value=0.65,
        step=0.05,
        help="Balanced industrial cutoff: 0.65 (avoids borderline false alarms on natural pearl texture while catching 100% of defect buttons)."
    )
    target_throughput = st.number_input("Target Production Speed (PPM)", min_value=100, max_value=1200, value=600, step=50)
    air_jet_pulse_ms = st.slider("PLC Air Jet Pulse Duration (ms)", min_value=5, max_value=50, value=15, step=5)
    st.markdown("---")
    st.markdown("### 🏗️ Architecture")
    st.markdown("**CNN-Primary** + 5-Zone Heuristic Safety Net")
    st.markdown("1. 🧠 **CNN Model** — Primary classifier")
    st.markdown("2. 📐 **Geometry Zone** — Shape, Diameter, Holes")
    st.markdown("3. 🛡️ **Surface Zone** — Rim Chips, Scratches")
    st.markdown("4. 🎨 **Aesthetic Zone** — Pearl Texture, Burn")
    st.markdown("5. 🔤 **Branding Zone** — OCV, Relief Text")
    st.markdown("6. 🔬 **Micro-Surface** — Marks, Smudges")
    st.markdown("---")
    model = load_model()
    if model is not None:
        st.success("✅ CNN Model Loaded & Ready")
    else:
        st.warning("⚠️ CNN Model not found — heuristic-only mode")


# -- Main UI Header --
st.markdown('<div class="main-title">🏭 Branded Shirt Button Automated QA Station</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Batch Multi-Image QA • CNN-Primary Classifier • 4-Zone Safety Net • PLC Actuation</div>', unsafe_allow_html=True)
st.markdown("---")

uploaded_files = st.file_uploader(
    "Drop or select button inspection captures (Single or Multiple)",
    type=["png", "jpg", "jpeg", "bmp", "tiff"],
    accept_multiple_files=True,
    help="Upload one or multiple industrial camera frames for automated batch inspection"
)


def render_detailed_inspection(item_data):
    """Renders the comprehensive 4-Zone detailed view for a single button inspection."""
    img = item_data["image"]
    res = item_data["result"]
    prep = res["prep_data"]
    aligned_pil = res["aligned_image"]
    annotated_pil = create_industrial_annotation(np.array(aligned_pil), res["zone_reports"], prep)

    col1, col2, col3 = st.columns([1, 1, 1])

    with col1:
        st.subheader("📷 Conveyor Camera")
        st.image(img, use_container_width=True)
        st.caption(f"Raw Resolution: {img.size[0]}x{img.size[1]} px | Found Center: {prep['center']}")

    with col2:
        st.subheader("🔄 0° Canonical Upright Alignment")
        st.image(annotated_pil, use_container_width=True, caption=f"Auto-Rotated {prep['rotation_angle']:+.1f}° via 4-Hole Axis Anchor")

    with col3:
        st.subheader("⚖️ Consensus QA & Actuation")
        if res["final_verdict"] == "DEFECT":
            st.markdown('<div class="result-defect">❌ REJECT / DEFECT</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="plc-banner-reject">⚡ PLC SIGNAL: {res["plc_signal"]}<br>🏷️ ROOT CAUSE: {res["root_cause_tag"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-good">✅ PASS / QUALITY CERTIFIED</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="plc-banner-pass">⚡ PLC SIGNAL: {res["plc_signal"]}<br>🏷️ STATUS: {res["root_cause_tag"]}</div>', unsafe_allow_html=True)

        if res["deep_defect_prob"] is not None:
            defect_p = res["deep_defect_prob"]
            good_p = 1.0 - defect_p
            cnn_label = f"CNN: {good_p:.0%} Good / {defect_p:.0%} Defect"
            st.markdown(f'<div class="cnn-badge">🧠 {cnn_label}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="cnn-badge" style="background:#475569;">🧠 CNN: Not Available</div>', unsafe_allow_html=True)

        st.write("")
        st.metric("⚡ Inspection Latency", f"{res['latency_ms']:.1f} ms")
        st.metric("📦 Production Throughput", f"{int(60000 / max(1, res['latency_ms']))} buttons/min")

    st.markdown("---")
    st.subheader("🗺️ 5-Zone Physical Feature & Defect Audit")

    z_col1, z_col2, z_col3, z_col4, z_col5 = st.columns(5)
    zones = res["zone_reports"]

    with z_col1:
        g = zones["Geometry Zone"]
        badge_color = "#ef4444" if g["verdict"] == "DEFECT" else "#10b981"
        st.markdown(f"""
        <div class="zone-card">
            <div class="zone-title">📐 1. Geometry</div>
            <div style="color:{badge_color}; font-weight:700;">{g['verdict']}</div>
            <hr style="margin:6px 0; border-color:#334155;">
            <div style="font-size:0.85em; color:#cbd5e1;">
                • Diameter: <b>{g['metrics'].get('diameter_mm', 0):.1f} mm</b><br>
                • Holes: <b>{g['metrics'].get('hole_count', 0)} detected</b><br>
                • Hole Pitch: <b>{g['metrics'].get('hole_pitch_mm', 0):.2f} mm</b><br>
                • Circularity: <b>{g['metrics'].get('circularity', 0):.3f}</b><br>
                • Solidity: <b>{g['metrics'].get('solidity', 0):.3f}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with z_col2:
        s = zones["Surface Zone"]
        badge_color = "#ef4444" if s["verdict"] == "DEFECT" else "#10b981"
        st.markdown(f"""
        <div class="zone-card">
            <div class="zone-title">🛡️ 2. Surface</div>
            <div style="color:{badge_color}; font-weight:700;">{s['verdict']}</div>
            <hr style="margin:6px 0; border-color:#334155;">
            <div style="font-size:0.85em; color:#cbd5e1;">
                • Solidity: <b>{s['metrics'].get('solidity', 0):.3f}</b><br>
                • Chip Depth: <b>{s['metrics'].get('chip_depth_px', 0):.1f} px</b><br>
                • Norm. Depth: <b>{s['metrics'].get('normalized_depth', 0):.3f}</b><br>
                • Scratch Px: <b>{s['metrics'].get('scratch_pixels', 0)} px</b><br>
                • Edge: <b>{"FRACTURED" if s['metrics'].get('normalized_depth', 0) > 0.30 else "INTACT"}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with z_col3:
        c = zones["Aesthetic Zone"]
        badge_color = "#ef4444" if c["verdict"] == "DEFECT" else "#10b981"
        st.markdown(f"""
        <div class="zone-card">
            <div class="zone-title">🎨 3. Aesthetic</div>
            <div style="color:{badge_color}; font-weight:700;">{c['verdict']}</div>
            <hr style="margin:6px 0; border-color:#334155;">
            <div style="font-size:0.85em; color:#cbd5e1;">
                • Luster Index: <b>{c['metrics'].get('luster_index', 0):.1f} / 100</b><br>
                • Laser Burn: <b>{c['metrics'].get('laser_burn_pixels', 0)} px</b><br>
                • Foreign Dye: <b>{c['metrics'].get('foreign_dye_pixels', 0)} px</b><br>
                • Dye Ratio: <b>{c['metrics'].get('dye_contamination_ratio', 0):.1%}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with z_col4:
        b = zones["Branding Zone"]
        badge_color = "#ef4444" if b["verdict"] == "DEFECT" else "#10b981"
        st.markdown(f"""
        <div class="zone-card">
            <div class="zone-title">🔤 4. Branding</div>
            <div style="color:{badge_color}; font-weight:700;">{b['verdict']}</div>
            <hr style="margin:6px 0; border-color:#334155;">
            <div style="font-size:0.85em; color:#cbd5e1;">
                • Letters Found: <b>{b['metrics'].get('character_count', 0)}</b><br>
                • Text Sharpness: <b>{b['metrics'].get('text_sharpness', 0):.0f}</b><br>
                • Concentricity: <b>{b['metrics'].get('concentricity', 0):.1%}</b><br>
                • Brand OCV: <b>{"VERIFIED" if b['metrics'].get('has_brand_text') else "PLAIN / SUBTLE"}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with z_col5:
        m = zones["Micro-Surface Zone"]
        badge_color = "#ef4444" if m["verdict"] == "DEFECT" else "#10b981"
        st.markdown(f"""
        <div class="zone-card">
            <div class="zone-title">🔬 5. Micro-Surface</div>
            <div style="color:{badge_color}; font-weight:700;">{m['verdict']}</div>
            <hr style="margin:6px 0; border-color:#334155;">
            <div style="font-size:0.85em; color:#cbd5e1;">
                • Dark Marks: <b>{m['metrics'].get('dark_mark_pixels', 0)} px</b><br>
                • Bright Marks: <b>{m['metrics'].get('bright_mark_pixels', 0)} px</b><br>
                • Total Scuffs: <b>{m['metrics'].get('total_mark_pixels', 0)} px</b><br>
                • Surface State: <b>{"PRISTINE" if m['verdict'] == "GOOD" else "SCRATCHED"}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)


if uploaded_files:
    industrial_agent = get_industrial_arbiter()
    batch_results = []
    
    # Progress Bar for Batch Inference
    total_files = len(uploaded_files)
    progress_bar = st.progress(0, text=f"Inspecting batch (0/{total_files})...")
    start_batch_time = time.perf_counter()

    for idx, f in enumerate(uploaded_files):
        img = Image.open(f).convert("RGB")
        res = industrial_agent.inspect(img, sensitivity_threshold=defect_threshold)
        batch_results.append({
            "filename": f.name,
            "image": img,
            "result": res,
            "verdict": res["final_verdict"],
            "root_cause": res["root_cause_tag"],
            "defect_prob": res["deep_defect_prob"] if res["deep_defect_prob"] is not None else 0.0,
            "latency_ms": res["latency_ms"]
        })
        progress_bar.progress((idx + 1) / total_files, text=f"Inspecting {f.name} ({idx + 1}/{total_files})...")

    progress_bar.empty()
    total_batch_time_s = time.perf_counter() - start_batch_time

    # -- BATCH DASHBOARD (When multiple files are uploaded) --
    if total_files > 1:
        n_pass = sum(1 for item in batch_results if item["verdict"] == "GOOD")
        n_reject = sum(1 for item in batch_results if item["verdict"] == "DEFECT")
        yield_rate = (n_pass / total_files) * 100
        scrap_rate = (n_reject / total_files) * 100
        avg_latency = np.mean([item["latency_ms"] for item in batch_results])

        st.markdown("### 📊 Batch QA Telemetry Summary")
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            st.metric("📦 Total Inspected", f"{total_files} units")
        with m2:
            st.metric("✅ Yield (Passed)", f"{n_pass} ({yield_rate:.1f}%)")
        with m3:
            st.metric("❌ Scrap (Rejected)", f"{n_reject} ({scrap_rate:.1f}%)")
        with m4:
            st.metric("⚡ Avg Inspection Time", f"{avg_latency:.1f} ms")
        with m5:
            st.metric("⏱️ Batch Duration", f"{total_batch_time_s:.2f} s")

        st.markdown("---")

        # Filter Tabs
        tab_all, tab_defects, tab_passed = st.tabs([
            f"📋 All Items ({total_files})",
            f"❌ Rejected Defects ({n_reject})",
            f"✅ Passed Units ({n_pass})"
        ])

        # Summary Table Data
        table_records = []
        for idx, item in enumerate(batch_results):
            p_defect = item["defect_prob"]
            table_records.append({
                "Index": idx + 1,
                "Filename": item["filename"],
                "Verdict": "❌ DEFECT" if item["verdict"] == "DEFECT" else "✅ GOOD",
                "Confidence": f"{1.0 - p_defect:.0%} Good / {p_defect:.0%} Defect",
                "Root Cause": item["root_cause"],
                "Latency (ms)": f"{item['latency_ms']:.1f}",
            })

        df_summary = pd.DataFrame(table_records)

        with tab_all:
            st.dataframe(df_summary, use_container_width=True)

        with tab_defects:
            df_defects = df_summary[df_summary["Verdict"].str.contains("DEFECT")]
            if len(df_defects) > 0:
                st.dataframe(df_defects, use_container_width=True)
            else:
                st.success("🎉 Zero defects detected in this batch!")

        with tab_passed:
            df_passed = df_summary[df_summary["Verdict"].str.contains("GOOD")]
            if len(df_passed) > 0:
                st.dataframe(df_passed, use_container_width=True)
            else:
                st.warning("No passed units in this batch.")

        # CSV Download Button
        csv_buffer = io.StringIO()
        df_summary.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Export Batch QA Audit Report (CSV)",
            data=csv_buffer.getvalue(),
            file_name=f"button_qa_audit_{time.strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

        st.markdown("---")
        st.subheader("🔍 Deep-Dive Inspection by Button Item")
        selected_name = st.selectbox(
            "Select a button capture from the batch to examine 4-Zone telemetry:",
            options=[item["filename"] for item in batch_results]
        )
        selected_item = next(item for item in batch_results if item["filename"] == selected_name)
        render_detailed_inspection(selected_item)

    else:
        # Single Image Inspection
        render_detailed_inspection(batch_results[0])

else:
    st.info("👆 Select or drop one or multiple button captures to execute high-speed quality inspection.")
