import os
import sys
import numpy as np
import torch
import streamlit as st
import plotly.graph_objects as go
import pandas as pd

# Add src to system path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from utils import (
    JOINT_NAMES, EDGES, CLASS_NAMES,
    normalize_skeleton, compute_bone_features, sliding_window_seq
)
from stgcn import STGCN
from feedback_engine import FeedbackEngine, compute_joint_angles

# Page configuration
st.set_page_config(
    page_title="Stroke Rehabilitation ST-GCN & Explainable LLM",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #4F46E5, #06B6D4, #10B981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #9CA3AF;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: rgba(31, 41, 55, 0.6);
        border: 1px solid rgba(75, 85, 99, 0.4);
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #60A5FA;
    }
    .metric-lbl {
        font-size: 0.85rem;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .card-correct {
        background: rgba(6, 95, 70, 0.4);
        border: 2px solid #10B981;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
    }
    .card-incorrect {
        background: rgba(146, 64, 14, 0.4);
        border: 2px solid #F59E0B;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
    }
    .card-title {
        font-size: 1.4rem;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .feedback-box {
        background-color: #1F2937;
        border-left: 4px solid #3B82F6;
        border-radius: 6px;
        padding: 16px;
        margin-top: 10px;
        font-size: 1.05rem;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_data():
    """Load preprocessed TRSP data, exercises tags, and best ST-GCN PyTorch model."""
    data_path = os.path.join("data", "processed", "X.npy")
    label_path = os.path.join("data", "processed", "y.npy")
    subj_path = os.path.join("data", "processed", "subjects.npy")
    ex_path = os.path.join("data", "processed", "exercises.npy")
    model_path = os.path.join("experiments", "best_model.pt")

    if not os.path.exists(data_path) or not os.path.exists(model_path):
        return None, None, None, None, None, None

    X = np.load(data_path)       # Shape: (N, 64, 25, 6)
    y = np.load(label_path)       # Shape: (N,)
    subjects = np.load(subj_path) # Shape: (N,)
    exercises = np.load(ex_path) if os.path.exists(ex_path) else np.array(["Upper Limb Reaching Exercise"] * len(y))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = STGCN(in_channels=6, num_classes=4).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
    else:
        model = checkpoint
        
    model.eval()
    return X, y, subjects, exercises, model, device


def detect_exercise_from_kinematics(seq_3d):
    """
    Automatically recognizes exercise type from 3D joint sequence trajectory (T, 25, 3).
    Joints: 5=ElbowLeft, 7=HandLeft, 9=ElbowRight, 11=HandRight
    """
    left_hand_disp = np.std(seq_3d[:, 7, :], axis=0)  # [dx, dy, dz]
    right_hand_disp = np.std(seq_3d[:, 11, :], axis=0)
    
    left_activity = np.sum(left_hand_disp)
    right_activity = np.sum(right_hand_disp)
    
    active_arm = "Left Arm" if left_activity > right_activity else "Right Arm"
    hand_disp = left_hand_disp if active_arm == "Left Arm" else right_hand_disp
    
    # Check X (Lateral displacement) vs Z (Depth forward displacement)
    if hand_disp[2] > hand_disp[0]:
        ex_name = f"Forward Reaching & Return ({active_arm})"
    else:
        ex_name = f"Side-to-Side Reaching & Return ({active_arm})"
        
    return ex_name


def parse_csv_sequence(csv_file_or_path):
    """Parses Joint_Positions.csv into (T, 25, 3) 3D array."""
    if isinstance(csv_file_or_path, str):
        data = pd.read_csv(csv_file_or_path, header=None).values.astype(np.float32)
    else:
        data = pd.read_csv(csv_file_or_path, header=None).values.astype(np.float32)
    
    total_rows = data.shape[0]
    T = total_rows // 25
    seq = data[:T * 25, :3].reshape(T, 25, 3)
    return seq


def preprocess_sequence(seq_3d):
    """
    Centers skeleton on SpineBase, computes bone features, and extracts (T=64, 25, 6) windows.
    """
    seq_norm = normalize_skeleton(seq_3d)
    bones = compute_bone_features(seq_norm)
    seq_combined = np.concatenate([seq_norm, bones], axis=-1)  # (T, 25, 6)
    
    # If sequence shorter than 64, pad; else slide window
    if len(seq_combined) < 64:
        pad_len = 64 - len(seq_combined)
        pad = np.tile(seq_combined[-1:], (pad_len, 1, 1))
        window = np.concatenate([seq_combined, pad], axis=0)
        windows = [window]
    else:
        windows = sliding_window_seq(seq_combined, window_size=64, stride=16)
        
    return windows, seq_norm


def plot_3d_skeleton(seq_frame, title_str=""):
    """Plots a single frame of 25 Kinect joints in 3D using Plotly."""
    fig = go.Figure()

    # Draw Joints
    fig.add_trace(go.Scatter3d(
        x=seq_frame[:, 0],
        y=seq_frame[:, 2],  # Depth Z on Y axis for perspective
        z=seq_frame[:, 1],  # Height Y on Z axis
        mode='markers+text',
        marker=dict(
            size=6,
            color='#3B82F6',
            opacity=0.9,
            line=dict(color='white', width=1)
        ),
        text=[f"{i}: {JOINT_NAMES[i]}" for i in range(25)],
        hoverinfo='text',
        name='Joints'
    ))

    # Draw Skeleton Bones
    for e1, e2 in EDGES:
        fig.add_trace(go.Scatter3d(
            x=[seq_frame[e1, 0], seq_frame[e2, 0]],
            y=[seq_frame[e1, 2], seq_frame[e2, 2]],
            z=[seq_frame[e1, 1], seq_frame[e2, 1]],
            mode='lines',
            line=dict(color='#10B981', width=4),
            hoverinfo='none',
            showlegend=False
        ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(title='X (Lateral)', range=[-1.0, 1.0]),
            yaxis=dict(title='Z (Depth)', range=[-1.0, 2.5]),
            zaxis=dict(title='Y (Vertical)', range=[-1.5, 1.0]),
            aspectmode='cube',
            camera=dict(eye=dict(x=1.5, y=-1.5, z=1.2))
        ),
        margin=dict(l=0, r=0, b=0, t=30),
        title=title_str,
        height=520,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig


# ── MAIN APPLICATION ────────────────────────────────────────────────────────
def main():
    st.markdown('<div class="main-title">Spatio-Temporal GNN with Explainable LLM Feedback</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Automated Stroke Rehabilitation Assessment Platform | <b>Project Review Prototype</b></div>', unsafe_allow_html=True)

    # Load data & model
    res = load_model_and_data()
    if res[0] is None:
        st.error("Error: Dataset or Trained Model not found.")
        return

    X, y, subjects, exercises, model, device = res

    # Sidebar Controls
    st.sidebar.image("https://img.icons8.com/color/96/medical-heart.png", width=64)
    st.sidebar.title("Control Panel")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("System Status")
    st.sidebar.markdown(f"**Hardware:** {'NVIDIA GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}")
    st.sidebar.markdown("**Evaluation Strategy:** 19-Fold Subject-LOSO")
    st.sidebar.markdown("**Completion Status:** <span class='badge-success'>60%+ Complete</span>", unsafe_allow_html=True)

    st.sidebar.markdown("---")
    st.sidebar.subheader("LLM API Configuration")
    gemini_key = st.sidebar.text_input("Gemini API Key (Optional)", type="password", help="Leave blank to use Clinical Rule-Based Fallback Engine")

    # Metrics top row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-val">19 Folds</div>
            <div class="metric-lbl">LOSO Evaluation</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-val">25 Joints</div>
            <div class="metric-lbl">Kinect v2 Skeletal Graph</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-val">ST-GCN</div>
            <div class="metric-lbl">Spatiotemporal GNN</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-val">Gemini 2.5</div>
            <div class="metric-lbl">Clinical Feedback Engine</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Main Tabs
    tab_eval, tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Exercise Recognition & Correctness Evaluator",
        "🎮 3D Skeleton Dataset Visualizer",
        "💡 Explainable LLM Clinical Feedback",
        "📊 Experimental Benchmarks",
        "📌 Project Review Summary"
    ])

    # ── TAB 1: EXERCISE RECOGNITION & CORRECTNESS EVALUATOR ─────────────────
    with tab_eval:
        st.subheader("Exercise Recognition & Execution Quality Assessment")
        st.write("Upload or input any exercise recording file/path. The system will **automatically identify the exercise movement type** and evaluate if execution is **Correct or Compensatory (Incorrect)**.")

        st.markdown("---")
        
        # Input selection method
        input_mode = st.radio("Select Input Method:", [
            "📁 Upload Joint_Positions.csv File",
            "🔗 Paste Folder / File Path",
            "⚡ Select Preset Demo Sample"
        ], horizontal=True, key="input_mode")

        active_seq_3d = None
        sample_source_name = ""

        if input_mode == "📁 Upload Joint_Positions.csv File":
            uploaded_file = st.file_uploader("Upload Joint_Positions.csv file from any exercise recording", type=["csv"], key="uploader_csv")
            if uploaded_file is not None:
                try:
                    active_seq_3d = parse_csv_sequence(uploaded_file)
                    sample_source_name = uploaded_file.name
                except Exception as e:
                    st.error(f"Error parsing uploaded CSV: {e}")

        elif input_mode == "🔗 Paste Folder / File Path":
            input_path = st.text_input(
                "Paste Recording Folder or Joint_Positions.csv Path:",
                value=r"archive\data_new\H01\Rch_Fwr_Bck_L",
                help="Example: archive/data_new/H01/Rch_Fwr_Bck_L or archive/data_new/P02/Rch_Fwr_Bck_R"
            )
            if input_path:
                target_csv = input_path if input_path.endswith(".csv") else os.path.join(input_path, "Joint_Positions.csv")
                if os.path.exists(target_csv):
                    try:
                        active_seq_3d = parse_csv_sequence(target_csv)
                        sample_source_name = os.path.basename(os.path.dirname(target_csv))
                    except Exception as e:
                        st.error(f"Error loading path: {e}")
                else:
                    st.warning(f"File path not found: {target_csv}")

        else: # Preset Demo Sample
            col_preset1, col_preset2, col_preset3 = st.columns(3)
            with col_preset1:
                if st.button("✅ Load Healthy Correct Sample (H01)", use_container_width=True):
                    st.session_state["preset_path"] = r"archive/data_new/H01/Rch_Fwr_Bck_L/Joint_Positions.csv"
            with col_preset2:
                if st.button("⚠️ Load Compensatory Lean Sample (H01)", use_container_width=True):
                    st.session_state["preset_path"] = r"archive/data_new/H01/Rch_Fwr_Bck_LnFwr_L/Joint_Positions.csv"
            with col_preset3:
                if st.button("🩺 Load Stroke Patient Sample (P02)", use_container_width=True):
                    st.session_state["preset_path"] = r"archive/data_new/P02/Rch_Fwr_Bck_R/Joint_Positions.csv"

            preset_target = st.session_state.get("preset_path", r"archive/data_new/H01/Rch_Fwr_Bck_L/Joint_Positions.csv")
            if os.path.exists(preset_target):
                active_seq_3d = parse_csv_sequence(preset_target)
                sample_source_name = preset_target

        # ── PROCESS & EVALUATE SEQUENCE ──────────────────────────────────────
        if active_seq_3d is not None:
            st.markdown("---")

            # 1. Automatic Exercise Type Recognition
            recognized_exercise = detect_exercise_from_kinematics(active_seq_3d)

            # 2. Preprocess sequence for ST-GCN model
            windows, seq_norm = preprocess_sequence(active_seq_3d)
            sample_X_eval = windows[0]  # (64, 25, 6)

            # 3. Model Inference for Correctness Prediction
            sample_tensor = torch.tensor(sample_X_eval, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(sample_tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                pred_label = np.argmax(probs)

            # ── RESULT DISPLAY CARDS ─────────────────────────────────────────
            col_card1, col_card2 = st.columns(2)
            with col_card1:
                st.markdown(f"""
                <div style="background: rgba(31, 41, 55, 0.6); border: 2px solid #3B82F6; border-radius: 12px; padding: 20px;">
                    <div style="color: #9CA3AF; font-size: 0.9rem; text-transform: uppercase;">RECOGNIZED EXERCISE TYPE</div>
                    <div style="font-size: 1.5rem; font-weight: 800; color: #60A5FA; margin-top: 4px;">🏋️ {recognized_exercise}</div>
                    <div style="margin-top: 8px; color: #D1D5DB; font-size: 0.95rem;">
                        <b>Source File:</b> <code>{sample_source_name}</code> | <b>Total Frames:</b> <code>{len(active_seq_3d)}</code>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with col_card2:
                if pred_label == 0:
                    st.markdown(f"""
                    <div class="card-correct">
                        <div style="color: #34D399; font-size: 0.9rem; text-transform: uppercase;">EXECUTION ASSESSMENT STATUS</div>
                        <div class="card-title" style="color: #34D399;">STATUS: CORRECT MOVEMENT ✅</div>
                        <div style="color: #D1D5DB; font-size: 0.95rem;">
                            Movement executed with proper biomechanical posture and minimal compensation.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="card-incorrect">
                        <div style="color: #FBBF24; font-size: 0.9rem; text-transform: uppercase;">EXECUTION ASSESSMENT STATUS</div>
                        <div class="card-title" style="color: #FBBF24;">STATUS: INCORRECT MOVEMENT ⚠️</div>
                        <div style="color: #D1D5DB; font-size: 0.95rem;">
                            <b>Detected Compensation:</b> <code>{CLASS_NAMES[pred_label]}</code> (Secondary muscle groups activated).
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── 3D VISUALIZATION & METRICS ────────────────────────────────────
            col_viz_l, col_viz_r = st.columns([1.4, 1.0])
            with col_viz_l:
                st.subheader("3D Skeletal Movement Viewer")
                f_idx = st.slider("Frame Index", 0, len(seq_norm) - 1, len(seq_norm) // 2, key="eval_frame_slider")
                fig_3d = plot_3d_skeleton(seq_norm[f_idx], title_str=f"3D Skeleton — Recognized: {recognized_exercise}")
                st.plotly_chart(fig_3d, use_container_width=True)

            with col_viz_r:
                st.subheader("ST-GCN Correctness Prediction")
                st.markdown(f"**Identified Exercise:** `{recognized_exercise}`")
                st.markdown(f"**Predicted Execution Quality:** `{CLASS_NAMES[pred_label]}`")
                st.markdown("<br>", unsafe_allow_html=True)

                st.write("##### Model Confidence Probabilities:")
                for i, name in CLASS_NAMES.items():
                    p = probs[i]
                    st.write(f"**{name}**: `{p * 100:.1f}%`")
                    st.progress(float(p))

                angles = compute_joint_angles(seq_norm[:64])

                st.markdown("---")
                st.write("##### Joint Angle Diagnostics:")
                for jname, val in angles.items():
                    st.write(f"• **{jname}**: `{val:.1f}°`")

                if st.button("💬 Generate Explainable Clinical Feedback", type="primary", key="eval_btn_llm"):
                    engine = FeedbackEngine(api_key=gemini_key if gemini_key else None)
                    res_eval = engine.generate(pred_class=int(pred_label), joint_angles=angles)
                    st.markdown('<div class="feedback-box">', unsafe_allow_html=True)
                    st.markdown(f"**Feedback Source:** `{res_eval['source']}`")
                    st.markdown(f"**Clinical Instruction:**\n\n{res_eval['feedback']}")
                    st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("Please upload a `Joint_Positions.csv` file, paste a file path, or select a preset demo sample above to begin recognition.")

    # ── TAB 2: 3D SKELETON DATASET VISUALIZER ────────────────────────────────
    with tab1:
        unique_subjects = sorted(list(set(subjects)))
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            selected_subject = st.selectbox("Select Dataset Subject", unique_subjects, index=0, key="ds_subj")
        with col_s2:
            subj_indices = np.where(subjects == selected_subject)[0]
            sample_idx = st.slider("Select Sequence Sample", 0, len(subj_indices) - 1, 0, key="ds_sample")
            real_idx_ds = subj_indices[sample_idx]

        sample_X_ds = X[real_idx_ds]        # (64, 25, 6)
        gt_label_ds = y[real_idx_ds]        # int

        # Inference
        sample_tensor_ds = torch.tensor(sample_X_ds, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            logits_ds = model(sample_tensor_ds)
            probs_ds = torch.softmax(logits_ds, dim=1).cpu().numpy()[0]
            pred_label_ds = np.argmax(probs_ds)

        col_left, col_right = st.columns([1.4, 1.0])

        with col_left:
            st.subheader("Dataset 3D Skeletal Movement Trajectory")
            frame_idx_ds = st.slider("Skeleton Frame (0 to 63)", 0, 63, 32, key="ds_frame")
            pos_frame_ds = sample_X_ds[frame_idx_ds, :, :3]  # (25, 3)
            fig_3d_ds = plot_3d_skeleton(pos_frame_ds, title_str=f"3D Skeleton — Ground Truth: {CLASS_NAMES[gt_label_ds]}")
            st.plotly_chart(fig_3d_ds, use_container_width=True)

        with col_right:
            st.subheader("ST-GCN Inference Results")
            is_correct_ds = (pred_label_ds == gt_label_ds)
            badge_class_ds = "badge-success" if is_correct_ds else "badge-warning"
            st.markdown(f"**Subject ID:** `{selected_subject}` | **Sample #:** `{real_idx_ds}`")
            st.markdown(f"**Ground Truth:** `{CLASS_NAMES[gt_label_ds]}`")
            st.markdown(f"**Predicted Class:** `<span class='{badge_class_ds}'>{CLASS_NAMES[pred_label_ds]}</span>`", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            st.write("##### Model Confidence Distribution:")
            for i, name in CLASS_NAMES.items():
                p = probs_ds[i]
                st.write(f"**{name}**: `{p * 100:.1f}%`")
                st.progress(float(p))

    # ── TAB 3: EXPLAINABLE LLM CLINICAL FEEDBACK ──────────────────────────────
    with tab2:
        st.subheader("Explainable AI Clinical Feedback System")
        st.write("Extracts joint angle diagnostics from skeletal telemetry and generates natural language clinical assessment.")

        pos_3d = X[0, :, :, :3]
        angles = compute_joint_angles(pos_3d)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Biomechanical Joint Angle Diagnostics")
            angle_data = []
            for jname, val in angles.items():
                angle_data.append({"Joint Metric": jname, "Mean Angle": f"{val:.1f}°"})
            st.table(pd.DataFrame(angle_data))

        with col_b:
            st.markdown("#### Clinical Context")
            st.markdown(f"**Detected Movement State:** `{CLASS_NAMES[y[0]]}`")
            st.success("Target movement executed cleanly with minimal compensatory motor behavior.")

        st.markdown("---")
        st.subheader("Generated Clinical Assessment & Patient Action Plan")

        if st.button("🚀 Generate Real-Time LLM Feedback", type="primary", key="llm_btn_tab2"):
            with st.spinner("Analyzing spatiotemporal features with Gemini AI Engine..."):
                engine = FeedbackEngine(api_key=gemini_key if gemini_key else None)
                result = engine.generate(pred_class=int(y[0]), joint_angles=angles)
                
            st.markdown('<div class="feedback-box">', unsafe_allow_html=True)
            st.markdown(f"**Feedback Source:** `{result['source']}`")
            st.markdown(f"**Clinical Instruction:**\n\n{result['feedback']}")
            st.markdown('</div>', unsafe_allow_html=True)

    # ── TAB 4: EXPERIMENTAL BENCHMARKS ────────────────────────────────────────
    with tab3:
        st.subheader("Phase 3 Evaluation: 19-Fold LOSO Benchmark Results")
        st.write("To prevent data leakage, evaluation was conducted using Leave-One-Subject-Out (LOSO) across all 10 healthy and 9 stroke subjects.")

        benchmarks = pd.DataFrame({
            "Model": ["SVM (RBF Kernel)", "Bi-LSTM (2-Layer)", "ST-GCN (Spatiotemporal Graph)"],
            "Accuracy": [0.8330, 0.6900, 0.6204],
            "Macro F1": [0.5810, 0.4300, 0.4329],
            "Evaluation Protocol": ["19-Fold LOSO", "19-Fold LOSO", "19-Fold LOSO"],
            "Hardware Acceleration": ["CPU (scikit-learn)", "CUDA RTX 4050", "CUDA RTX 4050"]
        })

        st.dataframe(benchmarks, use_container_width=True)

        st.markdown("#### Performance Analysis & Insights:")
        st.markdown("""
        - **SVM Baseline:** Achieves strong overall accuracy (83.3%) on flattened spatial statistical features, but exhibits class imbalance bias towards class 0 (`Correct`).
        - **ST-GCN Base Model:** Successfully models graph spatial topology (25 joints, physical linkages) and temporal dynamics across 64 frames.
        - **Phase 4 Upgrade Target:** Incorporating explicit joint angles into node feature vectors (expanding node channels from 6 to 9+) to boost ST-GCN Macro F1 past SVM.
        """)

    # ── TAB 5: PROJECT REVIEW SUMMARY ─────────────────────────────────────────
    with tab4:
        st.subheader("Project Review 1 — Completion Status & Roadmap")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### ✅ Completed Phases (Review 1 Ready)")
            st.markdown("""
            - **Phase 1: Literature Survey & Feasibility Study**
              - Comprehensive 7-paper survey across stroke telerehabilitation & GNNs.
              - Formulated problem: ST-GCN + Explainable LLM Feedback on TRSP dataset.
            - **Phase 2: Data Engineering & Preprocessing**
              - Processing 19 subjects (10 Healthy, 9 Stroke Patients).
              - Sliding window segmentation ($T=64$, stride=16), joint angle extraction, normalized bone vectors.
            - **Phase 3: Deep Model Architecture & Baseline Benchmarks**
              - Implemented 4-block ST-GCN with adaptive adjacency and thermal GPU regulation loop.
              - Completed 19-fold LOSO evaluation for SVM, Bi-LSTM, and ST-GCN.
              - Built Explainable LLM Feedback Engine (Gemini API + clinical rule fallback).
            """)

        with col2:
            st.markdown("### 🔮 Next Steps (Phase 4 & 5 Roadmap)")
            st.markdown("""
            - **Phase 4: Feature Augmentation & Loss Tuning**
              - Add explicit angular velocity features (9D node features).
              - Apply Focal Loss to balance rare compensation classes.
            - **Phase 5: Research Paper & Publication**
              - Compile IEEE BIBM / EMBC format paper in Overleaf.
              - Integrate qualitative clinician feedback validation.
            """)


if __name__ == "__main__":
    main()
