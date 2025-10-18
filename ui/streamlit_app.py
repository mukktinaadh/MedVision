"""Streamlit demo interface for MedVision."""
import streamlit as st
import torch
import numpy as np
from PIL import Image
import pandas as pd
from pathlib import Path
import sys
import cv2

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from medvision.inference.predictor import MedVisionPredictor
    from medvision.models.fusion_model import create_model
    MODEL_AVAILABLE = True
except ImportError:
    MODEL_AVAILABLE = False
    st.error("⚠️ MedVision package not installed. Run: pip install -e .")

# Page config
st.set_page_config(
    page_title="MedVision - Medical Report Analyzer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    font-weight: bold;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 1rem;
}
.stButton>button {
    width: 100%;
    background-color: #1f77b4;
    color: white;
    font-size: 1.1rem;
    padding: 0.75rem;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">🏥 MedVision</div>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-size: 1.2rem;">Multimodal Medical Report Analyzer with Explainable AI</p>', unsafe_allow_html=True)

st.warning("⚠️ **Research Tool Only** - Not approved for clinical diagnostic use", icon="⚠️")

# Sidebar
with st.sidebar:
    st.header("About MedVision")
    st.info("""
    MedVision combines Vision Transformers and Clinical BERT to analyze 
    chest X-rays with clinical notes, providing explainable predictions.
    """)
    
    st.header("Supported Conditions")
    conditions = ["Normal", "Pneumonia", "Pleural Effusion", "Cardiomegaly", "Atelectasis"]
    for condition in conditions:
        st.markdown(f"✅ {condition}")
    
    st.divider()
    st.caption("Version 1.0.0 | MIT License")

# Main interface
col1, col2 = st.columns([1, 1])

# Initialize session state
if "predictor" not in st.session_state and MODEL_AVAILABLE:
    with st.spinner("Loading model... This may take a moment."):
        try:
            st.session_state.predictor = MedVisionPredictor()
            st.success("✅ Model loaded successfully!")
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            st.session_state.predictor = None

with col1:
    st.subheader("📷 Upload Chest X-Ray")
    
    # Option to use test data
    use_test_data = st.checkbox("Use generated test data", help="Load synthetic X-rays for demo")
    
    uploaded_file = None
    clinical_notes = None
    true_condition = None
    
    if use_test_data:
        test_data_path = Path("data/synthetic/metadata.csv")
        if test_data_path.exists():
            df = pd.read_csv(test_data_path)
            sample_options = df["image_id"].tolist()
            selected_sample = st.selectbox("Select sample:", sample_options, help="Choose a test image")
            
            if selected_sample:
                row = df[df["image_id"] == selected_sample].iloc[0]
                image_path = Path("data/synthetic") / row["image_path"]
                
                if image_path.exists():
                    uploaded_file = Image.open(image_path)
                    clinical_notes = row["clinical_notes"]
                    true_condition = row["condition"]
                else:
                    st.error(f"Image not found: {image_path}")
        else:
            st.error("❌ Test data not found. Run: `python scripts/generate_synthetic_data.py`")
    else:
        uploaded_file = st.file_uploader(
            "Choose chest X-ray (PNG, JPG, DICOM)",
            type=["png", "jpg", "jpeg", "dcm"],
            help="Upload a chest X-ray image"
        )
    
    if uploaded_file is not None:
        if not use_test_data:
            image = Image.open(uploaded_file)
        else:
            image = uploaded_file
        
        st.image(image, caption="Uploaded X-Ray", use_column_width=True)

with col2:
    st.subheader("📝 Clinical Notes")
    
    if clinical_notes is None:
        clinical_notes = st.text_area(
            "Enter patient history and symptoms:",
            placeholder="Example: 65-year-old male with fever and cough for 5 days. Patient reports shortness of breath and chest pain.",
            height=200,
            help="Provide clinical context for better analysis"
        )
    else:
        clinical_notes = st.text_area(
            "Clinical notes (from test data):",
            value=clinical_notes,
            height=200
        )

# Analyze button
st.divider()
analyze_button = st.button("🔍 Analyze X-Ray", type="primary", use_container_width=True)

if analyze_button:
    if uploaded_file is None:
        st.error("❌ Please upload an X-ray image first!")
    elif not clinical_notes or len(clinical_notes.strip()) < 10:
        st.error("❌ Please enter clinical notes (at least 10 characters)!")
    elif not MODEL_AVAILABLE or st.session_state.get("predictor") is None:
        st.error("❌ Model not loaded. Please install medvision: `pip install -e .`")
    else:
        with st.spinner("🔬 Analyzing... This may take a few seconds..."):
            try:
                # Make prediction
                predictor = st.session_state.predictor
                result = predictor.predict(
                    image=image,
                    clinical_notes=clinical_notes,
                    return_explanations=True
                )
                
                st.success("✅ Analysis Complete!")
                
                # Show ground truth if available
                if true_condition:
                    if result["prediction"] == true_condition:
                        st.info(f"🎯 **Correct!** Ground truth: {true_condition}")
                    else:
                        st.warning(f"❌ Ground truth was: {true_condition}")
                
                # Results section
                st.markdown("## 🎯 Prediction Results")
                
                col_pred1, col_pred2, col_pred3 = st.columns(3)
                with col_pred1:
                    st.metric("Diagnosis", result["prediction"])
                with col_pred2:
                    st.metric("Confidence", f"{result['confidence']:.1%}")
                with col_pred3:
                    top2_prob = sorted(result["probabilities"].values(), reverse=True)[1]
                    st.metric("2nd Best", f"{top2_prob:.1%}")
                
                # Probabilities chart
                st.markdown("### 📊 Class Probabilities")
                prob_df = pd.DataFrame({
                    "Condition": list(result["probabilities"].keys()),
                    "Probability": list(result["probabilities"].values())
                }).sort_values("Probability", ascending=False)
                
                st.bar_chart(prob_df.set_index("Condition"))
                
                # Explainability
                st.markdown("## 🔍 Explainability")
                
                tab1, tab2 = st.tabs(["🖼️ Grad-CAM Heatmap", "📝 Text Highlights"])
                
                with tab1:
                    st.markdown("**Grad-CAM shows which image regions influenced the prediction:**")
                    
                    col_exp1, col_exp2 = st.columns(2)
                    with col_exp1:
                        st.image(image, caption="Original X-Ray", use_column_width=True)
                    with col_exp2:
                        overlay_rgb = cv2.cvtColor(result["gradcam_overlay"], cv2.COLOR_BGR2RGB)
                        st.image(overlay_rgb, caption="Grad-CAM Overlay", use_column_width=True)
                    
                    st.info("💡 **Interpretation:** Warmer colors (red/yellow) indicate regions the AI focused on.")
                
                with tab2:
                    st.markdown("**Important words in clinical notes:**")
                    
                    # Get top words
                    important_words = result.get("important_words", [])
                    
                    if important_words:
                        # Create highlighted text
                        highlighted_tokens = [w["token"] for w in important_words[:5]]
                        words = clinical_notes.split()
                        highlighted_text = ""
                        
                        for word in words:
                            # Check if word contains any important token
                            is_important = any(token.lower() in word.lower() for token in highlighted_tokens)
                            if is_important:
                                highlighted_text += f" :orange[**{word}**]"
                            else:
                                highlighted_text += f" {word}"
                        
                        st.markdown(highlighted_text)
                        
                        # Show importance table
                        st.markdown("**Word Importance Scores:**")
                        importance_df = pd.DataFrame(important_words[:10])
                        importance_df = importance_df[["token", "importance"]].rename(
                            columns={"token": "Word", "importance": "Importance"}
                        )
                        st.dataframe(importance_df, use_container_width=True, hide_index=True)
                    else:
                        st.warning("No text explanations available.")
                        
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                st.exception(e)

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #666;">
    <p><strong>MedVision</strong> | Built for healthcare AI research</p>
    <p style="font-size: 0.9rem;">
        <a href="https://github.com/yourusername/medvision">GitHub</a> | 
        <a href="#">Documentation</a> | 
        <a href="#">Safety Guidelines</a>
    </p>
</div>
""", unsafe_allow_html=True)
