import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import pickle
from PIL import Image

st.set_page_config(
    page_title="Nigeria Mental Health Research Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
<style>
    .main { background-color: #f5f7f9; }
    .stMetric {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    h1, h2, h3 { color: #1e3a8a; }
    .prediction-card {
        padding: 20px;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-weight: bold;
        font-size: 24px;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Data Loading with Cache
@st.cache_data
def load_survey_data():
    if os.path.exists("processed_data/survey_features.csv"):
        return pd.read_csv("processed_data/survey_features.csv")
    return None

@st.cache_data
def load_social_data():
    if os.path.exists("processed_data/social_media_features.csv"):
        return pd.read_csv("processed_data/social_media_features.csv")
    return None

# Load ML components
@st.cache_resource
def load_ml_pipeline():
    try:
        with open("models/xgboost_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("models/encoders.pkl", "rb") as f:
            encoders = pickle.load(f)
        with open("models/feature_names.pkl", "rb") as f:
            feature_names = pickle.load(f)
        return model, encoders, feature_names
    except:
        return None, None, None

df_survey = load_survey_data()
df_social = load_social_data()
model, encoders, feature_names = load_ml_pipeline()

st.sidebar.title("🧠 Research Navigator")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate Research Modules", [
    "📌 Executive Summary",
    "🔮 Distress Predictor",
    "📊 Survey Deep Dive",
    "📱 Social Media Analysis",
    "🔍 Topical Modeling (LDA)",
    "🧪 Hypothesis Testing",
    "🤖 Model Comparison",
    "📈 Extended Sentiment",
    "📂 Raw Data Explorer"
])

if df_survey is None or df_social is None:
    st.error("Data pipeline not complete. Please run the orchestrator scripts first.")
else:
    if page == "📌 Executive Summary":
        st.title("Mapping Mental Health Expressions & Awareness in Nigeria")
        st.markdown("""
        ### Research Overview
        This study triangulates **quantitative survey results** with **organic social media behavior** to identify 
        discrepancies between public awareness and private distress levels in Nigeria.
        """)
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Survey Sample", f"{len(df_survey)} Resp.")
        c2.metric("Social Dataset", f"{len(df_social)} Posts")
        c3.metric("Avg Distress Score", f"{df_survey['distress_score'].mean():.2f}/12")
        c4.metric("Stigma Awareness", f"{df_survey['awareness_index'].mean()*20:.1f}%")

        st.markdown("---")
        
        col_L, col_R = st.columns(2)
        with col_L:
            st.subheader("Mental Health Distress Distribution")
            fig = px.histogram(df_survey, x="distress_score", color="distress_level", 
                               category_orders={"distress_level": ["Normal", "Mild", "Moderate", "Severe"]},
                               color_discrete_sequence=px.colors.qualitative.Bold)
            st.plotly_chart(fig, use_container_width=True)
            
        with col_R:
            st.subheader("Gender Demographics")
            fig = px.pie(df_survey, names="gender", hole=0.6, color_discrete_sequence=px.colors.sequential.Aggrnyl)
            st.plotly_chart(fig, use_container_width=True)

    elif page == "🔮 Distress Predictor":
        st.title("Interactive ML System: Real-time Distress Risk Prediction")
        st.write("Input demographic and awareness variables to see how the XGBoost model classifies psychiatric risk.")
        
        if model is None:
            st.warning("ML Model not found. Please run Chapter 4 modeling scripts first.")
        else:
            with st.expander("ℹ️ About this prediction system", expanded=True):
                st.write("This tool uses the trained XGBoost model to predict if a person is at risk of 'High Psychological Distress' (PHQ-4 score ≥ 6).")

            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Demographic Inputs")
                gender = st.selectbox("Gender", encoders['gender'].classes_)
                employment = st.selectbox("Employment Status", encoders['employment'].classes_)
                state = st.selectbox("State of Residence", sorted(encoders['state'].classes_))
                history = st.selectbox("History of Seeking Professional Help", encoders['history_pro_help'].classes_)
            
            with col2:
                st.subheader("Psychometric Indicators")
                awareness = st.slider("Mental Health Awareness Index (MHAI)", 1.0, 5.0, 3.5, 0.1)
                st.info("The MHAI is a composite score of stigma perception and help-seeking attitudes.")

            # Prepare Input Data
            input_dict = {
                'gender': gender,
                'employment': employment,
                'state': state,
                'history_pro_help': history,
                'awareness_index': awareness
            }
            
            input_df = pd.DataFrame([input_dict])
            
            # Encode inputs
            for col in encoders:
                input_df[col] = encoders[col].transform(input_df[col])
            
            # Prediction
            if st.button("Calculate Risk Analysis", use_container_width=True):
                prob = model.predict_proba(input_df)[0][1]
                pred = 1 if prob > 0.5 else 0
                
                if pred == 1:
                    st.markdown(f"""
                    <div class="prediction-card" style="background-color: #e74c3c;">
                        🚨 HIGH RISK DETECTED<br>
                        <span style="font-size: 16px;">Confidence: {prob*100:.1f}% probability of high distress.</span>
                    </div>
                    """, unsafe_allow_html=True)
                    st.warning("Recommendation: Proactive intervention and decentralized psychiatric support are advised based on research findings.")
                else:
                    st.markdown(f"""
                    <div class="prediction-card" style="background-color: #2ecc71;">
                        ✅ LOW RISK DETECTED<br>
                        <span style="font-size: 16px;">Confidence: {(1-prob)*100:.1f}% probability of manageable distress.</span>
                    </div>
                    """, unsafe_allow_html=True)
                    st.success("Result: The individual shows strong resilience factors at this time.")

    elif page == "🤖 Model Comparison":
        st.title("Machine Learning Performance Evaluation")
        if os.path.exists("results/modeling/model_comparison_viz.png"):
            st.image("results/modeling/model_comparison_viz.png", use_container_width=True)
            res_df = pd.read_csv("results/modeling/model_comparison_results.csv")
            st.table(res_df)
            st.image("results/modeling/xgboost_feature_importance.png", use_container_width=True)

    elif page == "📊 Survey Deep Dive":
        st.title("Quantitative Survey Insights")
        analysis_type = st.selectbox("Select Dimension", ["Distress by Employment", "Barriers to Help", "Psychometric Correlations"])
        if analysis_type == "Distress by Employment":
            fig = px.box(df_survey, x="employment", y="distress_score", color="gender", title="PHQ-4 by Employment & Gender")
            st.plotly_chart(fig, use_container_width=True)
        elif analysis_type == "Barriers to Help":
            fig = px.bar(df_survey['main_barrier'].value_counts().reset_index(), x="count", y="main_barrier", orientation='h', title="Barriers to Help")
            st.plotly_chart(fig, use_container_width=True)
        elif analysis_type == "Psychometric Correlations":
            cols = ['stigma_family_comfort', 'stigma_unfair_treatment', 'awareness_help_strength', 'distress_score', 'awareness_index']
            st.plotly_chart(px.imshow(df_survey[cols].corr(), text_auto=True, title="Correlation Heatmap"), use_container_width=True)

    elif page == "📱 Social Media Analysis":
        st.title("Organic Social Media Expression")
        c1, c2 = st.columns(2)
        with c1: st.plotly_chart(px.histogram(df_social, x="sentiment_score", nbins=50, title="Sentiment Polarity"), use_container_width=True)
        with c2: st.plotly_chart(px.scatter(df_social, x="sentiment_score", y="engagement_score", size="word_cnt", title="Sentiment vs. Engagement"), use_container_width=True)
        if os.path.exists("results/visuals/wordcloud_mh.png"): st.image("results/visuals/wordcloud_mh.png")

    elif page == "🔍 Topical Modeling (LDA)":
        st.title("Topic Extraction (Latent Dirichlet Allocation)")
        if os.path.exists("results/visuals/lda_topic_analysis.png"): st.image("results/visuals/lda_topic_analysis.png", use_container_width=True)

    elif page == "🧪 Hypothesis Testing":
        st.title("Inferential Statistics & Research Hypotheses")
        tab1, tab2 = st.tabs(["Gender vs. Distress", "Employment Impact"])
        with tab1:
            from scipy import stats
            t_stat, p_val = stats.ttest_ind(df_survey[df_survey['gender'] == 'Male']['distress_score'].dropna(), df_survey[df_survey['gender'] == 'Female']['distress_score'].dropna())
            st.metric("P-Value", f"{p_val:.4f}")
            if p_val < 0.05: st.success("Significant difference found.")
        with tab2:
            contingency = pd.crosstab(df_survey['employment'], df_survey['main_barrier'])
            chi2, p, _, _ = stats.chi2_contingency(contingency)
            st.metric("Chi2 P-Value", f"{p:.4f}")
            st.dataframe(contingency)

    elif page == "📈 Extended Sentiment":
        st.title("Deep Sentiment & Subjectivity Analysis")
        col1, col2 = st.columns(2)
        if os.path.exists("results/visuals/sentiment_subjectivity_hex.png"): col1.image("results/visuals/sentiment_subjectivity_hex.png")
        if os.path.exists("results/visuals/sentiment_class_distribution.png"): col2.image("results/visuals/sentiment_class_distribution.png")
        if os.path.exists("results/visuals/state_wise_distress.png"): st.image("results/visuals/state_wise_distress.png")

    elif page == "📂 Raw Data Explorer":
        st.title("Research Data Console")
        dataset = st.radio("Select View", ["Survey Data", "Social Media Data"])
        df_view = df_survey if dataset == "Survey Data" else df_social
        st.dataframe(df_view)
        st.download_button(f"Download {dataset}", df_view.to_csv(index=False), "export.csv")

st.sidebar.markdown("---")
st.sidebar.caption("© 2026 Nigeria Mental Health Research Initiative")
