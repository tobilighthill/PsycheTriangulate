# Research Methodology: Mental Health Awareness & Expressions in Nigeria

## 1. Research Objectives
This study adopts a multi-methodological approach to map the landscape of mental health awareness in Nigeria.
- **Objective A**: To quantify current levels of psychological distress across different demographics using standardized psychometric indicators (PHQ-4).
- **Objective B**: To identify the primary sociocultural barriers that prevent help-seeking behavior among the Nigerian population.
- **Objective C**: To bridge the gap between "stated" beliefs (surveys) and "revealed" expressions (social media) regarding mental health stigma.

## 2. Data Sources & Integration
- **Primary Data (Survey)**: N=X responses from Nigerian adults, collected via structured questionnaires focusing on demographics, stigma, and self-reported distress.
- **Secondary Data (Social Media)**: 8,000+ posts from Reddit (including r/mentalhealth, r/Nigeria) localized to Nigerian contexts via keyword filtering and metadata extraction.

## 3. Computational Framework
The analysis pipeline is built as a modular system for reproducibility:

### Stage 1: Robust Preprocessing (`preprocessing.py`)
- **Noise Reduction**: Standardizing survey headers, cleaning social media text (removing URLs, emojis, and bot-generated content).
- **Lemmatization**: Reducing linguistic variation to core concepts.
- **Data Integrity**: Handling missing geographic data by localized imputation.

### Stage 2: Feature Engineering (`feature_engineering.py`)
- **Psychometric Indices**:
    - *Distress Score (PHQ-4)*: Aggregated measure of anxiety and depression.
    - *Stigma Resistance Index*: A composite score derived from Likert scales on help-seeking perceptions.
- **Contextual Features**: Post engagement density, keyword frequency, and sentiment polarity.

### Stage 3: Inferential Analysis (`analysis_viz.py` & `modeling.py`)
- **Topic Modeling (LDA)**: Uncovering hidden thematic structures in organic conversations.
- **Hypothesis Testing**: Using ANOVA and T-tests to determine statistical significance in distress variance.
- **Sentiment Trajectory**: Analyzing longitudinal shifts in mental health discourse.

## 4. Ethical Considerations
- All social media data is anonymized.
- Survey data includes explicit consent markers.
- Research focuses on aggregate trends rather than individual clinical diagnosis.
