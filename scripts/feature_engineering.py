import pandas as pd
import numpy as np

def engineer_features():
    print("--- Starting Feature Engineering ---")
    
    df_social = pd.read_csv("processed_data/social_media_cleaned.csv")
    df_survey = pd.read_csv("processed_data/survey_cleaned.csv")
    
    # 1. Survey Features: Psychometric Indices
    # PHQ-4 Score (Psychological Distress)
    phq_cols = ['phq_interest', 'phq_depressed', 'phq_anxious', 'phq_worrying']
    df_survey['distress_score'] = df_survey[phq_cols].sum(axis=1)
    
    # Distress Categories based on standard PHQ-4 thresholds
    # 0-2: Normal, 3-5: Mild, 6-8: Moderate, 9-12: Severe
    def categorize_distress(score):
        if score <= 2: return 'Normal'
        if score <= 5: return 'Mild'
        if score <= 8: return 'Moderate'
        return 'Severe'
    
    df_survey['distress_level'] = df_survey['distress_score'].apply(categorize_distress)
    
    # Stigma Index (Composite of family comfort and unfair treatment perception)
    # Higher score = More awareness / Less stigma perceived? 
    # Actually, let's normalize everything so higher is better awareness
    # talk_comfort: 5 is good. unfair_treatment: 5 is 'bad' perception but shows awareness of problems.
    # community_occurrence: Awareness of problem.
    df_survey['awareness_index'] = (
        df_survey['stigma_community_occurrence'] + 
        df_survey['stigma_family_comfort'] + 
        df_survey['awareness_help_strength'] + 
        df_survey['sm_stigma_reduction']
    ) / 4.0
    
    # 2. Social Media Features
    # Post length and word count (already present but let's confirm/add)
    df_social['text_len'] = df_social['content'].fillna('').apply(len)
    df_social['word_cnt'] = df_social['content'].fillna('').apply(lambda x: len(x.split()))
    
    # Engagement Intensity
    # Handle zeros to avoid div by zero
    df_social['engagement_density'] = df_social['engagement_score'] / (df_social['word_cnt'] + 1)
    
    # Keyword Density for mental health terms
    mh_keywords = ['depression', 'anxiety', 'therapy', 'mental', 'suicide', 'stress', 'trauma']
    def calculate_mh_density(text):
        text = str(text).lower()
        count = sum(1 for word in mh_keywords if word in text)
        return count
    
    df_social['mh_keyword_count'] = df_social['content'].apply(calculate_mh_density)
    
    # Save Feature-Engineered Dataset
    df_social.to_csv("processed_data/social_media_features.csv", index=False)
    df_survey.to_csv("processed_data/survey_features.csv", index=False)
    print("--- Feature Engineering Complete. ---")

if __name__ == "__main__":
    engineer_features()
