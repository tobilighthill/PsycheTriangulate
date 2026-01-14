import pandas as pd
import numpy as np
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.cleaning_utils import clean_text, clean_survey_gender, map_phq4, map_likert_5

def preprocess_all():
    print("--- Starting Robust Data Preprocessing ---")
    
    # 1. Loading Data
    df_social = pd.read_csv("nigeria_mental_health_20251128_132217.csv")
    df_survey = pd.read_csv("Mapping Mental Health Awareness and Social Media Expressions in Nigeria..csv")
    
    # --- SOCIAL MEDIA DATA ---
    print("Processing Social Media Data...")
    df_social['content'] = df_social['content'].fillna('')
    df_social['title'] = df_social['title'].fillna('')
    df_social['combined_text'] = df_social['title'] + " " + df_social['content']
    df_social['cleaned_text'] = df_social['combined_text'].apply(clean_text)
    
    # Date processing
    df_social['created_date'] = pd.to_datetime(df_social['created_date'], errors='coerce')
    df_social = df_social.dropna(subset=['created_date'])
    
    # --- SURVEY DATA ---
    print("Processing Survey Data...")
    # Robust Column Identification
    new_cols = {}
    current_cols = df_survey.columns.tolist()
    
    mapping_requirements = {
        'timestamp': ['Timestamp'],
        'gender': ['2. Gender'],
        'employment': ['3. Employment status'],
        'state': ['4. State of Residence'],
        'platforms': ['5. Which social media'],
        'engage_freq': ['6. How often'],
        'posted_mh': ['7. Have you ever posted'],
        'impact_perception': ['8. Do you feel social'],
        'stigma_community_occurrence': ['Mental health problems are common in my community'],
        'stigma_family_comfort': ['I feel comfortable talking to family/friends'],
        'stigma_unfair_treatment': ['People with mental health problems in my community are treated unfairly'],
        'awareness_help_strength': ['Seeking professional help is a sign of strength'],
        'sm_stigma_reduction': ['Social media helps reduce stigma'],
        'sm_accuracy_perception': ['Content about mental health on social media is usually accurate'],
        'phq_interest': ['Little interest or pleasure'],
        'phq_depressed': ['Feeling down, depressed, or hopeless'],
        'phq_anxious': ['Feeling nervous, anxious, or on edge'],
        'phq_worrying': ['Not being able to stop or control worrying'],
        'history_pro_help': ['11. Have you ever sought professional'],
        'main_barrier': ['12. What is the main barrier']
    }

    for target, patterns in mapping_requirements.items():
        for col in current_cols:
            if any(p.lower() in col.lower() for p in patterns):
                new_cols[col] = target
                break
    
    df_survey.rename(columns=new_cols, inplace=True)
    
    # Verify mandatory columns
    required = ['gender', 'distress_score'] # distress_score is calculated later
    # Keep only identified columns that we need for analysis
    # ... but let's keep all for now just rename what we found
    
    print(f"Identified columns: {list(new_cols.values())}")
    
    # Cleaning Demographics
    df_survey['gender'] = df_survey['gender'].apply(clean_survey_gender)
    df_survey['state'] = df_survey['state'].fillna('Unknown')
    
    # Mapping Scale Columns
    phq_cols = ['phq_interest', 'phq_depressed', 'phq_anxious', 'phq_worrying']
    for col in phq_cols:
        df_survey[col] = df_survey[col].map(map_phq4)
    
    stigma_likert_cols = [
        'stigma_community_occurrence', 'stigma_family_comfort', 
        'stigma_unfair_treatment', 'awareness_help_strength', 
        'sm_stigma_reduction', 'sm_accuracy_perception'
    ]
    # For these, some might need numeric mapping if they are still strings
    # Check if they look like strings before mapping
    if df_survey['stigma_community_occurrence'].dtype == object:
        for col in stigma_likert_cols:
            df_survey[col] = df_survey[col].apply(map_likert_5)
            
    # Save Processed Files
    df_social.to_csv("processed_data/social_media_cleaned.csv", index=False)
    df_survey.to_csv("processed_data/survey_cleaned.csv", index=False)
    print("--- Preprocessing Complete. Files saved in 'processed_data/' ---")

if __name__ == "__main__":
    preprocess_all()
