import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
from textblob import TextBlob
import os

# Create directory for plots
if not os.path.exists('plots'):
    os.makedirs('plots')

print("Loading datasets...")
# Load Social Media Data
df_social = pd.read_csv("nigeria_mental_health_20251128_132217.csv")

# Load Survey Data
survey_path = "Mapping Mental Health Awareness and Social Media Expressions in Nigeria..csv"
df_survey = pd.read_csv(survey_path)

# --- Survey Data Cleaning ---
print("Cleaning survey data...")

# Correct columns mapping based on user input
column_mapping = {
    'Timestamp': 'timestamp',
    '  1. Do you consent to participate?  ': 'consent',
    '  2. Gender  ': 'gender',
    '  3. Employment status  ': 'employment',
    '4. State of Residence  ': 'state',
    ' 5. Which social media platforms do you use regularly? (Select all that apply)  ': 'platforms',
    ' 6. How often do you read or engage (like/comment/share) with posts about mental health on social media?  ': 'engage_freq',
    '7. Have you ever posted about your own mental health on social media?  ': 'posted_mh',
    '8. Do you feel social media content about mental health is generally helpful or harmful?  ': 'impact_perception',
    '9. Please indicate how much you agree with the following statements: (Scale: 1 = Strongly Disagree, 2 = Disagree, 3 = Neutral, 4 = Agree, 5 = Strongly Agree)   [Mental health problems are common in my community.]': 'mh_common_community',
    '9. Please indicate how much you agree with the following statements: (Scale: 1 = Strongly Disagree, 2 = Disagree, 3 = Neutral, 4 = Agree, 5 = Strongly Agree)   [I feel comfortable talking to family/friends about mental health.]': 'talk_comfort',
    '9. Please indicate how much you agree with the following statements: (Scale: 1 = Strongly Disagree, 2 = Disagree, 3 = Neutral, 4 = Agree, 5 = Strongly Agree)   [People with mental health problems in my community are treated unfairly.]': 'unfair_treatment',
    '9. Please indicate how much you agree with the following statements: (Scale: 1 = Strongly Disagree, 2 = Disagree, 3 = Neutral, 4 = Agree, 5 = Strongly Agree)   [Seeking professional help is a sign of strength, not weakness.]': 'help_is_strength',
    '9. Please indicate how much you agree with the following statements: (Scale: 1 = Strongly Disagree, 2 = Disagree, 3 = Neutral, 4 = Agree, 5 = Strongly Agree)   [Social media helps reduce stigma around mental health.]': 'sm_reduces_stigma',
    '9. Please indicate how much you agree with the following statements: (Scale: 1 = Strongly Disagree, 2 = Disagree, 3 = Neutral, 4 = Agree, 5 = Strongly Agree)   [Content about mental health on social media is usually accurate.]': 'sm_accuracy',
    '10. Over the last 2 weeks, how often have you been bothered by the following?   [Little interest or pleasure in doing things.]': 'phq_interest',
    '10. Over the last 2 weeks, how often have you been bothered by the following?   [Feeling down, depressed, or hopeless.]': 'phq_depressed',
    '10. Over the last 2 weeks, how often have you been bothered by the following?   [Feeling nervous, anxious, or on edge.]': 'phq_anxious',
    '10. Over the last 2 weeks, how often have you been bothered by the following?   [Not being able to stop or control worrying.]': 'phq_worrying',
    '11. Have you ever sought professional help (counsellor/doctor) for mental health?  ': 'sought_help',
    '12. What is the main barrier preventing you from seeking help? (Select one)  ': 'help_barrier',
    '13. Would you be willing to share your social media handle for anonymous research analysis?  ': 'share_handle',
    'Kindly input a social media handle of yours  ': 'handle',
    'Kindly indicate the social media platform the user handle provided above belongs to  ': 'handle_platform'
}

# Apply mapping (handling potential extra spaces or variations)
df_survey.columns = df_survey.columns.str.strip()
# Re-mapping after stripping
stripped_mapping = {k.strip(): v for k, v in column_mapping.items()}
df_survey.rename(columns=stripped_mapping, inplace=True)

# Convert PHQ responses to numeric
phq_map = {'Not at all': 0, 'Several days': 1, 'More than half the days': 2, 'Nearly every day': 3}
phq_cols = ['phq_interest', 'phq_depressed', 'phq_anxious', 'phq_worrying']
for col in phq_cols:
    df_survey[col] = df_survey[col].map(phq_map)

# Calculate Distress Score (Simple sum of PHQ items)
df_survey['distress_score'] = df_survey[phq_cols].sum(axis=1)

# Handle missing 'state' - fill with 'Unknown'
df_survey['state'] = df_survey['state'].fillna('Unknown')

# --- Social Media Data Cleaning ---
print("Cleaning social media data...")
df_social['created_date'] = pd.to_datetime(df_social['created_date'])
df_social['content'] = df_social['content'].fillna('')

# Sentiment Analysis (if not already present or for confirmation)
def get_sentiment(text):
    return TextBlob(str(text)).sentiment.polarity

# df_social['sentiment_calculated'] = df_social['content'].apply(get_sentiment)

# --- EDA & Visualizations ---
print("Generating visualizations...")

# 1. Gender Distribution (Survey)
fig1 = px.pie(df_survey, names='gender', title='Gender Distribution of Respondents', hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
fig1.write_image("plots/gender_distribution.png")

# 2. Distress Score by Gender
fig2 = px.box(df_survey, x='gender', y='distress_score', title='Mental Health Distress (PHQ-4) by Gender', color='gender')
fig2.write_image("plots/distress_by_gender.png")

# 3. Barriers to Help
plt.figure(figsize=(10, 6))
barrier_counts = df_survey['help_barrier'].value_counts()
sns.barplot(x=barrier_counts.values, y=barrier_counts.index, palette='viridis')
plt.title('Main Barriers to Seeking Professional Help')
plt.tight_layout()
plt.savefig("plots/barriers_to_help.png")

# 4. Social Media Platform Usage
# Platforms are semicolon separated
platforms_flat = df_survey['platforms'].str.split(';').explode().str.strip()
platform_counts = platforms_flat.value_counts()
fig3 = px.bar(x=platform_counts.index, y=platform_counts.values, title='Social Media Platform Usage', labels={'x':'Platform', 'y':'Count'})
fig3.write_image("plots/platform_usage.png")

# 5. Social Media Sentiment Over Time (Social Data)
df_social['month_year'] = df_social['created_date'].dt.to_period('M').astype(str)
sentiment_trend = df_social.groupby('month_year')['sentiment_score'].mean().reset_index()
fig4 = px.line(sentiment_trend, x='month_year', y='sentiment_score', title='Mean Sentiment Score Over Time (Social Media Posts)')
fig4.write_image("plots/sentiment_trend.png")

# 6. Word Cloud (Social Media Content)
all_text = " ".join(df_social['content'].astype(str))
wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='plasma').generate(all_text)
plt.figure(figsize=(15, 7))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Common Themes in Nigerian Mental Health Social Media Posts')
plt.savefig("plots/wordcloud_mh.png")

# --- Modeling: Topic Modeling (Simple) ---
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

print("Running Topic Modeling...")
tfidf = TfidfVectorizer(max_df=0.95, min_df=2, stop_words='english')
dtm = tfidf.fit_transform(df_social['content'])
nmf_model = NMF(n_components=5, random_state=42)
nmf_model.fit(dtm)

words = tfidf.get_feature_names_out()
for index, topic in enumerate(nmf_model.components_):
    print(f"THE TOP 15 WORDS FOR TOPIC #{index}")
    print([words[i] for i in topic.argsort()[-15:]])
    print('\n')

# Save processed data
df_survey.to_csv("processed_survey_data.csv", index=False)
df_social.to_csv("processed_social_data.csv", index=False)

print("Analysis complete. Plots saved in 'plots/' directory.")
