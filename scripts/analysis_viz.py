import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation as LDA
import os

# Set style
sns.set(style="whitegrid", context="talk")
plt.rcParams['figure.figsize'] = (12, 8)

def run_visual_analysis():
    print("--- Running Elaborate Visual Analysis ---")
    df_social = pd.read_csv("processed_data/social_media_features.csv")
    df_survey = pd.read_csv("processed_data/survey_features.csv")
    
    output_dir = "results/visuals"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # --- ANALYSIS 1: MENTAL HEALTH DISTRESS BY DEMOGRAPHICS ---
    plt.figure(figsize=(14, 7))
    sns.violinplot(data=df_survey, x='gender', y='distress_score', hue='employment', split=False)
    plt.title("Psychological Distress (PHQ-4) Distribution by Gender and Employment Status")
    plt.savefig(f"{output_dir}/distress_violin_demographics.png")
    plt.close()
    
    # --- ANALYSIS 2: CORRELATION HEATMAP OF AWARENESS & STIGMA ---
    cols_to_corr = [
        'stigma_family_comfort', 'stigma_unfair_treatment', 
        'awareness_help_strength', 'distress_score', 'awareness_index',
        'sm_stigma_reduction', 'sm_accuracy_perception'
    ]
    plt.figure(figsize=(12, 10))
    corr = df_survey[cols_to_corr].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
    plt.title("Correlation Matrix of Psychometric Awareness & Distress")
    plt.savefig(f"{output_dir}/survey_correlation_heatmap.png")
    plt.close()
    
    # --- ANALYSIS 3: SOCIAL MEDIA SENTIMENT VS ENGAGEMENT ---
    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=df_social, x='sentiment_score', y='engagement_score', alpha=0.5, size='word_cnt', sizes=(20, 200), color='teal')
    plt.title("Engagement Score vs Sentiment Score in Mental Health Posts")
    plt.xlabel("Sentiment Score")
    plt.ylabel("Engagement Score (Upvotes + Comments)")
    plt.savefig(f"{output_dir}/social_sentiment_engagement_scatter.png")
    plt.close()
    
    # --- ANALYSIS 4: BARRIERS BY GENDER (STACKED BAR) ---
    barrier_pivot = df_survey.groupby(['gender', 'main_barrier']).size().unstack().fillna(0)
    barrier_pivot_pct = barrier_pivot.div(barrier_pivot.sum(axis=1), axis=0) * 100
    barrier_pivot_pct.plot(kind='barh', stacked=True, colormap='viridis', figsize=(15, 8))
    plt.title("Comparison of Barriers to Seeking Help by Gender (%)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/barriers_by_gender_pct.png")
    plt.close()
    
    # --- ANALYSIS 5: TOPIC MODELING (LDA) VISUALIZATION ---
    print("Performing Topic Modeling on Social Data...")
    tfidf = TfidfVectorizer(max_features=2000, stop_words='english')
    dtm = tfidf.fit_transform(df_social['cleaned_text'].fillna(''))
    
    lda = LDA(n_components=5, random_state=42)
    lda.fit(dtm)
    
    # Extract top words for each topic for a visual horizontal bar chart
    words = tfidf.get_feature_names_out()
    fig, axes = plt.subplots(1, 5, figsize=(25, 10), sharex=True)
    axes = axes.flatten()
    for topic_idx, topic in enumerate(lda.components_):
        top_words_indices = topic.argsort()[:-11:-1]
        top_words = [words[i] for i in top_words_indices]
        weights = topic[top_words_indices]
        
        ax = axes[topic_idx]
        sns.barplot(x=weights, y=top_words, ax=ax, palette='mako')
        ax.set_title(f"Topic {topic_idx+1}", fontsize=20)
        ax.tick_params(axis='both', which='major', labelsize=15)
        ax.set_xlabel('Weight')
    
    plt.suptitle("Top Words per Social Media Research Topic (LDA Components)", fontsize=30)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"{output_dir}/lda_topic_analysis.png")
    plt.close()
    
    # --- NEW ANALYSIS: SENTIMENT DEEP DIVE ---
    print("Performing Sentiment Analysis Visuals...")
    from textblob import TextBlob
    df_social['sentiment_polarity'] = df_social['content'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
    df_social['sentiment_subjectivity'] = df_social['content'].apply(lambda x: TextBlob(str(x)).sentiment.subjectivity)
    
    # 1. Sentiment vs. Subjectivity Joint Plot
    plt.figure(figsize=(10, 10))
    sns.jointplot(data=df_social, x='sentiment_polarity', y='sentiment_subjectivity', kind='hex', cmap='magma')
    plt.suptitle("Sentiment Polarity vs Subjectivity Density", y=1.02)
    plt.savefig(f"{output_dir}/sentiment_subjectivity_hex.png")
    plt.close()

    # 2. Emotional Intensity Distribution (Categorized Sentiment)
    df_social['sentiment_class'] = pd.cut(df_social['sentiment_polarity'], 
                                        bins=[-1, -0.1, 0.1, 1], 
                                        labels=['Negative', 'Neutral', 'Positive'])
    
    plt.figure(figsize=(12, 6))
    sns.countplot(data=df_social, x='sentiment_class', palette='RdYlGn', order=['Negative', 'Neutral', 'Positive'])
    plt.title("Distribution of Sentiment Categories in Social Posts")
    plt.savefig(f"{output_dir}/sentiment_class_distribution.png")
    plt.close()

    # --- NEW ANALYSIS: DISTRIBUTION PLOTS ---
    # 3. State-wise Average Distress (Heatmap/Bar)
    plt.figure(figsize=(15, 8))
    state_distress = df_survey.groupby('state')['distress_score'].mean().sort_values(ascending=False)
    sns.barplot(x=state_distress.values, y=state_distress.index, palette='rocket')
    plt.title("Mean Mental Health Distress Score by Nigerian State")
    plt.xlabel("Average PHQ-4 Score")
    plt.savefig(f"{output_dir}/state_wise_distress.png")
    plt.close()

    # 4. Distress vs. Awareness Bivariate (Scatter with Regression)
    plt.figure(figsize=(10, 8))
    sns.regplot(data=df_survey, x='awareness_index', y='distress_score', scatter_kws={'alpha':0.3}, line_kws={'color':'red'})
    plt.title("Relationship Between Mental Health Awareness and Psychological Distress")
    plt.savefig(f"{output_dir}/awareness_vs_distress_reg.png")
    plt.close()

    # 5. Word Count Distribution by Plattform
    plt.figure(figsize=(12, 7))
    sns.kdeplot(data=df_social, x='word_cnt', hue='platform', fill=True, common_norm=False, palette='crest')
    plt.xlim(0, 500)
    plt.title("Content Length (Word Count) Distribution by Platform")
    plt.savefig(f"{output_dir}/word_count_by_platform.png")
    plt.close()

    # 6. Gender Distribution (for EDA)
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df_survey, x='gender', palette='pastel')
    plt.title("Gender Distribution of Survey Respondents")
    plt.savefig(f"{output_dir}/gender_distribution.png")
    plt.close()

    # 7. WordCloud for Mental Health Themes
    print("Generating WordCloud...")
    from wordcloud import WordCloud
    text = " ".join(df_social['cleaned_text'].fillna('').astype(str))
    wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='Spectral').generate(text)
    plt.figure(figsize=(15, 10))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title("Dominant Mental Health Discussion Themes in Nigeria")
    plt.savefig(f"{output_dir}/wordcloud_mh.png")
    plt.close()

    # 8. Sentiment Trend over time (if date is available)
    if 'created_date' in df_social.columns:
        df_social['created_date'] = pd.to_datetime(df_social['created_date'], errors='coerce')
        sentiment_trend = df_social.groupby(df_social['created_date'].dt.date)['sentiment_score'].mean().reset_index()
        plt.figure(figsize=(12, 6))
        sns.lineplot(data=sentiment_trend, x='created_date', y='sentiment_score', marker='o', color='purple')
        plt.title("Average Sentiment Trend of Mental Health Posts Over Time")
        plt.xticks(rotation=45)
        plt.savefig(f"{output_dir}/sentiment_trend.png")
        plt.close()

    # 9. Platform Usage Stats
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df_social, x='platform', palette='Set2')
    plt.title("Data Volume Contribution by Social Platform")
    plt.savefig(f"{output_dir}/platform_usage.png")
    plt.close()

    # 10. General Barriers to Help
    plt.figure(figsize=(12, 8))
    barrier_counts = df_survey['main_barrier'].value_counts()
    sns.barplot(x=barrier_counts.values, y=barrier_counts.index, palette='magma')
    plt.title("Prevalence of Barriers to Seeking Professional Mental Health Help")
    plt.savefig(f"{output_dir}/barriers_to_help.png")
    plt.close()

    print(f"--- Visual Analysis Complete. Check '{output_dir}' ---")

if __name__ == "__main__":
    run_visual_analysis()
