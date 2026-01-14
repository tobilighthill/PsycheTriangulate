import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Initializing NLTK
def setup_nltk():
    for package in ['stopwords', 'wordnet', 'omw-1.4', 'punkt']:
        try:
            nltk.data.find(f'corpora/{package}')
        except LookupError:
            nltk.download(package, quiet=True)

setup_nltk()

# Robust cleaning fallback
try:
    STOPWORDS = set(stopwords.words('english'))
    LEMMATIZER = WordNetLemmatizer()
    HAS_NLTK = True
except:
    STOPWORDS = set(["i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"])
    LEMMATIZER = None
    HAS_NLTK = False

def clean_text(text):
    """Robust text cleaning for social media posts"""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove user @ references and '#' from hashtags
    text = re.sub(r'\@\w+|\#','', text)
    # Remove punctuations
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove digits
    text = re.sub(r'\d+', '', text)
    # Remove stopwords and lemmatize
    words = text.split()
    if HAS_NLTK and LEMMATIZER:
        words = [LEMMATIZER.lemmatize(w) for w in words if w not in STOPWORDS]
    else:
        words = [w for w in words if w not in STOPWORDS]
    
    return " ".join(words)

def clean_survey_gender(gender):
    if pd.isna(gender):
        return "Not Specified"
    g = str(gender).strip().lower()
    if 'male' in g and 'female' not in g:
        return 'Male'
    if 'female' in g:
        return 'Female'
    return 'Other/Not Specified'

def map_likert_5(val):
    """Maps 1-5 Likert scale to numeric"""
    mapping = {
        'Strongly Disagree': 1,
        'Disagree': 2,
        'Neutral': 3,
        'Agree': 4,
        'Strongly Agree': 5
    }
    return mapping.get(val, np.nan)

def map_phq4(val):
    """Maps PHQ-4 frequencies to numeric 0-3"""
    mapping = {
        'Not at all': 0,
        'Several days': 1,
        'More than half the days': 2,
        'Nearly every day': 3
    }
    return mapping.get(val, 0)
