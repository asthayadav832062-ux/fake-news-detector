"""
preprocess.py
---------------
Shared text-cleaning logic used by both training and the app,
so cleaning stays identical everywhere it's applied.

Steps: strip non-letters -> lowercase -> remove stopwords -> stem.
"""

import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords", quiet=True)

STOPWORDS = set(stopwords.words("english"))
stemmer = PorterStemmer()


def clean_text(text: str) -> str:
    """Clean a single string of news text."""
    text = re.sub(r"[^a-zA-Z]", " ", str(text))
    text = text.lower()
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in STOPWORDS]
    return " ".join(words)


def preprocess_dataframe(df: pd.DataFrame, column: str = "content") -> pd.DataFrame:
    """Apply clean_text() to every row of a DataFrame column."""
    df = df.copy()
    df[column] = df[column].apply(clean_text)
    df = df[df[column].str.strip() != ""]
    return df
