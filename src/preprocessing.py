# =============================================================================
# IICT Summer Internship Project
# AI-Driven Phishing Email Detection Using NLP
# Module: preprocessing.py — Text Cleaning & NLP Preprocessing
# =============================================================================

"""
Preprocessing Module
---------------------
Implements the complete text preprocessing pipeline as specified
in the IICT guidelines:

1. Remove HTML tags
2. Convert text to lowercase
3. Remove punctuation
4. Remove stopwords
5. Tokenization
6. Lemmatization

Each step is implemented as a separate function for clarity and
reusability, then combined into a single pipeline function.
"""

import os
import re
import string
import pandas as pd
import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# -------------------------------------------------------------------------
# Download required NLTK data (only once)
# -------------------------------------------------------------------------
def download_nltk_data():
    """Download all required NLTK datasets for preprocessing."""
    nltk_packages = ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']
    for package in nltk_packages:
        try:
            nltk.download(package, quiet=True)
        except Exception as e:
            print(f"[!] Warning: Could not download '{package}': {e}")


# Ensure NLTK data is available
download_nltk_data()


# -------------------------------------------------------------------------
# Step 1: Remove HTML Tags
# -------------------------------------------------------------------------
def remove_html_tags(text):
    """
    Remove HTML tags from email text using BeautifulSoup.

    Phishing emails often contain HTML formatting with hidden links
    and deceptive formatting. This step strips all HTML to extract
    plain text content.

    Parameters:
        text (str): Raw email text possibly containing HTML

    Returns:
        str: Clean text with all HTML tags removed
    """
    if not isinstance(text, str):
        return ""
    # Use BeautifulSoup to parse and extract text
    soup = BeautifulSoup(text, "html.parser")
    clean_text = soup.get_text(separator=" ")
    # Remove extra whitespace left by tag removal
    clean_text = re.sub(r'\s+', ' ', clean_text).strip()
    return clean_text


# -------------------------------------------------------------------------
# Step 2: Convert to Lowercase
# -------------------------------------------------------------------------
def to_lowercase(text):
    """
    Convert all text to lowercase for case-insensitive analysis.

    This ensures that 'URGENT', 'Urgent', and 'urgent' are treated
    as the same token during feature extraction.

    Parameters:
        text (str): Input text

    Returns:
        str: Lowercase text
    """
    if not isinstance(text, str):
        return ""
    return text.lower()


# -------------------------------------------------------------------------
# Step 3: Remove Punctuation
# -------------------------------------------------------------------------
def remove_punctuation(text):
    """
    Remove all punctuation characters from the text.

    Punctuation does not contribute to phishing detection features
    and can interfere with tokenization and word frequency analysis.

    Parameters:
        text (str): Input text

    Returns:
        str: Text with punctuation removed
    """
    if not isinstance(text, str):
        return ""
    # Create translation table to remove punctuation
    translator = str.maketrans('', '', string.punctuation)
    return text.translate(translator)


# -------------------------------------------------------------------------
# Step 4: Remove Stopwords
# -------------------------------------------------------------------------
def remove_stopwords(text):
    """
    Remove common English stopwords (the, is, at, etc.).

    Stopwords are high-frequency words that carry little meaning
    for classification. Removing them reduces noise and improves
    model performance.

    Parameters:
        text (str): Input text

    Returns:
        str: Text with stopwords removed
    """
    if not isinstance(text, str):
        return ""
    stop_words = set(stopwords.words('english'))
    words = text.split()
    filtered_words = [word for word in words if word not in stop_words]
    return ' '.join(filtered_words)


# -------------------------------------------------------------------------
# Step 5: Tokenization
# -------------------------------------------------------------------------
def tokenize_text(text):
    """
    Split text into individual word tokens using NLTK tokenizer.

    Tokenization breaks continuous text into discrete units (tokens)
    that can be analyzed individually for patterns.

    Parameters:
        text (str): Input text

    Returns:
        list: List of word tokens
    """
    if not isinstance(text, str):
        return []
    return word_tokenize(text)


# -------------------------------------------------------------------------
# Step 6: Lemmatization
# -------------------------------------------------------------------------
def lemmatize_tokens(tokens):
    """
    Reduce words to their base/dictionary form (lemma).

    For example: 'running' → 'running' → 'run', 'accounts' → 'account'.
    This helps group different forms of the same word together.

    Parameters:
        tokens (list): List of word tokens

    Returns:
        list: List of lemmatized tokens
    """
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(token) for token in tokens]


# -------------------------------------------------------------------------
# Combined Preprocessing Pipeline
# -------------------------------------------------------------------------
def preprocess_text(text):
    """
    Apply the complete preprocessing pipeline to a single email text.

    Pipeline steps (in order):
        1. Remove HTML tags
        2. Convert to lowercase
        3. Remove punctuation
        4. Remove stopwords
        5. Tokenize
        6. Lemmatize
        7. Join tokens back into string

    Parameters:
        text (str): Raw email text

    Returns:
        str: Fully preprocessed text ready for feature extraction
    """
    # Step 1: Remove HTML tags
    text = remove_html_tags(text)

    # Step 2: Convert to lowercase
    text = to_lowercase(text)

    # Step 3: Remove punctuation
    text = remove_punctuation(text)

    # Step 4: Remove stopwords
    text = remove_stopwords(text)

    # Step 5: Tokenize
    tokens = tokenize_text(text)

    # Step 6: Lemmatize
    tokens = lemmatize_tokens(tokens)

    # Join tokens back into a single string
    return ' '.join(tokens)


def preprocess_dataset(df, text_column="email_text", output_dir="dataset/cleaned"):
    """
    Apply preprocessing pipeline to the entire dataset.

    Parameters:
        df (pd.DataFrame): Raw dataset with email text
        text_column (str): Name of the column containing email text
        output_dir (str): Directory to save the cleaned dataset

    Returns:
        pd.DataFrame: Dataset with added 'cleaned_text' column
    """
    print("[+] Starting text preprocessing pipeline...")
    print(f"    Processing {len(df)} emails...")

    # Apply preprocessing pipeline to each email
    df = df.copy()
    df['cleaned_text'] = df[text_column].apply(preprocess_text)

    # Remove any rows where cleaned text is empty
    initial_count = len(df)
    df = df[df['cleaned_text'].str.strip().astype(bool)].reset_index(drop=True)
    removed = initial_count - len(df)
    if removed > 0:
        print(f"    Removed {removed} empty entries after cleaning.")

    # Save cleaned dataset
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "cleaned_emails.csv")
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"[OK] Preprocessing complete!")
    print(f"    Cleaned dataset saved to: {output_path}")
    print(f"    Total clean samples: {len(df)}")

    # Show example of preprocessing
    print("\n    --- Preprocessing Example ---")
    if len(df) > 0:
        sample_idx = 0
        original = df.iloc[sample_idx][text_column][:100]
        cleaned = df.iloc[sample_idx]['cleaned_text'][:100]
        print(f"    Original: {original}...")
        print(f"    Cleaned:  {cleaned}...")

    return df


# -------------------------------------------------------------------------
# Run this module directly to test preprocessing
# -------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Text Preprocessing Pipeline Test")
    print("IICT Summer Internship Project")
    print("=" * 60)

    # Test with sample phishing email
    sample_email = """
    <html><body>
    <h1>URGENT: Account Verification Required!</h1>
    <p>Dear Customer, your account has been <b>COMPROMISED</b>.</p>
    <p>Please <a href="http://fake-bank.xyz/login">click here</a> to verify.</p>
    <p>If you don't act within 24 HOURS, your account will be SUSPENDED!!!</p>
    </body></html>
    """

    print("\nOriginal email:")
    print(sample_email)
    print("\nPreprocessed email:")
    print(preprocess_text(sample_email))

    # Test with dataset if available
    try:
        from data_collection import load_dataset
        df = load_dataset()
        df = preprocess_dataset(df)
    except FileNotFoundError:
        print("\n[!] Dataset not found. Run data_collection.py first.")
