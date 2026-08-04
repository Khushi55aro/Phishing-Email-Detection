# =============================================================================
# IICT Summer Internship Project
# AI-Driven Phishing Email Detection Using NLP
# Module: feature_extraction.py — Feature Engineering
# =============================================================================

"""
Feature Extraction Module
--------------------------
Extracts features from preprocessed email text for ML classification.

Feature types (as specified in IICT guidelines):
1. TF-IDF (Term Frequency - Inverse Document Frequency)
2. URL Detection (count and presence of URLs)
3. Sender Domain (domain type classification)
4. Word Frequency Patterns (urgency words, credential words, etc.)
"""

import os
import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
import joblib


# -------------------------------------------------------------------------
# 1. TF-IDF Feature Extraction
# -------------------------------------------------------------------------
def create_tfidf_features(texts, max_features=5000, vectorizer=None):
    """
    Create TF-IDF features from preprocessed email texts.

    TF-IDF (Term Frequency - Inverse Document Frequency) converts text
    into numerical vectors. Words that are frequent in a document but
    rare across all documents get higher weights.

    Parameters:
        texts (pd.Series): Preprocessed email text series
        max_features (int): Maximum number of TF-IDF features (default: 5000)
        vectorizer (TfidfVectorizer): Pre-fitted vectorizer (for prediction mode)

    Returns:
        tuple: (tfidf_matrix, vectorizer)
            - tfidf_matrix: Sparse matrix of TF-IDF features
            - vectorizer: Fitted TfidfVectorizer (save for prediction)
    """
    if vectorizer is None:
        # Training mode: fit and transform
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),       # Unigrams and bigrams
            min_df=2,                 # Minimum document frequency
            max_df=0.95,              # Maximum document frequency
            sublinear_tf=True,        # Apply sublinear TF scaling
        )
        tfidf_matrix = vectorizer.fit_transform(texts)
        print(f"[OK] TF-IDF features created: {tfidf_matrix.shape[1]} features")
    else:
        # Prediction mode: transform only
        tfidf_matrix = vectorizer.transform(texts)

    return tfidf_matrix, vectorizer


# -------------------------------------------------------------------------
# 2. URL Detection Features
# -------------------------------------------------------------------------
def extract_url_features(df, text_column="email_text"):
    """
    Extract URL-related features from email text.

    Phishing emails typically contain suspicious URLs pointing to
    fake login pages. This function detects and counts URLs.

    Features extracted:
        - url_count: Number of URLs found in the email
        - has_url: Binary flag (1 if URLs present, 0 otherwise)
        - suspicious_url_count: URLs with suspicious TLDs (.tk, .ml, .ga, etc.)

    Parameters:
        df (pd.DataFrame): Dataset with email text
        text_column (str): Column name containing raw email text

    Returns:
        pd.DataFrame: DataFrame with URL feature columns
    """
    # URL regex pattern
    url_pattern = r'https?://[^\s<>"\']+|www\.[^\s<>"\']+' 

    # Suspicious TLDs commonly used in phishing
    suspicious_tlds = ['.tk', '.ml', '.ga', '.cf', '.gq', '.xyz', '.top',
                       '.click', '.link', '.info', '.buzz']

    url_features = pd.DataFrame()

    # Count total URLs
    url_features['url_count'] = df[text_column].apply(
        lambda x: len(re.findall(url_pattern, str(x)))
    )

    # Binary URL presence flag
    url_features['has_url'] = (url_features['url_count'] > 0).astype(int)

    # Count suspicious URLs
    def count_suspicious_urls(text):
        urls = re.findall(url_pattern, str(text))
        return sum(1 for url in urls
                   if any(url.lower().endswith(tld) or tld + '/' in url.lower()
                          for tld in suspicious_tlds))

    url_features['suspicious_url_count'] = df[text_column].apply(count_suspicious_urls)

    print(f"[OK] URL features extracted: {url_features.shape[1]} features")
    return url_features


# -------------------------------------------------------------------------
# 3. Sender Domain Features
# -------------------------------------------------------------------------
def extract_sender_features(df, sender_column="sender"):
    """
    Extract features from the sender's email address.

    Phishing emails often come from suspicious domains (free email
    services, misspelled company names, unusual TLDs).

    Features extracted:
        - is_free_email: Sender uses free email service (gmail, yahoo, etc.)
        - is_suspicious_tld: Sender domain has suspicious TLD
        - domain_length: Length of the sender's domain
        - has_numbers_in_domain: Domain contains numbers (common in phishing)

    Parameters:
        df (pd.DataFrame): Dataset with sender column
        sender_column (str): Column name containing sender email addresses

    Returns:
        pd.DataFrame: DataFrame with sender feature columns
    """
    free_email_domains = ['gmail.com', 'yahoo.com', 'hotmail.com', 'outlook.com',
                          'aol.com', 'mail.com', 'protonmail.com', 'icloud.com']

    suspicious_tlds = ['.tk', '.ml', '.ga', '.cf', '.gq', '.xyz', '.top']

    sender_features = pd.DataFrame()

    def get_domain(email):
        """Extract domain from email address."""
        if not isinstance(email, str) or '@' not in email:
            return ""
        return email.split('@')[-1].lower()

    domains = df[sender_column].apply(get_domain)

    # Is free email service
    sender_features['is_free_email'] = domains.apply(
        lambda d: 1 if d in free_email_domains else 0
    )

    # Has suspicious TLD
    sender_features['is_suspicious_tld'] = domains.apply(
        lambda d: 1 if any(d.endswith(tld) for tld in suspicious_tlds) else 0
    )

    # Domain length (longer domains may be suspicious)
    sender_features['domain_length'] = domains.apply(len)

    # Numbers in domain (e.g., paypa1.com)
    sender_features['has_numbers_in_domain'] = domains.apply(
        lambda d: 1 if any(c.isdigit() for c in d.split('.')[0]) else 0
    )

    print(f"[OK] Sender features extracted: {sender_features.shape[1]} features")
    return sender_features


# -------------------------------------------------------------------------
# 4. Word Frequency Pattern Features
# -------------------------------------------------------------------------
def extract_word_frequency_features(df, text_column="email_text"):
    """
    Extract word frequency pattern features from email text.

    Phishing emails use specific language patterns: urgency words
    (immediate, urgent, expires), credential words (password, verify,
    login), and financial words (payment, bank, account).

    Features extracted:
        - urgency_word_count: Count of urgency-related words
        - credential_word_count: Count of credential-related words
        - financial_word_count: Count of financial-related words
        - avg_word_length: Average word length in the email
        - email_length: Total character count
        - exclamation_count: Number of exclamation marks
        - uppercase_ratio: Ratio of uppercase characters

    Parameters:
        df (pd.DataFrame): Dataset with email text
        text_column (str): Column name containing email text

    Returns:
        pd.DataFrame: DataFrame with word frequency feature columns
    """
    urgency_words = ['urgent', 'immediately', 'expire', 'expires', 'suspended',
                     'limited', 'act now', 'hurry', 'deadline', 'final',
                     'warning', 'alert', 'critical', 'important', 'asap',
                     'within 24 hours', 'within 48 hours', 'time-sensitive',
                     'do not ignore', 'failure', 'permanently']

    credential_words = ['password', 'login', 'verify', 'verification', 'confirm',
                        'identity', 'authenticate', 'credential', 'sign-in',
                        'sign in', 'log in', 'access', 'secure', 'security',
                        'restore', 'unlock', 'update your']

    financial_words = ['payment', 'bank', 'account', 'credit card', 'debit',
                       'transaction', 'billing', 'invoice', 'refund', 'transfer',
                       'prize', 'winner', 'won', 'claim', 'reward', 'gift card',
                       'free', 'offer', 'discount', 'money']

    word_features = pd.DataFrame()

    # Count urgency words
    word_features['urgency_word_count'] = df[text_column].apply(
        lambda x: sum(1 for w in urgency_words if w in str(x).lower())
    )

    # Count credential words
    word_features['credential_word_count'] = df[text_column].apply(
        lambda x: sum(1 for w in credential_words if w in str(x).lower())
    )

    # Count financial words
    word_features['financial_word_count'] = df[text_column].apply(
        lambda x: sum(1 for w in financial_words if w in str(x).lower())
    )

    # Average word length
    word_features['avg_word_length'] = df[text_column].apply(
        lambda x: np.mean([len(w) for w in str(x).split()]) if len(str(x).split()) > 0 else 0
    )

    # Email length (character count)
    word_features['email_length'] = df[text_column].apply(lambda x: len(str(x)))

    # Exclamation mark count (phishing emails use more)
    word_features['exclamation_count'] = df[text_column].apply(
        lambda x: str(x).count('!')
    )

    # Uppercase character ratio
    word_features['uppercase_ratio'] = df[text_column].apply(
        lambda x: sum(1 for c in str(x) if c.isupper()) / max(len(str(x)), 1)
    )

    print(f"[OK] Word frequency features extracted: {word_features.shape[1]} features")
    return word_features


# -------------------------------------------------------------------------
# Combined Feature Extraction Pipeline
# -------------------------------------------------------------------------
def extract_all_features(df, text_column="email_text", cleaned_column="cleaned_text",
                         sender_column="sender", max_tfidf_features=5000,
                         vectorizer=None, scaler=None, save_dir="models"):
    """
    Extract all features and combine into a single feature matrix.

    Combines:
        - TF-IDF features (from cleaned text)
        - URL detection features (from raw text)
        - Sender domain features
        - Word frequency patterns (from raw text)

    Parameters:
        df (pd.DataFrame): Dataset with both raw and cleaned text
        text_column (str): Column with raw email text
        cleaned_column (str): Column with preprocessed text
        sender_column (str): Column with sender email address
        max_tfidf_features (int): Maximum TF-IDF features
        vectorizer (TfidfVectorizer): Pre-fitted vectorizer (None for training)
        save_dir (str): Directory to save the vectorizer

    Returns:
        tuple: (feature_matrix, vectorizer, feature_names)
            - feature_matrix: Combined sparse feature matrix
            - vectorizer: Fitted TfidfVectorizer
            - feature_names: List of all feature names
    """
    print("\n[+] Starting feature extraction pipeline...")

    # 1. TF-IDF features
    tfidf_matrix, vectorizer = create_tfidf_features(
        df[cleaned_column], max_features=max_tfidf_features, vectorizer=vectorizer
    )

    # 2. URL detection features
    url_features = extract_url_features(df, text_column)

    # 3. Sender domain features
    sender_features = extract_sender_features(df, sender_column)

    # 4. Word frequency pattern features
    word_features = extract_word_frequency_features(df, text_column)

    # Combine metadata features into a single DataFrame
    metadata_features = pd.concat([url_features, sender_features, word_features], axis=1)

    # Convert metadata to sparse matrix for efficient combination with TF-IDF
    metadata_sparse = csr_matrix(metadata_features.values.astype(float))

    # Combine TF-IDF + metadata features
    feature_matrix = hstack([tfidf_matrix, metadata_sparse])

    # Scaler for normalizing combined feature matrix (TF-IDF + metadata)
    if scaler is None:
        scaler = MaxAbsScaler()
        feature_matrix_scaled = scaler.fit_transform(feature_matrix)
    else:
        feature_matrix_scaled = scaler.transform(feature_matrix)

    # Build feature names list
    tfidf_names = vectorizer.get_feature_names_out().tolist()
    metadata_names = metadata_features.columns.tolist()
    feature_names = tfidf_names + metadata_names

    # Save vectorizer and scaler for prediction
    os.makedirs(save_dir, exist_ok=True)
    vectorizer_path = os.path.join(save_dir, "tfidf_vectorizer.pkl")
    joblib.dump(vectorizer, vectorizer_path)

    scaler_path = os.path.join(save_dir, "feature_scaler.pkl")
    joblib.dump(scaler, scaler_path)

    print(f"\n[OK] Feature extraction complete!")
    print(f"    TF-IDF features: {tfidf_matrix.shape[1]}")
    print(f"    Metadata features: {metadata_sparse.shape[1]}")
    print(f"    Total features: {feature_matrix.shape[1]}")
    print(f"    Vectorizer saved to: {vectorizer_path}")
    print(f"    Feature scaler saved to: {scaler_path}")

    return feature_matrix_scaled, vectorizer, scaler, feature_names


# -------------------------------------------------------------------------
# Feature extraction for single email prediction
# -------------------------------------------------------------------------
def extract_features_single(email_text, sender="unknown@example.com",
                            vectorizer=None, cleaned_text=None, scaler=None):
    """
    Extract features from a single email for prediction.

    Parameters:
        email_text (str): Raw email text
        sender (str): Sender email address
        vectorizer (TfidfVectorizer): Pre-fitted vectorizer
        cleaned_text (str): Pre-cleaned text (if available)
        scaler (MaxAbsScaler): Pre-fitted feature scaler (optional)

    Returns:
        sparse matrix: Feature vector for the single email
    """
    # Create a single-row DataFrame
    df = pd.DataFrame({
        'email_text': [email_text],
        'sender': [sender],
        'cleaned_text': [cleaned_text if cleaned_text else email_text]
    })

    # TF-IDF
    tfidf_matrix = vectorizer.transform(df['cleaned_text'])

    # URL features
    url_features = extract_url_features(df, 'email_text')

    # Sender features
    sender_features = extract_sender_features(df, 'sender')

    # Word frequency features
    word_features = extract_word_frequency_features(df, 'email_text')

    # Combine
    metadata = pd.concat([url_features, sender_features, word_features], axis=1)
    metadata_sparse = csr_matrix(metadata.values.astype(float))

    feature_vector = hstack([tfidf_matrix, metadata_sparse])

    if scaler is not None:
        feature_vector = scaler.transform(feature_vector)

    return feature_vector


# -------------------------------------------------------------------------
# Run this module directly to test feature extraction
# -------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Feature Extraction Pipeline Test")
    print("IICT Summer Internship Project")
    print("=" * 60)

    try:
        from data_collection import load_dataset
        df = load_dataset()

        # Quick preprocess for testing
        from preprocessing import preprocess_text
        df['cleaned_text'] = df['email_text'].apply(preprocess_text)

        # Extract features
        features, vectorizer, names = extract_all_features(df)
        print(f"\nFeature matrix shape: {features.shape}")
        print(f"Feature names (first 10): {names[:10]}")
        print(f"Feature names (last 10): {names[-10:]}")
    except FileNotFoundError:
        print("[!] Dataset not found. Run data_collection.py first.")
