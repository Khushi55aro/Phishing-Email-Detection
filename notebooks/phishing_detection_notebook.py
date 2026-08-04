# %% [markdown]
# # AI-Driven Phishing Email Detection Using NLP
# ## IICT Summer Internship Project
# ### Indian Institute of Computing and Technology
#
# ---
#
# **Project Objective:** Design and implement a machine learning system that
# automatically detects phishing emails using text analysis and metadata features.
#
# **Learning Outcomes:**
# - Understand how NLP supports cybersecurity
# - Gain hands-on experience in text classification and model evaluation
# - Learn ethical AI practices for digital threat detection
#
# ---

# %% [markdown]
# ## 1. Setup & Imports

# %%
# Import required libraries
import os
import sys
import re
import string
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# NLP libraries
import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Machine Learning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, MaxAbsScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
from scipy.sparse import hstack, csr_matrix
import joblib

# Suppress warnings for clean output
warnings.filterwarnings('ignore')

# Download NLTK data
for pkg in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']:
    nltk.download(pkg, quiet=True)

print("✅ All libraries imported successfully!")

# %% [markdown]
# ## 2. Data Collection
#
# We generate a synthetic phishing email dataset with 2,000 samples containing
# realistic phishing and legitimate email patterns.

# %%
# Add project root to path
project_root = os.path.dirname(os.path.abspath("__file__"))
sys.path.insert(0, project_root)

# Import the data collection module
from src.data_collection import generate_dataset, load_dataset

# Generate or load dataset
raw_path = os.path.join("dataset", "raw", "phishing_emails.csv")
if os.path.exists(raw_path):
    df = load_dataset(raw_path)
else:
    df = generate_dataset(num_samples=2000, output_dir="dataset/raw", seed=42)

# Display dataset info
print(f"\nDataset Shape: {df.shape}")
print(f"\nColumn Names: {list(df.columns)}")
print(f"\nLabel Distribution:")
print(df['label'].value_counts())
print(f"\nFirst 5 rows:")
df.head()

# %% [markdown]
# ## 3. Data Preprocessing
#
# We apply the complete NLP preprocessing pipeline:
# 1. Remove HTML tags
# 2. Convert to lowercase
# 3. Remove punctuation
# 4. Remove stopwords
# 5. Tokenization
# 6. Lemmatization

# %%
# Define preprocessing functions
def remove_html_tags(text):
    """Remove HTML tags from text."""
    if not isinstance(text, str):
        return ""
    soup = BeautifulSoup(text, "html.parser")
    clean_text = soup.get_text(separator=" ")
    return re.sub(r'\s+', ' ', clean_text).strip()

def to_lowercase(text):
    """Convert text to lowercase."""
    return text.lower() if isinstance(text, str) else ""

def remove_punctuation(text):
    """Remove all punctuation."""
    if not isinstance(text, str):
        return ""
    return text.translate(str.maketrans('', '', string.punctuation))

def remove_stopwords_fn(text):
    """Remove English stopwords."""
    if not isinstance(text, str):
        return ""
    stop_words = set(stopwords.words('english'))
    return ' '.join([w for w in text.split() if w not in stop_words])

def tokenize_text(text):
    """Tokenize text into words."""
    return word_tokenize(text) if isinstance(text, str) else []

def lemmatize_tokens(tokens):
    """Lemmatize word tokens."""
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(t) for t in tokens]

def preprocess_pipeline(text):
    """Apply complete preprocessing pipeline."""
    text = remove_html_tags(text)
    text = to_lowercase(text)
    text = remove_punctuation(text)
    text = remove_stopwords_fn(text)
    tokens = tokenize_text(text)
    tokens = lemmatize_tokens(tokens)
    return ' '.join(tokens)

# Apply preprocessing
print("Applying preprocessing pipeline...")
df['cleaned_text'] = df['email_text'].apply(preprocess_pipeline)

# Show before/after example
print("\n--- Preprocessing Example ---")
print(f"BEFORE: {df.iloc[0]['email_text'][:150]}...")
print(f"\nAFTER:  {df.iloc[0]['cleaned_text'][:150]}...")

# Save cleaned data
os.makedirs("dataset/cleaned", exist_ok=True)
df.to_csv("dataset/cleaned/cleaned_emails.csv", index=False)
print("\n✅ Preprocessing complete! Cleaned data saved.")

# %% [markdown]
# ## 4. Exploratory Data Analysis & Visualization
#
# ### 4.1 Dataset Distribution

# %%
# Plot dataset distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
colors = ['#2ecc71', '#e74c3c']
label_counts = df['label'].value_counts()

# Bar chart
bars = axes[0].bar(label_counts.index, label_counts.values, color=colors,
                   edgecolor='white', linewidth=2, width=0.6)
axes[0].set_title('Dataset Distribution', fontsize=16, fontweight='bold')
axes[0].set_xlabel('Email Type', fontsize=13)
axes[0].set_ylabel('Count', fontsize=13)
for bar, count in zip(bars, label_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 10,
                 f'{count}', ha='center', fontsize=14, fontweight='bold')

# Pie chart
axes[1].pie(label_counts.values, labels=label_counts.index, colors=colors,
            autopct='%1.1f%%', startangle=90, explode=(0.05, 0.05), shadow=True,
            textprops={'fontsize': 13})
axes[1].set_title('Class Proportion', fontsize=16, fontweight='bold')

plt.suptitle('Phishing Email Dataset Overview', fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
os.makedirs("results/figures", exist_ok=True)
plt.savefig("results/figures/dataset_distribution.png", dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 4.2 Word Clouds

# %%
# Generate word clouds
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# Phishing word cloud
phishing_text = ' '.join(df[df['label'] == 'phishing']['cleaned_text'].dropna())
wc_phish = WordCloud(width=800, height=400, background_color='white',
                     colormap='Reds', max_words=150, random_state=42).generate(phishing_text)
axes[0].imshow(wc_phish, interpolation='bilinear')
axes[0].set_title('🚨 Phishing Emails', fontsize=16, fontweight='bold', color='#e74c3c')
axes[0].axis('off')

# Legitimate word cloud
legit_text = ' '.join(df[df['label'] == 'legitimate']['cleaned_text'].dropna())
wc_legit = WordCloud(width=800, height=400, background_color='white',
                     colormap='Greens', max_words=150, random_state=42).generate(legit_text)
axes[1].imshow(wc_legit, interpolation='bilinear')
axes[1].set_title('✅ Legitimate Emails', fontsize=16, fontweight='bold', color='#2ecc71')
axes[1].axis('off')

plt.suptitle('Word Frequency Analysis', fontsize=20, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("results/figures/word_clouds.png", dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 5. Feature Extraction
#
# We extract four types of features:
# 1. **TF-IDF** — Text-based features from cleaned email text
# 2. **URL Detection** — Count and presence of URLs
# 3. **Sender Domain** — Domain type classification
# 4. **Word Frequency Patterns** — Urgency, credential, and financial word counts

# %%
# 5.1 TF-IDF Features
tfidf_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                                    min_df=2, max_df=0.95, sublinear_tf=True)
tfidf_matrix = tfidf_vectorizer.fit_transform(df['cleaned_text'])
print(f"TF-IDF features: {tfidf_matrix.shape[1]}")

# %%
# 5.2 URL Detection Features
url_pattern = r'https?://[^\s<>"\']+|www\.[^\s<>"\']+' 
suspicious_tlds = ['.tk', '.ml', '.ga', '.cf', '.gq', '.xyz', '.top']

url_features = pd.DataFrame()
url_features['url_count'] = df['email_text'].apply(lambda x: len(re.findall(url_pattern, str(x))))
url_features['has_url'] = (url_features['url_count'] > 0).astype(int)
url_features['suspicious_url_count'] = df['email_text'].apply(
    lambda x: sum(1 for url in re.findall(url_pattern, str(x))
                  if any(tld in url.lower() for tld in suspicious_tlds)))
print(f"URL features: {url_features.shape[1]}")

# %%
# 5.3 Sender Domain Features
free_domains = ['gmail.com', 'yahoo.com', 'hotmail.com', 'outlook.com', 'aol.com']
sender_features = pd.DataFrame()

def get_domain(email):
    return email.split('@')[-1].lower() if isinstance(email, str) and '@' in email else ""

domains = df['sender'].apply(get_domain)
sender_features['is_free_email'] = domains.apply(lambda d: 1 if d in free_domains else 0)
sender_features['is_suspicious_tld'] = domains.apply(
    lambda d: 1 if any(d.endswith(t) for t in suspicious_tlds) else 0)
sender_features['domain_length'] = domains.apply(len)
sender_features['has_numbers_in_domain'] = domains.apply(
    lambda d: 1 if any(c.isdigit() for c in d.split('.')[0]) else 0)
print(f"Sender features: {sender_features.shape[1]}")

# %%
# 5.4 Word Frequency Pattern Features
urgency_words = ['urgent', 'immediately', 'expire', 'suspended', 'limited',
                 'act now', 'warning', 'alert', 'failure', 'permanently']
credential_words = ['password', 'login', 'verify', 'confirm', 'identity',
                    'authenticate', 'credential', 'secure', 'security']
financial_words = ['payment', 'bank', 'account', 'credit card', 'transaction',
                   'billing', 'refund', 'prize', 'winner', 'claim']

word_features = pd.DataFrame()
word_features['urgency_word_count'] = df['email_text'].apply(
    lambda x: sum(1 for w in urgency_words if w in str(x).lower()))
word_features['credential_word_count'] = df['email_text'].apply(
    lambda x: sum(1 for w in credential_words if w in str(x).lower()))
word_features['financial_word_count'] = df['email_text'].apply(
    lambda x: sum(1 for w in financial_words if w in str(x).lower()))
word_features['avg_word_length'] = df['email_text'].apply(
    lambda x: np.mean([len(w) for w in str(x).split()]) if str(x).split() else 0)
word_features['email_length'] = df['email_text'].apply(lambda x: len(str(x)))
word_features['exclamation_count'] = df['email_text'].apply(lambda x: str(x).count('!'))
word_features['uppercase_ratio'] = df['email_text'].apply(
    lambda x: sum(1 for c in str(x) if c.isupper()) / max(len(str(x)), 1))
print(f"Word frequency features: {word_features.shape[1]}")

# %%
# Combine all features and scale
metadata = pd.concat([url_features, sender_features, word_features], axis=1)
metadata_sparse = csr_matrix(metadata.values.astype(float))
X_unscaled = hstack([tfidf_matrix, metadata_sparse])

feature_scaler = MaxAbsScaler()
X = feature_scaler.fit_transform(X_unscaled)

feature_names = tfidf_vectorizer.get_feature_names_out().tolist() + metadata.columns.tolist()
print(f"\n✅ Total features combined and scaled: {X.shape[1]}")
print(f"   TF-IDF: {tfidf_matrix.shape[1]} | Metadata: {metadata_sparse.shape[1]}")

# %% [markdown]
# ## 6. Model Training
#
# We train and compare 4 classifiers:
# 1. Logistic Regression
# 2. Random Forest
# 3. Naive Bayes (MultinomialNB)
# 4. MLPClassifier (Simple Neural Network)

# %%
# Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(df['label'])
print(f"Label encoding: {dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))}")

# Train-test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set:  {X_test.shape[0]} samples")

# %%
# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs',
                                               random_state=42, n_jobs=-1),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=30,
                                             min_samples_split=5, random_state=42, n_jobs=-1),
    "Naive Bayes": MultinomialNB(alpha=1.0),
    "MLPClassifier": MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu',
                                    solver='adam', max_iter=300, early_stopping=True,
                                    random_state=42, verbose=False),
}

# Train all models
trained_models = {}

for name, model in models.items():
    print(f"\nTraining: {name}...")
    model.fit(X_train, y_train)
    trained_models[name] = model
    print(f"  ✅ {name} trained successfully!")

# Save models
os.makedirs("models", exist_ok=True)
for name, model in trained_models.items():
    filename = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(model, f"models/{filename}")
joblib.dump(tfidf_vectorizer, "models/tfidf_vectorizer.pkl")
joblib.dump(nb_scaler, "models/naive_bayes_scaler.pkl")
joblib.dump(encoder, "models/label_encoder.pkl")
print("\n✅ All models saved to models/ directory")

# %% [markdown]
# ## 7. Model Evaluation
#
# We evaluate each model using:
# - Accuracy, Precision, Recall, F1-Score
# - Confusion Matrix
# - Detailed Classification Report

# %%
# Evaluate all models
all_results = {}
label_names = encoder.classes_.tolist()

print("=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)

for name, model in trained_models.items():
    if name == "Naive Bayes":
        X_test_input = nb_scaler.transform(X_test)
    else:
        X_test_input = X_test

    y_pred = model.predict(X_test_input)

    results = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted'),
        'recall': recall_score(y_test, y_pred, average='weighted'),
        'f1_score': f1_score(y_test, y_pred, average='weighted'),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'y_pred': y_pred,
    }
    all_results[name] = results

    print(f"\n--- {name} ---")
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1-Score:  {results['f1_score']:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=label_names))

# Save metrics
os.makedirs("results/metrics", exist_ok=True)
import json
comparison = {n: {k: v for k, v in r.items() if k != 'y_pred'}
              for n, r in all_results.items()}
with open("results/metrics/model_comparison.json", 'w') as f:
    json.dump(comparison, f, indent=2, default=str)
print("✅ Metrics saved to results/metrics/")

# %% [markdown]
# ## 8. Visualization — Confusion Matrices

# %%
# Plot confusion matrices for all models
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()
cmaps = ['Blues', 'Greens', 'Oranges', 'Purples']

for idx, (name, results) in enumerate(all_results.items()):
    cm = np.array(results['confusion_matrix'])
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmaps[idx], ax=axes[idx],
                xticklabels=['Legitimate', 'Phishing'],
                yticklabels=['Legitimate', 'Phishing'],
                linewidths=2, linecolor='white',
                annot_kws={'size': 16, 'fontweight': 'bold'})
    axes[idx].set_title(f'{name}', fontsize=14, fontweight='bold')
    axes[idx].set_xlabel('Predicted', fontsize=11)
    axes[idx].set_ylabel('True', fontsize=11)

plt.suptitle('Confusion Matrices — All Models', fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("results/figures/confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 9. Feature Importance (Random Forest)

# %%
# Plot top 20 feature importances
rf_model = trained_models['Random Forest']
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1][:20]
top_features = [feature_names[i] if i < len(feature_names) else f"feat_{i}" for i in indices]
top_importances = importances[indices]

fig, ax = plt.subplots(figsize=(12, 8))
colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, 20))
ax.barh(range(20), top_importances, color=colors, edgecolor='white', height=0.7)
ax.set_yticks(range(20))
ax.set_yticklabels(top_features, fontsize=10)
ax.set_xlabel('Importance Score', fontsize=13)
ax.set_title('Top 20 Feature Importances (Random Forest)', fontsize=16, fontweight='bold')
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/feature_importance.png", dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 10. Model Comparison Chart

# %%
# Grouped bar chart comparing all models
model_names = list(all_results.keys())
metrics_list = ['accuracy', 'precision', 'recall', 'f1_score']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(model_names))
width = 0.18

for i, (metric, label) in enumerate(zip(metrics_list, metric_labels)):
    values = [all_results[m][metric] for m in model_names]
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, values, width, label=label, color=colors[i],
                  edgecolor='white', linewidth=1.5)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                f'{bar.get_height():.2f}', ha='center', fontsize=8, fontweight='bold')

ax.set_xlabel('Model', fontsize=14)
ax.set_ylabel('Score', fontsize=14)
ax.set_title('Model Performance Comparison', fontsize=18, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, fontsize=11, fontweight='bold')
ax.set_ylim(0, 1.12)
ax.legend(loc='upper right', fontsize=11)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/model_comparison.png", dpi=150, bbox_inches='tight')
plt.show()

# Determine best model
best = max(all_results, key=lambda k: all_results[k]['f1_score'])
print(f"\n🏆 Best Model: {best} (F1-Score: {all_results[best]['f1_score']:.4f})")

# %% [markdown]
# ## 11. Prediction System
#
# Test the model with sample email texts.

# %%
# Prediction function
def predict_email(text, model=None, vectorizer=None, scaler=None):
    """Predict if an email is phishing or legitimate."""
    if model is None:
        model = trained_models['Logistic Regression']
    if vectorizer is None:
        vectorizer = tfidf_vectorizer

    # Preprocess
    cleaned = preprocess_pipeline(text)

    # TF-IDF features
    tfidf_feat = vectorizer.transform([cleaned])

    # URL features
    url_count = len(re.findall(url_pattern, text))
    has_url = 1 if url_count > 0 else 0
    susp_url = sum(1 for u in re.findall(url_pattern, text)
                   if any(t in u.lower() for t in suspicious_tlds))

    # Sender features (default for unknown sender)
    sender_feat = [0, 0, 0, 0]

    # Word frequency features
    urgency = sum(1 for w in urgency_words if w in text.lower())
    creds = sum(1 for w in credential_words if w in text.lower())
    finance = sum(1 for w in financial_words if w in text.lower())
    avg_wlen = np.mean([len(w) for w in text.split()]) if text.split() else 0
    email_len = len(text)
    excl = text.count('!')
    upper = sum(1 for c in text if c.isupper()) / max(len(text), 1)

    # Combine metadata
    meta = np.array([[url_count, has_url, susp_url] + sender_feat +
                     [urgency, creds, finance, avg_wlen, email_len, excl, upper]])
    meta_sparse = csr_matrix(meta)
    features = hstack([tfidf_feat, meta_sparse])

    # Apply scaler for NB
    if scaler is not None:
        features = scaler.transform(features)

    # Predict
    pred = model.predict(features)[0]
    label = "🚨 PHISHING" if pred == 1 else "✅ LEGITIMATE"

    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(features)[0]
        confidence = max(probs)
    else:
        confidence = 1.0

    return label, confidence

# %%
# Test with example emails
test_emails = [
    "URGENT: Your account has been compromised! Click http://fake-bank.xyz/login to verify now!",
    "Hi Team, our weekly standup meeting is tomorrow at 10 AM. Please prepare sprint updates.",
    "You have won $10,000! Claim your prize by sending your bank details to claim@winner.tk",
    "Reminder: Your doctor appointment is on Monday at 2:30 PM. Please bring your insurance card.",
]

print("=" * 60)
print("PREDICTION SYSTEM TEST")
print("=" * 60)

for email in test_emails:
    label, conf = predict_email(email)
    print(f"\nEmail: {email[:80]}...")
    print(f"Result: {label} (Confidence: {conf:.2%})")
    print("-" * 40)

# %% [markdown]
# ## 12. Conclusion
#
# ### Summary
# - We built a complete phishing email detection system using NLP and ML
# - The dataset contained 2,000 synthetic email samples (phishing + legitimate)
# - Text was preprocessed using HTML removal, lowercasing, punctuation removal,
#   stopword removal, tokenization, and lemmatization
# - Features were extracted using TF-IDF, URL detection, sender domain analysis,
#   and word frequency patterns
# - Four models were trained and compared: Logistic Regression, Random Forest,
#   Naive Bayes, and MLPClassifier
# - All models achieved strong performance on the classification task
#
# ### Next Steps
# - Test with real-world phishing email datasets
# - Implement deep learning models (LSTM, BERT)
# - Deploy as a browser extension or email filter
# - Add multilingual support
#
# ---
# **IICT Summer Internship Project | Indian Institute of Computing and Technology**
