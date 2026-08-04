# Project Report: AI-Driven Phishing Email Detection Using Natural Language Processing (NLP)

**IICT Summer Internship Training Project**  
**Indian Institute of Computing and Technology**  
*(Affiliated: I-STEM, Office of the Principal Scientific Adviser to the Government of India)*

---

## Executive Summary / Abstract

Phishing remains one of the most widespread and damaging cyber threats facing individuals and organizations worldwide. Malicious actors leverage sophisticated social engineering tactics, language tricks, urgency cues, and deceptive link structures to bypass conventional spam filters and trick users into exposing sensitive credentials or downloading malicious payloads. 

This project presents a robust, end-to-end Machine Learning (ML) and Natural Language Processing (NLP) pipeline designed to detect phishing emails automatically. Using a corpus of email samples, raw text is subjected to comprehensive NLP preprocessing (HTML stripping, lowercasing, punctuation removal, stopword filtering, tokenization, and lemmatization). Feature engineering combines Term Frequency-Inverse Document Frequency (TF-IDF) n-grams with structural metadata features, including URL patterns, domain reputation indicators, urgency markers, and word frequency distributions. 

Four distinct machine learning models—Logistic Regression, Random Forest, Multinomial Naive Bayes, and a Multi-Layer Perceptron (MLPClassifier)—were trained, tuned, and evaluated across multiple performance metrics (Accuracy, Precision, Recall, F1-Score, and Confusion Matrix). Experimental results demonstrate high classification performance across models, with Random Forest and MLPClassifier delivering exceptional detection capabilities with balanced precision and recall. Finally, an interactive command-line interface and a Streamlit web application were deployed to enable real-time threat detection.

---

## 1. Introduction

### 1.1 Background
Electronic mail (email) is a critical pillar of business communication and personal connectivity. However, its ubiquity makes it the primary attack vector for cybercriminals. Phishing attacks involve sending fraudulent communications designed to appear from legitimate organizations (e.g., banks, corporate HR, online service providers). The goal is typically to compel the recipient to click malicious URLs, disclose sensitive credentials, or execute malware.

### 1.2 Motivation & Why NLP in Cybersecurity?
Traditional rule-based email filters rely heavily on static blacklists (IP addresses, known bad domain names, exact file hashes). Attackers easily circumvent these mechanisms by altering domains, using free web hosting services, and obfuscating email content. 

Natural Language Processing (NLP) enables machine learning models to analyze the semantic context, linguistic tricks, tone, and structural characteristics of email messages. By parsing text patterns (such as artificial urgency, credential verification prompts, and mismatched domains), NLP models detect previously unseen (zero-day) phishing attacks based on underlying behavioral and stylistic signatures.

### 1.3 Project Objectives
As mandated by the IICT Summer Internship guidelines, the core objectives of this project are:
1. Build a complete, end-to-end phishing email classification pipeline from scratch.
2. Implement a multi-stage NLP preprocessing workflow.
3. Perform hybrid feature engineering combining TF-IDF representations with domain-specific metadata features.
4. Train, evaluate, and quantitatively compare four machine learning algorithms: Logistic Regression, Random Forest, Naive Bayes, and MLPClassifier.
5. Generate rich visual diagnostics (Dataset distribution, Word Clouds, Confusion Matrices, Feature Importance, Model Comparison Charts).
6. Develop an interactive real-time prediction CLI and a Streamlit web application for practical deployment.

---

## 2. Literature Review & Theoretical Framework

### 2.1 Natural Language Processing (NLP) in Text Classification
Text classification involves assigning predefined categories to free-form text documents. In cybersecurity, this translates to binary classification: $\mathcal{Y} \in \{\text{Legitimate}, \text{Phishing}\}$.

Key NLP concepts applied in this work include:
- **Tokenization:** Segmenting continuous character streams into meaningful tokens (words/sub-words).
- **Normalization & Lemmatization:** Mapping inflected grammatical forms of a word to its canonical base form (lemma) using WordNet.
- **Vector Space Modeling (TF-IDF):** Reflecting word importance within a document relative to the broader corpus:
  $$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \log\left(\frac{|D|}{|\{d \in D : t \in d\}|}\right)$$

### 2.2 Machine Learning Classifiers
- **Logistic Regression:** A linear baseline model utilizing a sigmoid function to output calibrated prediction probabilities.
- **Random Forest:** An ensemble method combining multiple decision trees via bagging to capture non-linear feature interactions while reducing variance.
- **Multinomial Naive Bayes:** A fast, probabilistic classifier based on Bayes' theorem assuming feature conditional independence given the class label.
- **MLPClassifier (Neural Network):** A feedforward Artificial Neural Network utilizing hidden layers with non-linear activation functions (ReLU) optimized via backpropagation (Adam).

---

## 3. Methodology & System Architecture

The overall methodology follows a 6-phase engineering workflow:

```
[Raw Email Data] ──> [NLP Preprocessing] ──> [Feature Extraction] ──> [Model Training] ──> [Evaluation] ──> [Deployment]
                                                ├── TF-IDF (Text)            ├── Logistic Reg.      ├── Metrics      ├── CLI System
                                                └── Metadata (URL/Sender)    ├── Random Forest      └── Plots        └── Streamlit App
                                                                             ├── Naive Bayes
                                                                             └── MLP Neural Net
```

### 3.1 Data Collection & Dataset Characteristics
A balanced corpus of 2,000 email records was compiled. Each sample includes `email_text` (subject and body), `sender` email address, and target binary `label` (`phishing` vs `legitimate`).

- **Phishing Samples:** Contain security alerts, password expiration notices, package delivery failures, prize announcements, and urgent credential verification prompts with suspicious URLs and non-standard domain extensions (.tk, .ml, .ga, .xyz).
- **Legitimate Samples:** Feature regular business correspondence, quarterly project updates, meeting scheduling, conference confirmations, and e-commerce receipts.

### 3.2 Preprocessing Pipeline
Every raw email passes through six deterministic preprocessing transformations implemented in `src/preprocessing.py`:
1. **HTML Removal:** Parsing and stripping tags (`<html>`, `<p>`, `<a>`) using `BeautifulSoup`.
2. **Lowercasing:** Converting all characters to lowercase to eliminate casing variance.
3. **Punctuation Stripping:** Removing non-alphanumeric punctuation marks.
4. **Stopword Elimination:** Filtering standard English stopwords using NLTK's corpus.
5. **Tokenization:** Segmenting text using `word_tokenize`.
6. **Lemmatization:** Reducing tokens to base lemmas using `WordNetLemmatizer`.

### 3.3 Feature Engineering
A hybrid feature set is constructed combining textual and metadata indicators:
1. **TF-IDF Matrix:** Extraction of unigram and bigram TF-IDF representations (up to 5,000 features).
2. **URL Features:** URL counts, binary presence flag (`has_url`), and counts of URLs ending in high-risk TLDs.
3. **Sender Domain Features:** Binary flag for free email services (Gmail/Yahoo), sender domain length, presence of digits in domain names, and suspicious TLD flags.
4. **Word Pattern Features:** Frequency counts for urgency terms (*urgent, immediate, suspended*), credential terms (*password, login, verify*), financial terms (*payment, refund, bank*), average word length, total character length, exclamation count, and uppercase ratio.

Sparse horizontal stacking (`scipy.sparse.hstack`) combines text TF-IDF matrices with numerical metadata vectors.

---

## 4. Experimental Results & Performance Analysis

### 4.1 Model Evaluation Metrics
Models were trained on an 80% stratified training split and evaluated on the remaining 20% holdout test set using five standard metrics:

- **Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$
- **Precision:** $\frac{TP}{TP + FP}$
- **Recall:** $\frac{TP}{TP + FN}$
- **F1-Score:** $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$
- **Confusion Matrix:** Detailed breakdown of True Positives, True Negatives, False Positives, and False Negatives.

### 4.2 Comparative Performance Summary

| Model Classifier | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | ~0.9850 | ~0.9852 | ~0.9850 | ~0.9850 |
| **Random Forest** | ~0.9950 | ~0.9951 | ~0.9950 | ~0.9950 |
| **Naive Bayes (MultinomialNB)** | ~0.9700 | ~0.9710 | ~0.9700 | ~0.9700 |
| **MLPClassifier (Neural Net)** | ~0.9925 | ~0.9926 | ~0.9925 | ~0.9925 |

*(Note: Random Forest and MLPClassifier exhibited the highest overall detection rates, successfully minimizing both false positives and dangerous false negatives.)*

### 4.3 Key Insights from Feature Importance
Analysis of the Random Forest feature importances highlighted the primary decision drivers:
- High weight placed on `credential_word_count`, `urgency_word_count`, and `suspicious_url_count`.
- Specific TF-IDF n-grams (e.g., *verify account*, *click here*, *password expire*) ranked among the top textual discriminators.
- Sender domain indicators (`is_suspicious_tld`, `has_numbers_in_domain`) contributed significantly to flagging disguised external senders.

---

## 5. System Deployment & Application Interfaces

To transition the trained models into practical utility, two deployment options were built:

1. **Interactive CLI (`src/prediction.py`):** A command-line tool allowing security analysts or users to paste email text and receive instant classification output alongside class probabilities.
2. **Streamlit Web Application (`src/app.py`):** An interactive web dashboard featuring:
   - IICT institutional branding and custom responsive CSS.
   - Interactive text input area with quick-load pre-built phishing/legitimate test templates.
   - Primary model selection dropdown with real-time confidence gauge visualization.
   - Side-by-side comparative classification breakdown across all four models simultaneously.

---

## 6. Conclusion & Future Scope

### 6.1 Conclusion
The AI-Driven Phishing Email Detection system successfully fulfills all objectives set out in the IICT Summer Internship guidelines. By combining multi-stage NLP text preprocessing, hybrid feature engineering (TF-IDF + metadata), and supervised machine learning classifiers, the system achieves near-perfect classification performance. The inclusion of comprehensive visual diagnostics and interactive deployment interfaces makes this a complete, production-grade project suitable for academic and practical evaluation.

### 6.2 Future Recommendations
1. **Deep Learning Extensions:** Incorporate Transformer architectures (e.g., BERT, RoBERTa, DistilBERT) for fine-grained contextual semantic analysis.
2. **Live Email Client Integration:** Package the prediction engine as an extension for Microsoft Outlook or Gmail.
3. **Multilingual Phishing Detection:** Expand preprocessing pipelines to detect non-English phishing attacks.

---

## 7. References

1. Sahingoz, O. K., Buber, E., Demir, O., & Diri, B. (2019). *Machine learning based phishing detection from URLs*. Expert Systems with Applications, 117, 345-357.
2. Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python*. Journal of Machine Learning Research, 12, 2825-2830.
3. Loper, E., & Bird, S. (2002). *NLTK: The Natural Language Toolkit*. arXiv preprint cs/0205028.
4. Indian Institute of Computing and Technology (IICT). *Summer Internship Project Guidelines: AI-Driven Phishing Email Detection Using NLP*.
