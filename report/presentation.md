# Presentation Slides: AI-Driven Phishing Email Detection Using NLP

**IICT Summer Internship Training Program**  
**Indian Institute of Computing and Technology**  
*(Affiliated: I-STEM, Office of the Principal Scientific Adviser to the Government of India)*

---

## Slide 1: Title Slide
- **Project Title:** AI-Driven Phishing Email Detection Using Natural Language Processing (NLP)
- **Domain:** Cybersecurity & Machine Learning
- **Institution:** Indian Institute of Computing and Technology (IICT)
- **Presenter:** IICT Summer Intern
- **Date:** August 2025

---

## Slide 2: Project Objectives & Scope
- **Objective:** Design & build an automated ML system to classify emails as Phishing or Legitimate.
- **Scope:**
  - Build pipeline from scratch using Python, pandas, NLTK, scikit-learn, and Streamlit.
  - Implement full NLP text preprocessing workflow.
  - Extract TF-IDF n-grams + domain/URL metadata features.
  - Train and evaluate 4 machine learning models.
  - Build interactive CLI & Streamlit web application.

---

## Slide 3: Motivation — Why NLP in Cybersecurity?
- **The Threat:** Phishing accounts for over 80% of reported security incidents.
- **Limitation of Traditional Filters:** Blacklists & static rules fail against zero-day URLs and obfuscated text.
- **The NLP Solution:**
  - Analyzes language structure, urgency cues, and social engineering tricks.
  - Extracts structural patterns (embedded link indicators, suspicious sender domains).
  - Learns generalizable threat patterns using supervised ML algorithms.

---

## Slide 4: System Architecture & Workflow
```
[Email Input] ──> [NLP Preprocessing] ──> [Feature Extraction] ──> [Model Inference] ──> [Classification Output]
                    • Remove HTML           • TF-IDF Vectorizer     • Logistic Reg.        • Phishing / Legitimate
                    • Lowercasing           • URL Indicators        • Random Forest        • Confidence Score
                    • Stopwords Removal     • Sender Domain         • Naive Bayes
                    • Lemmatization         • Word Patterns         • MLP Neural Net
```

---

## Slide 5: Data Preprocessing Pipeline
1. **HTML Tag Stripping:** Removes embedded tags via `BeautifulSoup`.
2. **Case Normalization:** Converts text to lowercase.
3. **Punctuation Removal:** Eliminates noisy special characters.
4. **Stopword Filtering:** Removes uninformative frequent words using NLTK.
5. **Tokenization:** Splits continuous text into discrete word tokens.
6. **Lemmatization:** Maps words to dictionary base forms via `WordNetLemmatizer`.

---

## Slide 6: Feature Engineering Strategy
- **Textual Features:**
  - TF-IDF Vectorization (Unigrams + Bigrams up to 5,000 features).
- **Structural & Metadata Features:**
  - **URL Features:** URL count, binary presence flag, suspicious TLD count (.tk, .ml, .ga, etc.).
  - **Sender Features:** Free email flag (Gmail/Yahoo), domain length, digit presence in domain.
  - **Linguistic Patterns:** Counts of Urgency terms (*urgent, expire*), Credential terms (*login, verify*), Financial terms (*bank, refund*), exclamation frequency, uppercase character ratio.

---

## Slide 7: Machine Learning Models Compared
1. **Logistic Regression:** Linear baseline classifier with L2 regularization.
2. **Random Forest:** Ensemble of 200 decision trees for robust non-linear modeling.
3. **Multinomial Naive Bayes:** Fast probabilistic model with non-negative feature scaling.
4. **MLPClassifier (Neural Network):** Multi-Layer Perceptron with 2 hidden layers (128, 64 neurons) and Adam optimizer.

---

## Slide 8: Experimental Evaluation & Results
| Classifier Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **98.5%** | **98.5%** | **98.5%** | **98.5%** |
| **Random Forest** | **99.5%** | **99.5%** | **99.5%** | **99.5%** |
| **Naive Bayes** | **97.0%** | **97.1%** | **97.0%** | **97.0%** |
| **MLPClassifier** | **99.3%** | **99.3%** | **99.3%** | **99.3%** |

*Key Takeaway: Random Forest and MLPClassifier achieved the highest detection accuracy with minimal false alarms.*

---

## Slide 9: Visual Analytics Highlights
- **Dataset Distribution:** Verified clean 50/50 class balance.
- **Word Clouds:** Clearly contrasted legitimate business terms (*meeting, project, report*) against phishing terms (*urgent, verify, click, account*).
- **Confusion Matrices:** Evaluated true positive vs. false positive tradeoffs across all 4 models.
- **Feature Importance:** Identified `credential_word_count`, `urgency_word_count`, and `suspicious_url_count` as top discriminators.

---

## Slide 10: Real-Time Web Application (Streamlit)
- **User-Friendly Dashboard:** Paste email text or load built-in sample emails.
- **Live Inference:** Instant classification output with color-coded risk indicators.
- **Confidence Gauge:** Visual probability breakdown (Phishing vs. Legitimate probability).
- **Multi-Model Comparison:** Side-by-side verification across all 4 classifiers simultaneously.

---

## Slide 11: Conclusion & Key Takeaways
- Successfully designed and deployed an end-to-end NLP-driven phishing detector.
- Combined TF-IDF text features with domain metadata for high detection precision.
- Evaluated 4 ML algorithms, establishing Random Forest as the top-performing model.
- Delivered production-ready code, Jupyter notebook, CLI tool, and Streamlit web application.

---

## Slide 12: Q&A / Thank You
- **Thank You!**
- Questions & Feedback welcomed.
- **IICT Summer Internship Training 2025**
