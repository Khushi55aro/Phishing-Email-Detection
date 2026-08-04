# 🛡️ AI-Driven Phishing Email Detection Using NLP

## IICT Summer Internship Project
**Indian Institute of Computing and Technology**
Affiliated: I-STEM, Office of the Principal Scientific Adviser to the Government of India

---

## 📋 Project Overview

This project implements a **machine learning system** that automatically detects phishing emails using **Natural Language Processing (NLP)** and metadata analysis. The system preprocesses email text, extracts linguistic and structural features, trains multiple classifiers, and provides real-time email classification with confidence scores.

### Learning Outcomes
- ✅ Understand how NLP supports cybersecurity
- ✅ Gain hands-on experience in text classification and model evaluation
- ✅ Learn ethical AI practices for digital threat detection
- ✅ Strengthen teamwork and research presentation skills

---

## 📁 Project Structure

```
IICT_project/
├── dataset/
│   ├── raw/                        # Original dataset (2,000 emails)
│   │   └── phishing_emails.csv
│   └── cleaned/                    # Preprocessed dataset
│       └── cleaned_emails.csv
├── notebooks/
│   └── phishing_detection_notebook.py  # Complete Jupyter-compatible notebook
├── models/
│   ├── logistic_regression.pkl     # Trained Logistic Regression model
│   ├── random_forest.pkl           # Trained Random Forest model
│   ├── naive_bayes.pkl             # Trained Naive Bayes model
│   ├── mlpclassifier.pkl           # Trained MLPClassifier model
│   ├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
│   ├── naive_bayes_scaler.pkl      # Scaler for Naive Bayes
│   └── label_encoder.pkl           # Label encoder
├── src/
│   ├── __init__.py                 # Package initializer
│   ├── data_collection.py          # Dataset generation & loading
│   ├── preprocessing.py            # NLP text preprocessing pipeline
│   ├── feature_extraction.py       # Feature engineering (TF-IDF + metadata)
│   ├── model_training.py           # Train all 4 ML models
│   ├── evaluation.py               # Model evaluation & metrics
│   ├── visualization.py            # Charts, plots & visual analytics
│   ├── prediction.py               # CLI prediction system
│   └── app.py                      # Streamlit web application
├── results/
│   ├── figures/                    # All visualization plots (PNG)
│   │   ├── dataset_distribution.png
│   │   ├── word_clouds.png
│   │   ├── confusion_matrices.png
│   │   ├── feature_importance.png
│   │   └── model_comparison.png
│   └── metrics/                    # Model evaluation metrics (JSON)
│       └── model_comparison.json
├── report/
│   ├── project_report.md           # Full project report
│   └── presentation.md             # Presentation slides content
├── requirements.txt                # Python dependencies
├── README.md                       # This file
└── main.py                         # Pipeline entry point
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone or download the project:**
   ```bash
   cd IICT_project
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download NLTK data:**
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
   ```

### Running the Project

#### Run the Complete Pipeline
```bash
python main.py
```
This will:
1. Generate the phishing email dataset (2,000 samples)
2. Preprocess all email texts using the NLP pipeline
3. Extract TF-IDF + metadata features
4. Train all 4 ML models
5. Evaluate models and generate metrics
6. Create all visualizations

#### Run the Prediction CLI
```bash
python src/prediction.py
```
Enter email text interactively to get phishing/legitimate predictions with confidence scores.

#### Launch the Streamlit Web App
```bash
streamlit run src/app.py
```
Opens a browser-based interface for testing emails.

#### Run the Jupyter Notebook
Open `notebooks/phishing_detection_notebook.py` in VS Code (with Python extension) or convert to `.ipynb`:
```bash
pip install jupytext
jupytext --to notebook notebooks/phishing_detection_notebook.py
jupyter notebook notebooks/phishing_detection_notebook.ipynb
```

---

## 🔬 Methodology

| Phase | Description |
|-------|-------------|
| **Data Collection** | Generate phishing and legitimate email samples |
| **Data Cleaning** | Remove HTML tags, punctuation, and stopwords |
| **Feature Engineering** | Apply TF-IDF, word embeddings, and metadata extraction |
| **Model Development** | Train multiple classifiers and tune hyperparameters |
| **Evaluation** | Compare models and interpret results |
| **Deployment (Optional)** | Create a simple web interface for live email classification |

### Preprocessing Pipeline
1. Remove HTML tags (BeautifulSoup)
2. Convert to lowercase
3. Remove punctuation
4. Remove stopwords (NLTK)
5. Tokenization (NLTK word_tokenize)
6. Lemmatization (WordNetLemmatizer)

### Feature Extraction
- **TF-IDF**: 5,000 text features with bigrams
- **URL Detection**: URL count, presence, suspicious TLDs
- **Sender Domain**: Free email flag, suspicious TLD, domain length
- **Word Patterns**: Urgency, credential, financial word counts

### ML Models
1. **Logistic Regression** — Linear classifier with L2 regularization
2. **Random Forest** — Ensemble of 200 decision trees
3. **Naive Bayes** — Probabilistic classifier (MultinomialNB)
4. **MLPClassifier** — Neural network with 2 hidden layers (128, 64)

---

## 📊 Results

All models are evaluated using:
- **Accuracy** — Overall prediction correctness
- **Precision** — Of predicted phishing, how many are truly phishing
- **Recall** — Of actual phishing, how many were detected
- **F1-Score** — Harmonic mean of precision and recall
- **Confusion Matrix** — Detailed breakdown of predictions

Results are saved in `results/metrics/model_comparison.json`.

### Visualizations Generated
- `dataset_distribution.png` — Class balance overview
- `word_clouds.png` — Phishing vs. legitimate word frequencies
- `confusion_matrices.png` — Prediction accuracy heatmaps
- `feature_importance.png` — Top 20 Random Forest features
- `model_comparison.png` — Side-by-side model performance

---

## 🛠️ Technologies Used

| Library | Purpose |
|---------|---------|
| pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| NLTK | Natural Language Processing |
| scikit-learn | Machine learning algorithms |
| matplotlib | Data visualization |
| seaborn | Statistical visualizations |
| wordcloud | Word cloud generation |
| BeautifulSoup4 | HTML tag removal |
| Streamlit | Web application framework |
| joblib | Model serialization |

---

## 👥 Author

**IICT Summer Intern**
Indian Institute of Computing and Technology
New Delhi, India

---

## 📄 License

This project is developed as part of the IICT Summer Internship Training program
and is intended for educational and evaluation purposes.

---

## 🙏 Acknowledgments

- Indian Institute of Computing and Technology (IICT)
- I-STEM, Office of the Principal Scientific Adviser to the Government of India
- scikit-learn, NLTK, and open-source community contributors
