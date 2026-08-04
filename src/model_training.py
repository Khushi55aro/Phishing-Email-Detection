# =============================================================================
# IICT Summer Internship Project
# AI-Driven Phishing Email Detection Using NLP
# Module: model_training.py — Train Machine Learning Models
# =============================================================================

"""
Model Training Module
----------------------
Trains and compares four ML classifiers as specified in the IICT guidelines:

1. Logistic Regression
2. Random Forest
3. Naive Bayes (MultinomialNB)
4. MLPClassifier (Simple Neural Network)

Each model is trained on the same train-test split for fair comparison,
and saved to disk using joblib for later use in prediction.
"""

import os
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, MaxAbsScaler


# -------------------------------------------------------------------------
# Model Definitions
# -------------------------------------------------------------------------
def get_models():
    """
    Define and return all four classifiers with tuned hyperparameters.

    Returns:
        dict: Dictionary mapping model names to sklearn classifier instances
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,          # Ensure convergence
            C=1.0,                  # Regularization strength
            solver='lbfgs',         # Efficient for binary classification
            random_state=42,
            n_jobs=-1               # Use all CPU cores
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,       # Number of trees
            max_depth=30,           # Maximum tree depth
            min_samples_split=5,    # Minimum samples to split a node
            min_samples_leaf=2,     # Minimum samples in a leaf
            random_state=42,
            n_jobs=-1
        ),

        "Naive Bayes": MultinomialNB(
            alpha=1.0               # Laplace smoothing parameter
        ),

        "MLPClassifier": MLPClassifier(
            hidden_layer_sizes=(128, 64),   # Two hidden layers
            activation='relu',               # ReLU activation
            solver='adam',                   # Adam optimizer
            max_iter=300,                    # Maximum training iterations
            early_stopping=True,             # Stop if validation score plateaus
            validation_fraction=0.1,         # 10% for validation
            random_state=42,
            verbose=False
        ),
    }
    return models


# -------------------------------------------------------------------------
# Train-Test Split
# -------------------------------------------------------------------------
def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split features and labels into training and testing sets.

    Uses stratified splitting to maintain class distribution
    in both train and test sets.

    Parameters:
        X (sparse matrix): Feature matrix
        y (array): Target labels
        test_size (float): Fraction of data for testing (default: 0.2 = 80/20 split)
        random_state (int): Random seed for reproducibility

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y              # Maintain class balance in splits
    )

    print(f"[OK] Data split complete:")
    print(f"    Training set: {X_train.shape[0]} samples")
    print(f"    Testing set:  {X_test.shape[0]} samples")
    print(f"    Feature dimensions: {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test


# -------------------------------------------------------------------------
# Train All Models
# -------------------------------------------------------------------------
def train_all_models(X_train, y_train, save_dir="models"):
    """
    Train all four ML models and save them to disk.

    Parameters:
        X_train (sparse matrix): Training feature matrix
        y_train (array): Training labels
        save_dir (str): Directory to save trained models

    Returns:
        dict: Dictionary mapping model names to trained model instances
    """
    os.makedirs(save_dir, exist_ok=True)
    models = get_models()
    trained_models = {}

    print("\n[+] Training models...")
    print("=" * 50)

    for name, model in models.items():
        print(f"\n--- Training: {name} ---")

        # Fit model on scaled feature matrix
        model.fit(X_train, y_train)

        # Save the trained model
        filename = name.lower().replace(" ", "_") + ".pkl"
        model_path = os.path.join(save_dir, filename)
        joblib.dump(model, model_path)

        trained_models[name] = model
        print(f"    [OK] {name} trained and saved to: {model_path}")

    print("\n" + "=" * 50)
    print(f"[OK] All {len(trained_models)} models trained successfully!")

    return trained_models


# -------------------------------------------------------------------------
# Load Trained Models
# -------------------------------------------------------------------------
def load_models(model_dir="models"):
    """
    Load all trained models from disk.

    Parameters:
        model_dir (str): Directory containing saved model files

    Returns:
        dict: Dictionary mapping model names to loaded model instances
    """
    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Random Forest": "random_forest.pkl",
        "Naive Bayes": "naive_bayes.pkl",
        "MLPClassifier": "mlpclassifier.pkl",
    }

    loaded_models = {}

    for name, filename in model_files.items():
        model_path = os.path.join(model_dir, filename)
        if os.path.exists(model_path):
            loaded_models[name] = joblib.load(model_path)
            print(f"    [OK] Loaded: {name}")
        else:
            print(f"    [!] Not found: {model_path}")

    return loaded_models


# -------------------------------------------------------------------------
# Encode Labels
# -------------------------------------------------------------------------
def encode_labels(labels):
    """
    Encode text labels ('phishing', 'legitimate') to numeric values.

    Parameters:
        labels (pd.Series): Text labels

    Returns:
        tuple: (encoded_labels, label_encoder)
    """
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(labels)
    print(f"[OK] Labels encoded: {dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))}")
    return encoded, encoder


# -------------------------------------------------------------------------
# Run this module directly to test model training
# -------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Model Training Pipeline Test")
    print("IICT Summer Internship Project")
    print("=" * 60)

    import sys
    sys.path.insert(0, os.path.dirname(__file__))

    from data_collection import load_dataset
    from preprocessing import preprocess_text
    from feature_extraction import extract_all_features

    # Load and preprocess
    df = load_dataset()
    df['cleaned_text'] = df['email_text'].apply(preprocess_text)

    # Extract features
    features, vectorizer, feature_names = extract_all_features(df)

    # Encode labels
    labels, encoder = encode_labels(df['label'])

    # Split data
    X_train, X_test, y_train, y_test = split_data(features, labels)

    # Train models
    trained_models = train_all_models(X_train, y_train)

    print("\nTraining complete! Models saved to 'models/' directory.")
