# =============================================================================
# IICT Summer Internship Project
# AI-Driven Phishing Email Detection Using NLP
# main.py — Complete Pipeline Entry Point
# =============================================================================

"""
Main Pipeline Script
---------------------
Runs the entire phishing email detection pipeline end-to-end:

    1. Dataset Generation    → dataset/raw/
    2. Text Preprocessing    → dataset/cleaned/
    3. Feature Extraction    → models/tfidf_vectorizer.pkl
    4. Model Training        → models/*.pkl
    5. Model Evaluation      → results/metrics/
    6. Visualization         → results/figures/

Usage:
    python main.py

After running, use the prediction system:
    python src/prediction.py

Or launch the Streamlit app:
    streamlit run src/app.py
"""

import os
import sys
import time

# Add project root to path for imports
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Import all project modules
from src.data_collection import generate_dataset, load_dataset
from src.preprocessing import preprocess_dataset
from src.feature_extraction import extract_all_features
from src.model_training import train_all_models, split_data, encode_labels
from src.evaluation import evaluate_all_models, print_detailed_reports
from src.visualization import generate_all_visualizations


def print_banner():
    """Print the project banner."""
    print("\n" + "=" * 65)
    print("  +-------------------------------------------------------+")
    print("  |   AI-DRIVEN PHISHING EMAIL DETECTION USING NLP        |")
    print("  |   IICT Summer Internship Project                     |")
    print("  |   Indian Institute of Computing and Technology       |")
    print("  +-------------------------------------------------------+")
    print("=" * 65)


def print_step(step_num, title):
    """Print a formatted step header."""
    print(f"\n{'-' * 65}")
    print(f"  STEP {step_num}: {title}")
    print(f"{'-' * 65}")


def run_pipeline():
    """
    Execute the complete phishing email detection pipeline.

    Steps:
        1. Generate/load dataset
        2. Preprocess text data
        3. Extract features (TF-IDF + metadata)
        4. Train all 4 ML models
        5. Evaluate models on test set
        6. Generate all visualizations
    """
    print_banner()
    start_time = time.time()

    # =====================================================================
    # STEP 1: Dataset Generation
    # =====================================================================
    print_step(1, "DATASET GENERATION")

    raw_path = os.path.join(project_root, "dataset", "raw", "phishing_emails.csv")

    if os.path.exists(raw_path):
        print(f"[i] Dataset already exists at: {raw_path}")
        print("[i] Loading existing dataset...")
        df = load_dataset(raw_path)
    else:
        print("[+] Generating synthetic phishing email dataset...")
        df = generate_dataset(
            num_samples=2000,
            output_dir=os.path.join(project_root, "dataset", "raw"),
            seed=42
        )

    print(f"\n    Dataset shape: {df.shape}")
    print(f"    Columns: {list(df.columns)}")
    print(f"    Label distribution:\n{df['label'].value_counts().to_string()}")

    # =====================================================================
    # STEP 2: Text Preprocessing
    # =====================================================================
    print_step(2, "TEXT PREPROCESSING")

    df = preprocess_dataset(
        df,
        text_column="email_text",
        output_dir=os.path.join(project_root, "dataset", "cleaned")
    )

    # =====================================================================
    # STEP 3: Feature Extraction
    # =====================================================================
    print_step(3, "FEATURE EXTRACTION")

    features, vectorizer, feature_scaler, feature_names = extract_all_features(
        df,
        text_column="email_text",
        cleaned_column="cleaned_text",
        sender_column="sender",
        max_tfidf_features=5000,
        save_dir=os.path.join(project_root, "models")
    )

    print(f"\n    Feature matrix shape: {features.shape}")

    # =====================================================================
    # STEP 4: Model Training
    # =====================================================================
    print_step(4, "MODEL TRAINING")

    # Encode labels
    labels, label_encoder = encode_labels(df['label'])
    label_names = label_encoder.classes_.tolist()
    print(f"    Label mapping: {dict(zip(label_names, label_encoder.transform(label_names)))}")

    # Split data (80/20)
    X_train, X_test, y_train, y_test = split_data(features, labels)

    # Train all 4 models
    trained_models = train_all_models(
        X_train, y_train,
        save_dir=os.path.join(project_root, "models")
    )

    # Save label encoder
    import joblib
    encoder_path = os.path.join(project_root, "models", "label_encoder.pkl")
    joblib.dump(label_encoder, encoder_path)
    print(f"    Label encoder saved to: {encoder_path}")

    # =====================================================================
    # STEP 5: Model Evaluation
    # =====================================================================
    print_step(5, "MODEL EVALUATION")

    all_results = evaluate_all_models(
        trained_models, X_test, y_test,
        label_names=label_names,
        save_dir=os.path.join(project_root, "results", "metrics")
    )

    # Print detailed reports
    print_detailed_reports(all_results)

    # =====================================================================
    # STEP 6: Visualization
    # =====================================================================
    print_step(6, "GENERATING VISUALIZATIONS")

    generate_all_visualizations(
        df, all_results, trained_models, feature_names,
        save_dir=os.path.join(project_root, "results", "figures")
    )

    # =====================================================================
    # SUMMARY
    # =====================================================================
    elapsed = time.time() - start_time

    print("\n" + "=" * 65)
    print("  [OK] PIPELINE COMPLETE!")
    print("=" * 65)
    print(f"\n  Total execution time: {elapsed:.1f} seconds")
    print(f"\n  Output files generated:")
    print(f"     - Dataset:        dataset/raw/phishing_emails.csv")
    print(f"     - Cleaned data:   dataset/cleaned/cleaned_emails.csv")
    print(f"     - Models:         models/*.pkl")
    print(f"     - Metrics:        results/metrics/*.json")
    print(f"     - Visualizations: results/figures/*.png")
    print(f"\n  Next steps:")
    print(f"     - Run prediction CLI:   python src/prediction.py")
    print(f"     - Launch Streamlit app:  streamlit run src/app.py")
    print(f"     - Open Jupyter notebook: notebooks/phishing_detection_notebook.py")
    print("=" * 65 + "\n")


# =====================================================================
# Entry Point
# =====================================================================
if __name__ == "__main__":
    run_pipeline()
