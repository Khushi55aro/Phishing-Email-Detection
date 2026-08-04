# =============================================================================
# IICT Summer Internship Project
# AI-Driven Phishing Email Detection Using NLP
# Module: visualization.py — Charts, Plots & Visual Analytics
# =============================================================================

"""
Visualization Module
---------------------
Creates all visualizations specified in the IICT guidelines:

1. Dataset Distribution (bar chart of phishing vs. legitimate)
2. Word Cloud (separate clouds for phishing and legitimate emails)
3. Confusion Matrix (heatmaps for all 4 models)
4. Feature Importance (Random Forest top features)
5. Model Comparison Chart (grouped bar chart)

All plots are saved as high-resolution PNG files to results/figures/.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud


# -------------------------------------------------------------------------
# Set consistent plot styling
# -------------------------------------------------------------------------
def set_plot_style():
    """Configure matplotlib with professional styling."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'figure.dpi': 150,
        'font.size': 12,
        'font.family': 'sans-serif',
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.3,
    })

set_plot_style()


# -------------------------------------------------------------------------
# 1. Dataset Distribution Plot
# -------------------------------------------------------------------------
def plot_dataset_distribution(df, label_column="label", save_dir="results/figures"):
    """
    Create a bar chart showing the distribution of phishing vs. legitimate emails.

    Parameters:
        df (pd.DataFrame): Dataset with label column
        label_column (str): Name of the label column
        save_dir (str): Directory to save the plot
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Color palette
    colors = ['#2ecc71', '#e74c3c']  # Green for legitimate, Red for phishing
    label_counts = df[label_column].value_counts()

    # Bar chart
    ax1 = axes[0]
    bars = ax1.bar(label_counts.index, label_counts.values, color=colors,
                   edgecolor='white', linewidth=2, width=0.6)
    ax1.set_title('Dataset Distribution', fontsize=16, fontweight='bold', pad=15)
    ax1.set_xlabel('Email Type', fontsize=13)
    ax1.set_ylabel('Count', fontsize=13)

    # Add count labels on bars
    for bar, count in zip(bars, label_counts.values):
        ax1.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 10,
                 f'{count}', ha='center', va='bottom', fontsize=14, fontweight='bold')

    ax1.set_ylim(0, max(label_counts.values) * 1.15)
    ax1.grid(axis='y', alpha=0.3)

    # Pie chart
    ax2 = axes[1]
    wedges, texts, autotexts = ax2.pie(
        label_counts.values,
        labels=label_counts.index,
        colors=colors,
        autopct='%1.1f%%',
        startangle=90,
        explode=(0.05, 0.05),
        shadow=True,
        textprops={'fontsize': 13}
    )
    for autotext in autotexts:
        autotext.set_fontweight('bold')
        autotext.set_fontsize(14)
    ax2.set_title('Class Proportion', fontsize=16, fontweight='bold', pad=15)

    plt.suptitle('Phishing Email Dataset Overview', fontsize=18,
                 fontweight='bold', y=1.02)
    plt.tight_layout()

    save_path = os.path.join(save_dir, "dataset_distribution.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Dataset distribution plot saved: {save_path}")


# -------------------------------------------------------------------------
# 2. Word Cloud
# -------------------------------------------------------------------------
def plot_word_clouds(df, text_column="cleaned_text", label_column="label",
                     save_dir="results/figures"):
    """
    Generate word clouds for phishing and legitimate emails.

    Word clouds visually represent the most frequent words, with
    larger words appearing more frequently in the text.

    Parameters:
        df (pd.DataFrame): Dataset with cleaned text and labels
        text_column (str): Column containing preprocessed text
        label_column (str): Column containing labels
        save_dir (str): Directory to save the plot
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # Phishing word cloud
    phishing_text = ' '.join(df[df[label_column] == 'phishing'][text_column].dropna())
    wc_phishing = WordCloud(
        width=800, height=400,
        background_color='white',
        colormap='Reds',
        max_words=150,
        max_font_size=100,
        random_state=42,
        contour_color='#e74c3c',
        contour_width=2,
    ).generate(phishing_text if phishing_text.strip() else "phishing email")

    axes[0].imshow(wc_phishing, interpolation='bilinear')
    axes[0].set_title('🚨 Phishing Emails — Word Cloud', fontsize=16,
                      fontweight='bold', color='#e74c3c', pad=15)
    axes[0].axis('off')

    # Legitimate word cloud
    legit_text = ' '.join(df[df[label_column] == 'legitimate'][text_column].dropna())
    wc_legit = WordCloud(
        width=800, height=400,
        background_color='white',
        colormap='Greens',
        max_words=150,
        max_font_size=100,
        random_state=42,
        contour_color='#2ecc71',
        contour_width=2,
    ).generate(legit_text if legit_text.strip() else "legitimate email")

    axes[1].imshow(wc_legit, interpolation='bilinear')
    axes[1].set_title('✅ Legitimate Emails — Word Cloud', fontsize=16,
                      fontweight='bold', color='#2ecc71', pad=15)
    axes[1].axis('off')

    plt.suptitle('Word Frequency Analysis', fontsize=20,
                 fontweight='bold', y=1.02)
    plt.tight_layout()

    save_path = os.path.join(save_dir, "word_clouds.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Word cloud plot saved: {save_path}")


# -------------------------------------------------------------------------
# 3. Confusion Matrix Heatmaps
# -------------------------------------------------------------------------
def plot_confusion_matrices(all_results, label_names=None,
                            save_dir="results/figures"):
    """
    Plot confusion matrix heatmaps for all 4 models in a 2x2 grid.

    Parameters:
        all_results (dict): Results from evaluate_all_models()
        label_names (list): Class label names
        save_dir (str): Directory to save the plot
    """
    os.makedirs(save_dir, exist_ok=True)

    if label_names is None:
        label_names = ['Legitimate', 'Phishing']

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    colors_map = {
        'Logistic Regression': 'Blues',
        'Random Forest': 'Greens',
        'Naive Bayes': 'Oranges',
        'MLPClassifier': 'Purples',
    }

    for idx, (name, results) in enumerate(all_results.items()):
        if idx >= 4:
            break
        ax = axes[idx]
        cm = np.array(results['confusion_matrix'])
        cmap = colors_map.get(name, 'Blues')

        sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, ax=ax,
                    xticklabels=label_names, yticklabels=label_names,
                    cbar=True, linewidths=2, linecolor='white',
                    annot_kws={'size': 16, 'fontweight': 'bold'})

        ax.set_title(f'{name}', fontsize=14, fontweight='bold', pad=10)
        ax.set_xlabel('Predicted Label', fontsize=11)
        ax.set_ylabel('True Label', fontsize=11)

        # Add accuracy text
        accuracy = results['accuracy']
        ax.text(0.5, -0.15, f'Accuracy: {accuracy:.2%}',
                transform=ax.transAxes, ha='center', fontsize=11,
                fontweight='bold', color='#333')

    plt.suptitle('Confusion Matrices — All Models', fontsize=18,
                 fontweight='bold', y=1.02)
    plt.tight_layout()

    save_path = os.path.join(save_dir, "confusion_matrices.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Confusion matrices plot saved: {save_path}")


# -------------------------------------------------------------------------
# 4. Feature Importance (Random Forest)
# -------------------------------------------------------------------------
def plot_feature_importance(model, feature_names, top_n=20,
                            save_dir="results/figures"):
    """
    Plot the top N most important features from the Random Forest model.

    Feature importance shows which features contribute most to the
    model's classification decisions.

    Parameters:
        model: Trained Random Forest model
        feature_names (list): List of all feature names
        top_n (int): Number of top features to display
        save_dir (str): Directory to save the plot
    """
    os.makedirs(save_dir, exist_ok=True)

    # Get feature importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    top_features = [feature_names[i] if i < len(feature_names) else f"feature_{i}"
                    for i in indices]
    top_importances = importances[indices]

    # Create horizontal bar chart
    fig, ax = plt.subplots(figsize=(12, 8))

    # Color gradient based on importance
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_features)))

    bars = ax.barh(range(len(top_features)), top_importances, color=colors,
                   edgecolor='white', linewidth=1.5, height=0.7)

    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features, fontsize=10)
    ax.set_xlabel('Feature Importance Score', fontsize=13)
    ax.set_title(f'Top {top_n} Feature Importances (Random Forest)',
                 fontsize=16, fontweight='bold', pad=15)

    # Add value labels
    for bar, imp in zip(bars, top_importances):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2.,
                f'{imp:.4f}', ha='left', va='center', fontsize=9)

    ax.invert_yaxis()  # Highest importance at top
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "feature_importance.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Feature importance plot saved: {save_path}")


# -------------------------------------------------------------------------
# 5. Model Comparison Chart
# -------------------------------------------------------------------------
def plot_model_comparison(all_results, save_dir="results/figures"):
    """
    Create a grouped bar chart comparing all models across all metrics.

    Parameters:
        all_results (dict): Results from evaluate_all_models()
        save_dir (str): Directory to save the plot
    """
    os.makedirs(save_dir, exist_ok=True)

    model_names = list(all_results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

    # Extract metric values for each model
    values = {metric: [all_results[m][metric] for m in model_names]
              for metric in metrics}

    # Plot grouped bar chart
    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(model_names))
    width = 0.18
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, values[metric], width, label=label,
                      color=colors[i], edgecolor='white', linewidth=1.5)

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.005,
                    f'{height:.2f}', ha='center', va='bottom',
                    fontsize=8, fontweight='bold')

    ax.set_xlabel('Model', fontsize=14)
    ax.set_ylabel('Score', fontsize=14)
    ax.set_title('Model Performance Comparison', fontsize=18,
                 fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=11, fontweight='bold')
    ax.set_ylim(0, 1.12)
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.grid(axis='y', alpha=0.3)

    # Add subtle background shading
    ax.axhspan(0.9, 1.0, alpha=0.05, color='green')
    ax.axhspan(0.0, 0.5, alpha=0.05, color='red')

    plt.tight_layout()
    save_path = os.path.join(save_dir, "model_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Model comparison chart saved: {save_path}")


# -------------------------------------------------------------------------
# Generate All Visualizations
# -------------------------------------------------------------------------
def generate_all_visualizations(df, all_results, trained_models, feature_names,
                                save_dir="results/figures"):
    """
    Generate all 5 required visualizations in one call.

    Parameters:
        df (pd.DataFrame): Dataset with cleaned text and labels
        all_results (dict): Results from evaluate_all_models()
        trained_models (dict): Dictionary of trained models
        feature_names (list): List of feature names
        save_dir (str): Directory to save all plots
    """
    print("\n[+] Generating visualizations...")
    print("=" * 50)

    # 1. Dataset distribution
    plot_dataset_distribution(df, save_dir=save_dir)

    # 2. Word clouds
    plot_word_clouds(df, save_dir=save_dir)

    # 3. Confusion matrices
    plot_confusion_matrices(all_results, save_dir=save_dir)

    # 4. Feature importance (using Random Forest)
    if "Random Forest" in trained_models:
        plot_feature_importance(
            trained_models["Random Forest"],
            feature_names,
            save_dir=save_dir
        )

    # 5. Model comparison
    plot_model_comparison(all_results, save_dir=save_dir)

    print("\n" + "=" * 50)
    print(f"[OK] All visualizations saved to: {save_dir}")


# -------------------------------------------------------------------------
# Run this module directly
# -------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Visualization Module")
    print("IICT Summer Internship Project")
    print("=" * 60)
    print("\n[!] This module requires trained models and evaluation results.")
    print("    Run main.py to generate all visualizations.")
