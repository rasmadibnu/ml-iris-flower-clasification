"""
=============================================================================
TUGAS BESAR ARTIFICIAL INTELLIGENCE
Klasifikasi Bunga Iris Menggunakan Machine Learning
=============================================================================

Author: Rasmad Ibnu
Date: Februari 2026

Deskripsi:
    Program ini melakukan klasifikasi spesies bunga Iris menggunakan
    beberapa algoritma machine learning:
    - Random Forest
    - Support Vector Machine (SVM)
    - K-Nearest Neighbors (KNN)
    - Decision Tree

Dataset:
    Iris Dataset - 150 sampel, 4 fitur, 3 kelas
    Fitur: sepal_length, sepal_width, petal_length, petal_width
    Target: setosa, versicolor, virginica
=============================================================================
"""

# =============================================================================
# IMPORT LIBRARIES
# =============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    classification_report, 
    confusion_matrix
)
import warnings
import os

warnings.filterwarnings('ignore')

# Set style untuk visualisasi
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# =============================================================================
# KONFIGURASI
# =============================================================================
DATASET_PATH = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'iris_dataset.csv')
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '..', 'output')
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Pastikan folder output ada
os.makedirs(OUTPUT_PATH, exist_ok=True)

# =============================================================================
# FUNGSI HELPER
# =============================================================================
def print_section(title):
    """Print section header"""
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)

def save_figure(fig, filename):
    """Simpan figure ke folder output"""
    filepath = os.path.join(OUTPUT_PATH, filename)
    fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"   📊 Saved: {filepath}")

# =============================================================================
# 1. LOAD DATASET
# =============================================================================
print_section("1. LOAD DATASET")

df = pd.read_csv(DATASET_PATH)
print(f"\n✅ Dataset berhasil dimuat dari: {DATASET_PATH}")
print(f"   Jumlah sampel: {len(df)}")
print(f"   Jumlah fitur: {len(df.columns) - 1}")

# =============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
print_section("2. EXPLORATORY DATA ANALYSIS (EDA)")

# 2.1 Info Dataset
print("\n📋 Info Dataset:")
print("-" * 40)
print(df.info())

print("\n📊 Statistik Deskriptif:")
print("-" * 40)
print(df.describe().round(2))

print("\n🎯 Distribusi Kelas Target:")
print("-" * 40)
print(df['species'].value_counts())

# 2.2 Cek Missing Values
print("\n❓ Missing Values:")
print("-" * 40)
print(df.isnull().sum())

# 2.3 Visualisasi Distribusi Fitur
print("\n📈 Membuat visualisasi...")

# Histogram distribusi fitur
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Distribusi Fitur Dataset Iris', fontsize=16, fontweight='bold')

features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']

for idx, (ax, feature, color) in enumerate(zip(axes.flatten(), features, colors)):
    for species in df['species'].unique():
        subset = df[df['species'] == species][feature]
        ax.hist(subset, alpha=0.6, label=species, bins=15)
    ax.set_xlabel(feature.replace('_', ' ').title(), fontsize=11)
    ax.set_ylabel('Frekuensi', fontsize=11)
    ax.legend()
    ax.set_title(f'Distribusi {feature.replace("_", " ").title()}', fontsize=12)

plt.tight_layout()
save_figure(fig, '01_distribusi_fitur.png')
plt.close()

# Boxplot
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Boxplot Fitur per Spesies', fontsize=16, fontweight='bold')

for idx, (ax, feature) in enumerate(zip(axes.flatten(), features)):
    sns.boxplot(data=df, x='species', y=feature, ax=ax, palette='Set2')
    ax.set_xlabel('Spesies', fontsize=11)
    ax.set_ylabel(feature.replace('_', ' ').title(), fontsize=11)
    ax.set_title(f'{feature.replace("_", " ").title()} per Spesies', fontsize=12)

plt.tight_layout()
save_figure(fig, '02_boxplot_fitur.png')
plt.close()

# Pairplot / Scatter Matrix
print("   🔄 Membuat pairplot (mungkin membutuhkan waktu)...")
pairplot = sns.pairplot(df, hue='species', palette='Set1', diag_kind='kde', 
                        height=2.5, markers=['o', 's', 'D'])
pairplot.fig.suptitle('Pairplot: Hubungan Antar Fitur', y=1.02, fontsize=16, fontweight='bold')
save_figure(pairplot.fig, '03_pairplot.png')
plt.close()

# Correlation Heatmap
fig, ax = plt.subplots(figsize=(8, 6))
corr_matrix = df[features].corr()
sns.heatmap(corr_matrix, annot=True, cmap='RdYlBu_r', center=0, 
            fmt='.2f', ax=ax, square=True, linewidths=0.5)
ax.set_title('Correlation Heatmap Antar Fitur', fontsize=14, fontweight='bold')
plt.tight_layout()
save_figure(fig, '04_correlation_heatmap.png')
plt.close()

print("\n✅ Semua visualisasi EDA berhasil dibuat!")

# =============================================================================
# 3. PREPROCESSING DATA
# =============================================================================
print_section("3. PREPROCESSING DATA")

# Pisahkan fitur dan target
X = df[features]
y = df['species']

# Encode label target
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"\n🏷️  Label Encoding:")
for idx, label in enumerate(le.classes_):
    print(f"   {label} → {idx}")

# Split data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded
)

print(f"\n📂 Pembagian Data:")
print(f"   Training set: {len(X_train)} sampel ({(1-TEST_SIZE)*100:.0f}%)")
print(f"   Testing set: {len(X_test)} sampel ({TEST_SIZE*100:.0f}%)")

# Standardisasi fitur
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n⚖️  Standardisasi fitur selesai!")
print(f"   Mean (setelah scaling): {X_train_scaled.mean(axis=0).round(2)}")
print(f"   Std (setelah scaling): {X_train_scaled.std(axis=0).round(2)}")

# =============================================================================
# 4. MODEL TRAINING
# =============================================================================
print_section("4. MODEL TRAINING")

# Definisikan model
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    'SVM (RBF Kernel)': SVC(kernel='rbf', C=1.0, random_state=RANDOM_STATE),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)
}

# Training dan evaluasi
results = {}

for name, model in models.items():
    print(f"\n🔄 Training {name}...")
    
    # Training
    model.fit(X_train_scaled, y_train)
    
    # Prediksi
    y_pred = model.predict(X_test_scaled)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    
    # Hitung metrik
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    results[name] = {
        'model': model,
        'y_pred': y_pred,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }
    
    print(f"   ✅ {name} - Accuracy: {accuracy*100:.2f}%")

# =============================================================================
# 5. EVALUASI MODEL
# =============================================================================
print_section("5. EVALUASI MODEL")

# 5.1 Tabel Perbandingan
print("\n📊 Perbandingan Performa Model:")
print("-" * 80)
print(f"{'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
print("-" * 80)

for name, res in results.items():
    print(f"{name:<25} {res['accuracy']*100:>8.2f}%   {res['precision']*100:>8.2f}%   "
          f"{res['recall']*100:>8.2f}%   {res['f1_score']*100:>8.2f}%")

print("-" * 80)

# 5.2 Cross-Validation Results
print("\n📈 Hasil Cross-Validation (5-Fold):")
print("-" * 60)
print(f"{'Model':<25} {'Mean Accuracy':<15} {'Std Dev':<15}")
print("-" * 60)

for name, res in results.items():
    print(f"{name:<25} {res['cv_mean']*100:>10.2f}%     ±{res['cv_std']*100:.2f}%")

print("-" * 60)

# 5.3 Classification Report untuk model terbaik
best_model_name = max(results, key=lambda x: results[x]['accuracy'])
best_result = results[best_model_name]

print(f"\n🏆 Model Terbaik: {best_model_name}")
print(f"   Accuracy: {best_result['accuracy']*100:.2f}%")
print(f"\n📋 Classification Report - {best_model_name}:")
print("-" * 60)
print(classification_report(y_test, best_result['y_pred'], 
                           target_names=le.classes_))

# 5.4 Confusion Matrix untuk semua model
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('Confusion Matrix - Semua Model', fontsize=16, fontweight='bold')

for idx, (name, res) in enumerate(results.items()):
    ax = axes.flatten()[idx]
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=le.classes_, yticklabels=le.classes_)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('Actual', fontsize=11)
    ax.set_title(f'{name}\nAccuracy: {res["accuracy"]*100:.2f}%', fontsize=12)

plt.tight_layout()
save_figure(fig, '05_confusion_matrix.png')
plt.close()

# 5.5 Bar Chart Perbandingan
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(models))
width = 0.2

metrics = ['accuracy', 'precision', 'recall', 'f1_score']
colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

for i, (metric, color, label) in enumerate(zip(metrics, colors, labels)):
    values = [results[name][metric] * 100 for name in models.keys()]
    ax.bar(x + i * width, values, width, label=label, color=color, alpha=0.8)

ax.set_xlabel('Model', fontsize=12)
ax.set_ylabel('Score (%)', fontsize=12)
ax.set_title('Perbandingan Performa Model', fontsize=14, fontweight='bold')
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(models.keys(), rotation=15, ha='right')
ax.legend(loc='lower right')
ax.set_ylim(80, 105)
ax.axhline(y=100, color='gray', linestyle='--', alpha=0.3)

for i, model_name in enumerate(models.keys()):
    acc = results[model_name]['accuracy'] * 100
    ax.annotate(f'{acc:.1f}%', xy=(i + width * 0.5, acc + 1), 
                ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
save_figure(fig, '06_perbandingan_model.png')
plt.close()

# 5.6 Feature Importance (Random Forest)
rf_model = results['Random Forest']['model']
feature_importance = pd.DataFrame({
    'feature': features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(feature_importance['feature'], feature_importance['importance'], 
               color=['#3498db', '#2ecc71', '#e74c3c', '#9b59b6'])
ax.set_xlabel('Importance Score', fontsize=12)
ax.set_ylabel('Feature', fontsize=12)
ax.set_title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold')

for bar, val in zip(bars, feature_importance['importance']):
    ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, 
            f'{val:.3f}', va='center', fontsize=11)

plt.tight_layout()
save_figure(fig, '07_feature_importance.png')
plt.close()

# =============================================================================
# 6. RINGKASAN
# =============================================================================
print_section("6. RINGKASAN")

print("""
╔══════════════════════════════════════════════════════════════════════╗
║                    RINGKASAN HASIL KLASIFIKASI                       ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  Dataset: Iris Dataset                                               ║
║  - Jumlah Sampel: 150                                                ║
║  - Jumlah Fitur: 4                                                   ║
║  - Jumlah Kelas: 3 (setosa, versicolor, virginica)                   ║
║                                                                      ║
║  Pembagian Data:                                                     ║
║  - Training: 80% (120 sampel)                                        ║
║  - Testing: 20% (30 sampel)                                          ║
║                                                                      ║
╠══════════════════════════════════════════════════════════════════════╣
║  HASIL EVALUASI MODEL:                                               ║
╠══════════════════════════════════════════════════════════════════════╣""")

for name, res in results.items():
    status = "🏆" if name == best_model_name else "  "
    print(f"║  {status} {name:<22} Accuracy: {res['accuracy']*100:>6.2f}%              ║")

print("""╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║""")
print(f"║  🏆 Model Terbaik: {best_model_name:<48}║")
print(f"║     dengan Accuracy: {best_result['accuracy']*100:.2f}%{'':<42}║")
print("""║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
""")

print("\n📁 Output files tersimpan di folder:", OUTPUT_PATH)
print("\n✅ Program selesai dijalankan!")
