import matplotlib.pyplot as plt

from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

from pathlib import Path
import time
import joblib
import pandas as pd
import numpy as np

from text_preprocessing import preprocess_text

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# =====================================
# 1. PENGATURAN FOLDER
# =====================================

ROOT_DIR = Path(__file__).resolve().parent

DATA_PATH = ROOT_DIR / "data" / "DataCapcut_3kelas.csv"
MODEL_DIR = ROOT_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# =====================================
# 2. MEMBACA DATASET
# =====================================

print("Membaca dataset...")

df = pd.read_csv(DATA_PATH)

df["content"] = df["content"].fillna("").astype(str)
df["sentiment_label"] = (
    df["sentiment_label"].fillna("").astype(str).str.strip()
)

df = df[
    (df["content"].str.strip() != "") &
    (df["sentiment_label"] != "")
].copy()

print("Jumlah data:", len(df))

print("\nDistribusi sentimen:")
print(df["sentiment_label"].value_counts())


# =====================================
# 3. MEMBAGI DATA SEBELUM PREPROCESSING
# =====================================

X = df["content"]
y = df["sentiment_label"]

# 70% training, 30% data sementara
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# 15% validation, 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nPembagian Dataset:")
print("Training  :", len(X_train))
print("Validation:", len(X_val))
print("Testing   :", len(X_test))

# =====================================
# 4. PREPROCESSING TEKS
# =====================================

print("\nMelakukan preprocessing...")

X_train_clean = X_train.apply(preprocess_text)
X_val_clean = X_val.apply(preprocess_text)
X_test_clean = X_test.apply(preprocess_text)

# Menghapus teks kosong hasil preprocessing
train_mask = X_train_clean.str.strip() != ""

X_train_clean = X_train_clean[train_mask]
y_train = y_train.loc[train_mask]

val_mask = X_val_clean.str.strip() != ""

X_val_clean = X_val_clean[val_mask]
y_val = y_val.loc[val_mask]

test_mask = X_test_clean.str.strip() != ""

X_test_clean = X_test_clean[test_mask]
y_test = y_test.loc[test_mask]

print("\nJumlah data setelah preprocessing:")
print("Training  :", len(X_train_clean))
print("Validation:", len(X_val_clean))
print("Testing   :", len(X_test_clean))

# =====================================
# 5. TF-IDF
# =====================================

print("\nMengubah teks menjadi TF-IDF...")

tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

# TF-IDF hanya belajar dari data training
X_train_tfidf = tfidf.fit_transform(X_train_clean)

# Validation dan testing hanya menggunakan transform
X_val_tfidf = tfidf.transform(X_val_clean)
X_test_tfidf = tfidf.transform(X_test_clean)

joblib.dump(tfidf, MODEL_DIR / "tfidf_all.pkl")

# =====================================
# 6. MENYIMPAN DATA VALIDATION DAN TESTING
# =====================================

val_data = pd.DataFrame({
    "content": X_val.loc[X_val_clean.index],
    "sentiment_label": y_val
})

test_data = pd.DataFrame({
    "content": X_test.loc[X_test_clean.index],
    "sentiment_label": y_test
})

val_data.to_csv(
    MODEL_DIR / "validation_data.csv",
    index=False
)

test_data.to_csv(
    MODEL_DIR / "test_data.csv",
    index=False
)

# =====================================
# 5. TF-IDF
# =====================================

print("\nMengubah teks menjadi TF-IDF...")

tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

# TF-IDF hanya belajar dari data training
X_train_tfidf = tfidf.fit_transform(X_train_clean)

# Data validation dan testing hanya ditransformasi
X_val_tfidf = tfidf.transform(X_val_clean)
X_test_tfidf = tfidf.transform(X_test_clean)

# Simpan TF-IDF
joblib.dump(
    tfidf,
    MODEL_DIR / "tfidf_all.pkl"
)

print("TF-IDF berhasil dibuat!")
print("Jumlah data training:", X_train_tfidf.shape)
print("Jumlah data validation:", X_val_tfidf.shape)
print("Jumlah data testing:", X_test_tfidf.shape)

# =====================================
# 6. MENYIMPAN DATA TESTING
# =====================================

test_data = pd.DataFrame({
    "content": X_test.loc[X_test_clean.index],
    "sentiment_label": y_test.loc[X_test_clean.index],
    "clean_text": X_test_clean
})

test_data.to_csv(
    MODEL_DIR / "test_data.csv",
    index=False
)

# =====================================
# 7. MENENTUKAN EMPAT MODEL
# =====================================

models = {
    "Naive Bayes": MultinomialNB(),

    "SVM": SVC(
        kernel="linear",
        probability=True,
        random_state=42
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
}


# =====================================
# 8. TRAINING DAN EVALUASI
# =====================================

results = []

for name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)

    # Training model
    start_training = time.time()

    model.fit(X_train_tfidf, y_train)

    training_time = time.time() - start_training

    # Prediksi menggunakan data validation
    start_inference = time.time()

    predictions = model.predict(X_val_tfidf)

    inference_time = time.time() - start_inference

    # Evaluasi
    accuracy = accuracy_score(y_val, predictions)

    precision_macro = precision_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_val,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision Macro:", round(precision_macro * 100, 2), "%")
    print("Recall Macro:", round(recall_macro * 100, 2), "%")
    print("F1 Macro:", round(f1_macro * 100, 2), "%")
    print("F1 Weighted:", round(f1_weighted * 100, 2), "%")

    print("Training Time:", round(training_time, 2), "detik")
    print("Inference Time:", round(inference_time, 4), "detik")

    print("\nClassification Report:")

    print(classification_report(
        y_val,
        predictions,
        zero_division=0
    ))

    # Simpan model
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        MODEL_DIR / f"{filename}.pkl"
    )

    # Simpan hasil evaluasi
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision_Macro": precision_macro,
        "Recall_Macro": recall_macro,
        "F1_Macro": f1_macro,
        "F1_Weighted": f1_weighted,
        "Training_Time": training_time,
        "Inference_Time": inference_time
    })

# =====================================
# 9. MENYIMPAN HASIL PERBANDINGAN
# =====================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

results_df.to_csv(
    MODEL_DIR / "hasil_perbandingan.csv",
    index=False
)

print("\n" + "=" * 60)
print("HASIL PERBANDINGAN EMPAT MODEL")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nSemua model berhasil dilatih dan disimpan!")


# =====================================
# 10. EVALUASI AKHIR DATA TESTING
# =====================================

print("\n" + "=" * 60)
print("EVALUASI AKHIR MENGGUNAKAN DATA TESTING")
print("=" * 60)

# Pastikan label sesuai dengan indeks data testing
y_test_final = y_test.loc[X_test_clean.index]

test_results = []

for name, model in models.items():

    print("\n" + "=" * 50)
    print("Evaluasi Testing:", name)

    # Prediksi data testing
    predictions_test = model.predict(X_test_tfidf)

    # Menghitung metrik evaluasi
    accuracy = accuracy_score(y_test_final, predictions_test)

    precision_macro = precision_score(
        y_test_final, predictions_test,
        average="macro", zero_division=0
    )

    recall_macro = recall_score(
        y_test_final, predictions_test,
        average="macro", zero_division=0
    )

    f1_macro = f1_score(
        y_test_final, predictions_test,
        average="macro", zero_division=0
    )

    f1_weighted = f1_score(
        y_test_final, predictions_test,
        average="weighted", zero_division=0
    )

    # Menghitung ROC-AUC
    probabilities = model.predict_proba(X_test_tfidf)

    roc_auc = roc_auc_score(
        y_test_final,
        probabilities,
        labels=model.classes_,
        multi_class="ovr",
        average="macro"
    )

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision Macro:", round(precision_macro * 100, 2), "%")
    print("Recall Macro:", round(recall_macro * 100, 2), "%")
    print("F1 Macro:", round(f1_macro * 100, 2), "%")
    print("F1 Weighted:", round(f1_weighted * 100, 2), "%")
    print("ROC-AUC:", round(roc_auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test_final,
        predictions_test,
        zero_division=0
    ))

    # Simpan confusion matrix
    cm = confusion_matrix(
        y_test_final,
        predictions_test,
        labels=model.classes_
    )

    cm_df = pd.DataFrame(
        cm,
        index=model.classes_,
        columns=model.classes_
    )

    filename = name.lower().replace(" ", "_")

    cm_df.to_csv(
        MODEL_DIR / f"confusion_matrix_{filename}.csv"
    )

    # Simpan hasil evaluasi testing
    test_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision_Macro": precision_macro,
        "Recall_Macro": recall_macro,
        "F1_Macro": f1_macro,
        "F1_Weighted": f1_weighted,
        "ROC_AUC": roc_auc
    })


# =====================================
# 11. MENYIMPAN HASIL TESTING
# =====================================

test_results_df = pd.DataFrame(test_results)

test_results_df = test_results_df.sort_values(
    by="F1_Macro",
    ascending=False
)

test_results_df.to_csv(
    MODEL_DIR / "hasil_evaluasi_testing.csv",
    index=False
)

print("\n" + "=" * 60)
print("HASIL AKHIR EVALUASI DATA TESTING")
print("=" * 60)

print(test_results_df.to_string(index=False))

print("\nEvaluasi akhir berhasil disimpan!")


# =====================================
# 12. VISUALISASI CONFUSION MATRIX
# =====================================

print("\nMembuat visualisasi Confusion Matrix...")

PLOT_DIR = MODEL_DIR / "visualisasi"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

for name, model in models.items():

    predictions_test = model.predict(X_test_tfidf)

    cm = confusion_matrix(
        y_test_final,
        predictions_test,
        labels=model.classes_
    )

    plt.figure(figsize=(7, 5))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.colorbar()

    tick_marks = range(len(model.classes_))

    plt.xticks(
        tick_marks,
        model.classes_,
        rotation=30
    )

    plt.yticks(
        tick_marks,
        model.classes_
    )

    # Menampilkan angka pada setiap kotak
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    plt.xlabel("Prediksi")
    plt.ylabel("Label Aktual")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        PLOT_DIR / f"confusion_matrix_{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

print("Semua Confusion Matrix berhasil dibuat!")

# =====================================
# 13. VISUALISASI ROC CURVE
# =====================================

print("\nMembuat ROC Curve...")

plt.figure(figsize=(9, 7))

for name, model in models.items():

    probabilities = model.predict_proba(X_test_tfidf)

    # Mengubah label menjadi format biner
    y_test_bin = label_binarize(
        y_test_final,
        classes=model.classes_
    )

    # Menghitung ROC setiap kelas
    fpr = {}
    tpr = {}

    for i in range(len(model.classes_)):

        fpr[i], tpr[i], _ = roc_curve(
            y_test_bin[:, i],
            probabilities[:, i]
        )

    # Menghitung macro-average ROC
    all_fpr = np.unique(
        np.concatenate([
            fpr[i] for i in range(len(model.classes_))
        ])
    )

    mean_tpr = np.zeros_like(all_fpr)

    for i in range(len(model.classes_)):
        mean_tpr += np.interp(
            all_fpr,
            fpr[i],
            tpr[i]
        )

    mean_tpr /= len(model.classes_)

    macro_auc = auc(all_fpr, mean_tpr)

    plt.plot(
        all_fpr,
        mean_tpr,
        label=f"{name} (AUC = {macro_auc:.3f})"
    )

# Garis diagonal sebagai pembanding
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve - Perbandingan Empat Model")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "roc_curve_perbandingan.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("ROC Curve berhasil dibuat!")
print("\nSemua visualisasi berhasil disimpan!")