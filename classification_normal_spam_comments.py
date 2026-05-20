# Klasifikasi Komentar Spam Promosi Judi Online dan Komentar Normal : Studi Kasus Channel Windah Basudara

"""
Modelling untuk klasifikasi teks di mana model harus mampu membedakan antara komentar organik (reaksi penonton) dengan komentar spam otomatis yang mempromosikan situs judi online pada video gameplay game 'Berhenti' oleh JoyKeratif.
"""

from youtube_comment_downloader import YoutubeCommentDownloader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import unicodedata
from sklearn.model_selection import KFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

import warnings
warnings.filterwarnings('ignore')

"""## Load Dataset

Load dataset dan tampilkan 5 data pertama pada tabel.
"""

df = pd.read_csv('/content/drive/MyDrive/Kuliah/Semester 6/Machine Learning/classification_windah/preprocessing_komentar_windah.csv')
df.head()

"""## Penemuan pada Dataset (EDA)"""

print("--- INFORMASI DATASET ---")
print(df.info())

print("\n--- PENGECEKAN DATA KOSONG ---")
print(df.isnull().sum())

plt.figure(figsize=(7, 7))
label_counts = df['label'].value_counts()
labels = ['Normal (0)', 'Spam (1)']

plt.pie(label_counts, labels=labels, autopct='%1.1f%%',
        startangle=90, colors=['#66b3ff','#ff9999'],
        explode=(0, 0.1), shadow=True)

plt.title('Proporsi Komentar: Normal vs Spam', fontsize=14, fontweight='bold')
plt.show()

df['char_length'] = df['text'].astype(str).apply(len)

plt.figure(figsize=(10, 5))
sns.histplot(data=df, x='char_length', hue='label', kde=True,
             element="step", palette='viridis', bins=50)

plt.title('Distribusi Panjang Karakter Komentar', fontsize=12, fontweight='bold')
plt.xlabel('Jumlah Karakter')
plt.ylabel('Frekuensi')
plt.xlim(0, 500)
plt.show()

print("\n--- CONTOH KOMENTAR SPAM SEBELUM PREPROCESSING ---")
print(df[df['label'] == 1]['text'].head())

"""## Preprocessing dan Cleaning Data"""

def preprocessing(text):
    # a. Normalisasi Unicode (Mengubah special font ke standar)
    text = unicodedata.normalize('NFKD', str(text)).encode('ascii', 'ignore').decode('ascii')

    # b. Case Folding
    text = text.lower()

    # c. Masking link
    text = re.sub(r'\S+\.(me|com|ly|link|site)\S*', ' penanda_link ', text)
    text = re.sub(r'[^a-z\s]', '', text)
    return text.strip()

print("Sedang memproses teks...")
df['clean_text'] = df['text'].apply(preprocessing)

df = df[df['clean_text'].str.strip() != ""].copy()
df = df.dropna(subset=['clean_text'])
print(f"Data setelah dibersihkan dari baris kosong: {len(df)} baris")

print("--- INFORMASI DATASET SETELAH PREPROCESSING ---")
print(df.info())

print("\n--- PENGECEKAN DATA KOSONG SETELAH PREPROCESSING---")
print(df.isnull().sum())

df.to_csv('hasil_preprocessing_windah.csv', index=False)
print("File hasil preprocessing disimpan sebagai 'hasil_preprocessing_windah.csv'\n")

print("\n--- CONTOH KOMENTAR SETELAH PREPROCESSING ---")
print(df[df['label'] == 1]['clean_text'].head())

"""## Penemuan pada Dataset setelah Preprocessing

1. WordCloud untuk perbandingan kata yang sering muncul pada kelas "Spam Judol" dan "Normal"
"""

from wordcloud import WordCloud
from collections import Counter

def buat_wordcloud(data, title, color):
    text = " ".join(str(comment) for comment in data)
    wc = WordCloud(width=800, height=400, background_color='white', colormap=color).generate(text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation='bilinear')
    plt.title(title, fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.show()

buat_wordcloud(df[df['label']==1]['clean_text'], 'Top Keywords: SPAM JUDOL', 'Reds')
buat_wordcloud(df[df['label']==0]['clean_text'], 'Top Keywords: NORMAL COMMENTS', 'Blues')

"""2. BarChart untuk menampilkan urutan 10 kata teratas yang paling sering muncul dalam komentar yang teridentifikasi sebagai spam"""

spam_words = " ".join(str(comment) for comment in df[df['label']==1]['clean_text']).lower().split()
common_spam = Counter(spam_words).most_common(10)
df_spam_top = pd.DataFrame(common_spam, columns=['Kata', 'Frekuensi'])

plt.figure(figsize=(10, 6))
sns.barplot(x='Frekuensi', y='Kata', data=df_spam_top, palette='Reds_r')
plt.title('10 Kata Paling Sering Muncul di Komentar Spam', fontsize=14)
plt.show()

"""## Training Model

Pada tahap ini, dilakukan pengujian terhadap tiga algoritma klasifikasi, yaitu Naive Bayes, Linear SVM, dan Random Forest. Untuk memastikan hasil evaluasi yang objektif, digunakan metode 5-Fold Cross Validation.
"""

kf = KFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Naive Bayes": Pipeline([
        ('tfidf', TfidfVectorizer(max_features=2000, ngram_range=(1,3))),
        ('model', MultinomialNB())
    ]),

    "Linear SVM": Pipeline([
        ('tfidf', TfidfVectorizer(max_features=2000, ngram_range=(1,3))),
        ('model', LinearSVC(class_weight='balanced', random_state=42))
    ]),

    "Random Forest": Pipeline([
        ('tfidf', TfidfVectorizer(max_features=2000, ngram_range=(1,3))),
        ('model', RandomForestClassifier(n_estimators=100, class_weight='balanced'))
    ])
}

trained_models = {}

for name, model in models.items():
    model.fit(df['clean_text'], df['label'])
    trained_models[name] = model
    print(f"Model {name} berhasil dilatih!")

"""## Evaluasi Model dengan Precision, Recall, dan F1-Score"""

print("\n--- HASIL EVALUASI (PRECISION, RECALL, F1-SCORE) ---")

results = {}

for name, model in models.items():
    scores = cross_validate(
        model,
        df['clean_text'],
        df['label'],
        cv=kf,
        scoring=['precision', 'recall', 'f1']
    )

    p_mean = scores['test_precision'].mean()
    r_mean = scores['test_recall'].mean()
    f1_mean = scores['test_f1'].mean()

    results[name] = f1_mean

    print(f"{name}:")
    print(f"  Precision : {p_mean:.4f}")
    print(f"  Recall    : {r_mean:.4f}")
    print(f"  F1-Score  : {f1_mean:.4f}\n")

    y_pred = cross_val_predict(
        model,
        df['clean_text'],
        df['label'],
        cv=kf
    )

    cm = confusion_matrix(df['label'], y_pred)

    print(f"  Confusion Matrix {name}:")
    print(cm)
    print("\n")

"""Visualisasi Feature Importance  pada model Linear SVM berdasarkan hasil dari feature extraction dengan TF-IDF."""

best_model = trained_models["Linear SVM"]
best_model.fit(df['clean_text'], df['label'])

tfidf = best_model.named_steps['tfidf']
model = best_model.named_steps['model']

coef = model.coef_.flatten()
feature_names = tfidf.get_feature_names_out()

top_indices = np.argsort(coef)
top_normal = top_indices[:10]
top_spam = top_indices[-10:]
interesting_indices = np.concatenate([top_normal, top_spam])

plt.figure(figsize=(12, 8))
colors = ['#3498db'] * 10 + ['#e74c3c'] * 10

plt.barh(range(20), coef[interesting_indices], color=colors)
plt.yticks(range(20), [feature_names[i] for i in interesting_indices])

plt.title("Analisis Fitur: Kata Pembeda Normal vs Spam (Linear SVM)", fontsize=14)
plt.xlabel("Bobot Koefisien (Semakin besar positif = Semakin Spam)")
plt.grid(axis='x', linestyle='--', alpha=0.6)
plt.show()

"""## Klasifikasi Komentar dari File CSV Baru"""

def classify_comment(text):
    text = preprocessing(text)
    return best_model.predict([text])[0]

try:
    new_df = pd.read_csv('/content/drive/MyDrive/Kuliah/Semester 6/Machine Learning/classification_windah/komentar_windah_raw17rb.csv')
    text_column_name = 'text'

    if text_column_name not in new_df.columns:
        print(f"Error: Kolom '{text_column_name}' tidak ditemukan di CSV. Mohon periksa nama kolom.")
    else:
        new_df['predicted_label'] = new_df[text_column_name].apply(classify_comment)

        print("Hasil Klasifikasi Komentar dari CSV:")
        display(new_df.head())
except FileNotFoundError:
    print("Error: File CSV tidak ditemukan. Mohon periksa jalur file.")
except Exception as e:
    print(f"Terjadi kesalahan: {e}")

output_csv_path = 'komentar_windah_classified.csv'
new_df.to_csv(output_csv_path, index=False)
print(f"Hasil klasifikasi telah disimpan ke '{output_csv_path}'")

"""## Perbandingan Hasil Evaluasi Tiap Model"""

sns.set_theme(style="whitegrid")
metrics_data = []
for name, model in models.items():
    scores = cross_validate(
        model,
        df['clean_text'],
        df['label'],
        cv=kf,
        scoring=['precision', 'recall', 'f1']
    )
    metrics_data.append({'Model': name, 'Metric': 'Precision', 'Score': scores['test_precision'].mean()})
    metrics_data.append({'Model': name, 'Metric': 'Recall', 'Score': scores['test_recall'].mean()})
    metrics_data.append({'Model': name, 'Metric': 'F1-Score', 'Score': scores['test_f1'].mean()})

df_metrics = pd.DataFrame(metrics_data)

plt.figure(figsize=(10, 5))
ax = sns.barplot(x='Metric', y='Score', hue='Model', data=df_metrics, palette='magma')
plt.title('Perbandingan Performa Model: Naive Bayes, Linear SVM, dan Random Forest', fontsize=14, fontweight='bold')
plt.ylim(0, 1.1)
plt.ylabel('Score (0-1)')

for p in ax.patches:
    ax.annotate(format(p.get_height(), '.4f'),
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha = 'center', va = 'center',
                xytext = (0, 9),
                textcoords = 'offset points',
                fontsize=10, fontweight='bold')
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(10, 5))

for i, (name, model) in enumerate(models.items()):
    y_pred = cross_val_predict(model, df['clean_text'],
        df['label'], cv=kf)
    cm = confusion_matrix(df['label'], y_pred)

    sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], cmap='Blues', cbar=False)
    axes[i].set_title(f'Confusion Matrix: {name}', fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Prediksi')
    axes[i].set_ylabel('Aktual')
    axes[i].set_xticklabels(['Normal (0)', 'Spam (1)'])
    axes[i].set_yticklabels(['Normal (0)', 'Spam (1)'])

plt.tight_layout()
plt.show()