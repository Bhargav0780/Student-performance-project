import pandas as pd
import sqlite3
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Set style and figure size
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 6)

# ==== Set file paths ====
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "StudentsPerformance.csv"
DB_PATH = BASE_DIR / "student_performance.db"
CLEAN_CSV_PATH = BASE_DIR / "cleaned_student_data.csv"
VIS_DIR = BASE_DIR / "visuals"
VIS_DIR.mkdir(exist_ok=True)

# ==== Step 1: Load dataset ====
df = pd.read_csv(DATA_PATH)
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

# ==== Step 2: Add attendance & study_hours if missing ====
if 'attendance' not in df.columns:
    rng = np.random.default_rng(seed=42)
    df['attendance'] = np.clip(80 + rng.normal(0, 10, len(df)), 50, 100).round(1)

if 'study_hours' not in df.columns:
    rng = np.random.default_rng(seed=24)
    df['study_hours'] = np.clip(rng.normal(2.5, 1.0, len(df)), 0.5, 6).round(2)

# ==== Step 3: Compute average score ====
score_cols = ['math_score', 'reading_score', 'writing_score']
missing = [c for c in score_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df['average_score'] = df[score_cols].mean(axis=1).round(2)

# ==== Step 4: Save to SQLite database ====
with sqlite3.connect(DB_PATH) as conn:
    df.to_sql('student_performance', conn, if_exists='replace', index_label='student_id')

print(f"✅ Database created at: {DB_PATH}")

# ==== Step 5: Export cleaned CSV ====
df.to_csv(CLEAN_CSV_PATH, index=False)
print(f"✅ Cleaned CSV saved at: {CLEAN_CSV_PATH}")

# ==== Step 6: Create visualizations ====

# 1️⃣ Study Hours vs Average Score
plt.figure()
sns.scatterplot(data=df, x='study_hours', y='average_score', hue='gender', palette='coolwarm', alpha=0.8)
plt.title("Study Hours vs Average Score")
plt.tight_layout()
plt.savefig(VIS_DIR / "study_vs_score.png", dpi=300)
plt.close()

# 2️⃣ Attendance vs Average Score
plt.figure()
sns.regplot(data=df, x='attendance', y='average_score', scatter_kws={'alpha': 0.6})
plt.title("Attendance vs Average Score")
plt.tight_layout()
plt.savefig(VIS_DIR / "attendance_vs_score.png", dpi=300)
plt.close()

# 3️⃣ Top 10 Students by Average Score
top10 = df.nlargest(10, 'average_score')
plt.figure(figsize=(8, 6))
sns.barplot(data=top10, x='average_score', y=top10.index, palette="viridis")
plt.title("Top 10 Students by Average Score")
plt.xlabel("Average Score")
plt.ylabel("Student Index")
plt.tight_layout()
plt.savefig(VIS_DIR / "top10_students.png", dpi=300)
plt.close()

print("✅ Visuals created inside the 'visuals/' folder.")
