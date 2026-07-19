import pandas as pd
import numpy as np
import re
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import os

# --- Step 1: Load your courses CSV ---
df = pd.read_csv("courses.csv")
df.columns = [c.strip().lower() for c in df.columns]

# --- Step 2: Extract numeric duration ---
def extract_hours(text):
    match = re.search(r'(\d+)', str(text))
    return int(match.group(1)) if match else np.nan

df['duration_hours'] = df['duration'].apply(extract_hours)
df.dropna(subset=['duration_hours'], inplace=True)

# --- Step 3: Normalize skill levels ---
def map_skill(s):
    s = str(s).lower()
    if 'beginner' in s: return 'beginner'
    if 'intermediate' in s: return 'intermediate'
    if 'advanced' in s: return 'advanced'
    return 'intermediate'

df['skill_label'] = df['skill level'].apply(map_skill)

# --- Step 4: Create synthetic training data for ML ---
rows = []
for _, row in df.iterrows():
    dur = row['duration_hours']
    skill = row['skill_label']
    for h in range(1, 6):  # 1 to 5 hours/day
        adj = {'beginner': 1.2, 'intermediate': 1.0, 'advanced': 0.8}[skill]
        days = max(1, int(round((dur / h) * adj + np.random.normal(0, 1))))
        rows.append({
            'duration_hours': dur,
            'skill_label': skill,
            'hours_per_day': h,
            'days_to_complete': days
        })

train_df = pd.DataFrame(rows)

# --- Step 5: Encode skill levels ---
encoder = LabelEncoder()
train_df['skill_encoded'] = encoder.fit_transform(train_df['skill_label'])

# --- Step 6: Train Linear Regression model ---
X = train_df[['duration_hours', 'skill_encoded', 'hours_per_day']]
y = train_df['days_to_complete']
model = LinearRegression()
model.fit(X, y)

# --- Step 7: Save model and encoder ---
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/course_model.pkl')
joblib.dump(encoder, 'models/skill_encoder.pkl')
print("✅ Model and encoder saved in 'models/' folder.")

# --- Step 8: Create a training graph for 2 hours/day ---
courses = df['course name'].tolist()
pred_days = []
for _, row in df.iterrows():
    skill_enc = encoder.transform([row['skill_label']])[0]
    pred = model.predict([[row['duration_hours'], skill_enc, 2]])[0]
    pred_days.append(pred)

plt.figure(figsize=(12,6))
plt.bar(courses, pred_days)
plt.xticks(rotation=90, fontsize=8)
plt.ylabel("Predicted Days to Complete (2 hrs/day)")
plt.title("Predicted Completion Days for Each Course")
plt.tight_layout()
os.makedirs('static', exist_ok=True)
plt.savefig('static/training_graph.png')
plt.show()
print("✅ Training graph saved to 'static/training_graph.png'")
