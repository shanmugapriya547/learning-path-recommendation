from flask import Flask, render_template, request
import pandas as pd
import webbrowser
import re
import os
import joblib
import matplotlib.pyplot as plt

app = Flask(__name__)

# -------------------------------
# Load CSV
# -------------------------------
df = pd.read_csv("courses.csv")
df.columns = [col.strip().lower() for col in df.columns]

# Make all string columns lowercase
for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].str.lower()

# -------------------------------
# Load ML model and encoder
# -------------------------------
model, encoder = None, None
if os.path.exists('models/course_model.pkl') and os.path.exists('models/skill_encoder.pkl'):
    model = joblib.load('models/course_model.pkl')
    encoder = joblib.load('models/skill_encoder.pkl')
    print("✅ ML model loaded successfully.")

# -------------------------------
# ML prediction function
# -------------------------------
def predict_days(duration_text, skill_text, hours_per_day):
    try:
        duration_hours = int(duration_text.split()[0])
    except:
        return "Unknown"

    if not model or not encoder:
        return round(duration_hours / hours_per_day) if hours_per_day > 0 else 0

    skill_label = skill_text.lower()
    if 'beginner' in skill_label:
        skill_label = 'beginner'
    elif 'intermediate' in skill_label:
        skill_label = 'intermediate'
    elif 'advanced' in skill_label:
        skill_label = 'advanced'
    else:
        skill_label = 'intermediate'

    skill_enc = encoder.transform([skill_label])[0]
    pred = model.predict([[duration_hours, skill_enc, hours_per_day]])[0]
    return max(1, int(round(pred)))

# -------------------------------
# Generate dynamic graph for search results
# -------------------------------
def generate_result_graph(courses, hours_per_day):
    if not courses:
        return None

    course_names = []
    predicted_days = []

    for course in courses:
        duration = course['Duration']
        skill = course['Skill Level']
        days = predict_days(duration, skill, hours_per_day)
        course_names.append(course['Course Name'])
        predicted_days.append(days)

    # Plot graph
    plt.figure(figsize=(10,5))
    plt.bar(course_names, predicted_days, color='skyblue')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Predicted Days to Complete')
    plt.title('Predicted Completion Days for Selected Courses')
    plt.tight_layout()
    os.makedirs('static', exist_ok=True)
    plt.savefig('static/result_graph.png')
    plt.close()  # Close figure to avoid overlapping in future plots

# -------------------------------
# Search function
# -------------------------------
def search_courses(keyword):
    keyword = keyword.strip().lower()
    if not keyword:
        return pd.DataFrame()

    pattern = r'\b' + re.escape(keyword) + r'\b|\b' + re.escape(keyword) + r'\+\+'
    mask = (
        df['course name'].str.contains(pattern, case=False, na=False, regex=True) |
        df['topic'].str.contains(pattern, case=False, na=False, regex=True) |
        df['skill level'].str.contains(pattern, case=False, na=False, regex=True)
    )
    return df[mask]

# -------------------------------
# Recommendation function
# -------------------------------
def recommend_courses(user_input, hours_per_day):
    selected_courses = []
    filtered_df = search_courses(user_input)

    for _, row in filtered_df.iterrows():
        try:
            duration_hours = int(row['duration'].split()[0])
        except:
            duration_hours = 0

        timeline_days = predict_days(row['duration'], row['skill level'], hours_per_day)
        study_plan = f"Study {hours_per_day} hours/day for {timeline_days} days"
        progress_width = min(100, (hours_per_day / duration_hours) * 100) if duration_hours > 0 else 0

        selected_courses.append({
            "Course Name": row['course name'].title(),
            "Link": row['link'],
            "Topic": row['topic'].title(),
            "Skill Level": row['skill level'].title(),
            "Duration": row['duration'],
            "Price": row['price'],
            "Description": row.get('description', 'No description available'),
            "Timeline": f"{timeline_days} days 🎯" if isinstance(timeline_days, int) else "Duration unknown",
            "Daily Plan": study_plan,
            "ProgressWidth": progress_width
        })
    return selected_courses

# -------------------------------
# Routes
# -------------------------------
@app.route('/')
def search():
    return render_template('search.html')

@app.route('/result', methods=['POST'])
def result():
    user_input = request.form['keyword']
    skill_level = request.form['skill_level'].strip().lower()
    hours = float(request.form['hours'])
    minutes = float(request.form.get('minutes', 0))
    total_hours_per_day = hours + (minutes / 60)

    courses = []
    for course in recommend_courses(user_input, total_hours_per_day):
        if skill_level in course['Skill Level'].lower() or skill_level == "":
            courses.append(course)

    # Generate graph for only these courses
    generate_result_graph(courses, total_hours_per_day)

    return render_template('result.html', courses=courses, user_input=user_input)

# -------------------------------
# Run App
# -------------------------------
if __name__ == '__main__':
    url = "http://127.0.0.1:5000"
    webbrowser.open(url)
    app.run(debug=True)
