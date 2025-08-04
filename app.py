from flask import Flask, request, jsonify, render_template, Response, url_for
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import io
import base64

app = Flask(__name__)

# Load cleaned datasets
ibm_df = pd.read_csv('cleaned_ibm_hr.csv')
hr_df = pd.read_csv('cleaned_hrdataset_v14.csv')
salary_df = pd.read_csv('cleaned_salary_grid.csv')
prod_df = pd.read_csv('cleaned_production_staff.csv')

# Reusable back to home button
BACK_BUTTON_HTML = "<br><a href='/' style='padding: 8px 16px; font-size: 14px; text-decoration: none; border: 1px solid #333; border-radius: 6px;'>⬅️ Back to Home</a>"

# Helper function to convert plot to HTML image
def plot_to_img():
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    return f'<img src="data:image/png;base64,{plot_url}" style="max-width:90%;">{BACK_BUTTON_HTML}'

@app.route('/')
def home():
    return render_template('index.html')

# Task 51 - Predict Attrition
@app.route('/predict_attrition')
def predict_attrition():
    df = ibm_df.copy()
    df.columns = df.columns.str.lower()
    df['attrition'] = LabelEncoder().fit_transform(df['attrition'])
    df.drop(['employeecount', 'employeenumber', 'standardhours', 'over18'], axis=1, inplace=True)
    df = pd.get_dummies(df, drop_first=True)
    X = df.drop('attrition', axis=1).apply(pd.to_numeric, errors='coerce').dropna()
    y = df['attrition'].loc[X.index]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    return f"<h2>Attrition Prediction Accuracy: {round(acc, 3)}</h2>{BACK_BUTTON_HTML}"

# Task 52 - Diversity Dashboard
@app.route('/diversity_dashboard')
def diversity_dashboard():
    df = hr_df.copy()
    df.columns = df.columns.str.lower()
    plots = []

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='sex')
    plt.title("Gender Distribution")
    plots.append(plot_to_img())

    if 'racedesc' in df.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(data=df, x='racedesc')
        plt.title("Race Distribution")
        plt.xticks(rotation=45)
        plots.append(plot_to_img())
    else:
        plots.append("<p>Race data not available</p>" + BACK_BUTTON_HTML)

    return "".join(plots)

# Task 53 - Hiring Pipeline
@app.route('/hiring_pipeline')
def hiring_pipeline():
    df = hr_df.copy()
    df.columns = df.columns.str.lower()
    if 'recruitmentsource' in df.columns:
        data = df['recruitmentsource'].value_counts().reset_index()
        data.columns = ['recruitmentsource', 'hires']
        plt.figure(figsize=(8, 4))
        sns.barplot(data=data, x='hires', y='recruitmentsource')
        plt.title("Hiring by Source")
        return plot_to_img()
    return f"<p>Recruitment source data not found</p>{BACK_BUTTON_HTML}"

# Task 55 - Time to Hire
@app.route('/time_to_hire')
def time_to_hire():
    df = hr_df.copy()
    df.columns = df.columns.str.lower()
    if 'dateofhire' in df.columns and 'department' in df.columns:
        df['dateofhire'] = pd.to_datetime(df['dateofhire'], errors='coerce')
        df = df.dropna(subset=['dateofhire'])
        df['applicationdate'] = df['dateofhire'] - pd.to_timedelta(np.random.randint(10, 60, len(df)), unit='D')
        df['time_to_hire'] = (df['dateofhire'] - df['applicationdate']).dt.days
        time_hire = df.groupby('department')['time_to_hire'].mean().reset_index()
        plt.figure(figsize=(8, 4))
        sns.barplot(data=time_hire, x='time_to_hire', y='department')
        plt.title("Avg Time to Hire by Department")
        return plot_to_img()
    return f"<p>Department or hire date data missing</p>{BACK_BUTTON_HTML}"

# Task 56 - Skill Gap (Text)
@app.route('/skill_gap')
def skill_gap():
    skill_data = pd.DataFrame({
        'position': ['Analyst', 'Engineer', 'Manager'],
        'required_skills': [['Excel', 'SQL'], ['Python', 'ML'], ['Leadership', 'Budgeting']],
        'employee_skills': [['Excel'], ['Python'], ['Leadership']]
    })
    skill_data['skill_gap'] = skill_data.apply(lambda row: list(set(row['required_skills']) - set(row['employee_skills'])), axis=1)
    result_html = '<h2>Skill Gaps</h2>'
    for _, row in skill_data.iterrows():
        result_html += f"<p><strong>{row['position']}:</strong> Missing Skills - {row['skill_gap']}</p>"
    return result_html + BACK_BUTTON_HTML

# Task 57 - Training Effectiveness (Text)
@app.route('/training_effectiveness')
def training_effectiveness():
    training = pd.DataFrame({
        'employee': ['A', 'B', 'C'],
        'pre_score': [60, 70, 50],
        'post_score': [80, 85, 70]
    })
    training['improvement'] = training['post_score'] - training['pre_score']
    html = '<h2>Training Effectiveness</h2>'
    for _, row in training.iterrows():
        html += f"<p>Employee {row['employee']}: Improvement = {row['improvement']}</p>"
    return html + BACK_BUTTON_HTML

# Task 58 - Satisfaction Survey
@app.route('/satisfaction_survey')
def satisfaction_survey():
    df = hr_df.copy()
    df.columns = df.columns.str.lower()
    if 'department' in df.columns and 'empsatisfaction' in df.columns:
        df['empsatisfaction'] = pd.to_numeric(df['empsatisfaction'], errors='coerce')
        plt.figure(figsize=(10, 5))
        sns.boxplot(data=df, x='department', y='empsatisfaction')
        plt.title("Employee Satisfaction by Department")
        plt.xticks(rotation=45)
        return plot_to_img()
    return f"<p>Satisfaction or department data missing</p>{BACK_BUTTON_HTML}"

# Task 59 - Overtime Productivity
@app.route('/overtime_productivity')
def overtime_productivity():
    df = hr_df.copy()
    df.columns = df.columns.str.lower()
    if 'dayslatelast30' in df.columns and 'empsatisfaction' in df.columns:
        df['dayslatelast30'] = pd.to_numeric(df['dayslatelast30'], errors='coerce')
        df['empsatisfaction'] = pd.to_numeric(df['empsatisfaction'], errors='coerce')
        plt.figure(figsize=(6, 4))
        sns.scatterplot(data=df, x='dayslatelast30', y='empsatisfaction')
        plt.title("Late Days vs Satisfaction")
        return plot_to_img()
    return f"<p>Lateness or satisfaction data missing</p>{BACK_BUTTON_HTML}"

# Task 60 - Predict High Performers
@app.route('/predict_performance')
def predict_performance():
    df = prod_df.copy()
    df.columns = df.columns.str.lower()
    df['daily_error_rate'] = pd.to_numeric(df['daily_error_rate'], errors='coerce')
    df['abutments/hour_wk_1'] = pd.to_numeric(df['abutments/hour_wk_1'], errors='coerce')
    df['abutments/hour_wk_2'] = pd.to_numeric(df['abutments/hour_wk_2'], errors='coerce')
    df['high_performer'] = (df['daily_error_rate'] < 0.05).astype(int)
    X = df[['abutments/hour_wk_1', 'abutments/hour_wk_2']].dropna()
    y = df['high_performer'].loc[X.index]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    return f"<h2>High Performer Prediction Accuracy: {round(acc, 3)}</h2>{BACK_BUTTON_HTML}"

if __name__ == '__main__':
    app.run(debug=True)
