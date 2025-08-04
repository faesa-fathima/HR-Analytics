

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ------------------------------
# Load Datasets
# ------------------------------
ibm_df = pd.read_csv('cleaned_ibm_hr.csv')
hr_df = pd.read_csv('cleaned_hrdataset_v14.csv')
salary_df = pd.read_csv('cleaned_salary_grid.csv')
prod_df = pd.read_csv('cleaned_production_staff.csv')

# Clean column names
for df in [ibm_df, hr_df, salary_df, prod_df]:
    df.columns = df.columns.str.strip().str.lower()

# Task 51 - Employee Attrition Prediction
ibm_df['attrition'] = LabelEncoder().fit_transform(ibm_df['attrition'])
ibm_df.drop(['employeecount', 'employeenumber', 'standardhours', 'over18'], axis=1, inplace=True)
ibm_df = pd.get_dummies(ibm_df, drop_first=True)
X = ibm_df.drop('attrition', axis=1)
y = ibm_df['attrition']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
print("Task 51 - Attrition Prediction Accuracy:", accuracy_score(y_test, y_pred))

# Task 52 - Diversity & Inclusion Dashboard
sns.countplot(data=hr_df, x='sex')
plt.title("Gender Distribution")
plt.show()
sns.countplot(data=hr_df, x='racedesc')
plt.title("Race Distribution")
plt.xticks(rotation=45)
plt.show()

# Task 53 - Hiring Pipeline Conversion
recruit_source = hr_df['recruitmentsource'].value_counts().reset_index()
recruit_source.columns = ['recruitmentsource', 'hires']
sns.barplot(data=recruit_source, x='hires', y='recruitmentsource')
plt.title("Hiring by Source")
plt.show()


# Task 55 - Time to Hire (Simulated Column)
hr_df['applicationdate'] = pd.to_datetime(hr_df['dateofhire']) - pd.to_timedelta(np.random.randint(10, 60, hr_df.shape[0]), unit='D')
hr_df['dateofhire'] = pd.to_datetime(hr_df['dateofhire'])
hr_df['time_to_hire'] = (hr_df['dateofhire'] - hr_df['applicationdate']).dt.days
time_hire = hr_df.groupby('department')['time_to_hire'].mean().reset_index()
sns.barplot(data=time_hire, x='time_to_hire', y='department')
plt.title("Avg Time to Hire by Department")
plt.show()

# Task 56 - Skill Gap (Simulated)
skill_data = pd.DataFrame({
    'position': ['Analyst', 'Engineer', 'Manager'],
    'required_skills': [['Excel', 'SQL'], ['Python', 'ML'], ['Leadership', 'Budgeting']],
    'employee_skills': [['Excel'], ['Python'], ['Leadership']]
})
skill_data['skill_gap'] = skill_data.apply(lambda row: list(set(row['required_skills']) - set(row['employee_skills'])), axis=1)
print("Skill Gaps:\n", skill_data[['position', 'skill_gap']])

# Task 57 - Training Effectiveness (Simulated)
training = pd.DataFrame({
    'employee': ['A', 'B', 'C'],
    'pre_score': [60, 70, 50],
    'post_score': [80, 85, 70]
})
training['improvement'] = training['post_score'] - training['pre_score']
print("Training Improvement:\n", training)

# Task 58 - Satisfaction Survey
sns.boxplot(data=hr_df, x='department', y='empsatisfaction')
plt.title("Employee Satisfaction by Department")
plt.xticks(rotation=45)
plt.show()

# Task 59 - Overtime Trends
sns.scatterplot(data=hr_df, x='absences', y='empsatisfaction')
plt.title("Absences vs Satisfaction")
plt.show()

# Task 60 - Predict High-Performers
prod_df['high_performer'] = (prod_df['daily_error_rate'] < 0.05).astype(int)
features = ['abutments/hour_wk_1', 'abutments/hour_wk_2']
X = prod_df[features]
y = prod_df['high_performer']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("High Performer Prediction Accuracy:", accuracy_score(y_test, y_pred))