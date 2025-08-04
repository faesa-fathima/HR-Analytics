import pandas as pd

# Load datasets
ibm_df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')
hr_df = pd.read_csv('HRDataset_v14.csv')
prod_df = pd.read_csv('production_staff.csv')
salary_df = pd.read_csv('salary_grid_sample.csv')

# -------------------------------
# BASIC INFO & OVERVIEW
# -------------------------------

print("🔍 IBM HR Dataset:")
print(ibm_df.info(), "\n")
print(ibm_df.head(), "\n")

print("🔍 HRDataset_v14.csv:")
print(hr_df.info(), "\n")
print(hr_df.head(), "\n")

print("🔍 Production Staff:")
print(prod_df.info(), "\n")
print(prod_df.head(), "\n")

print("🔍 Salary Grid:")
print(salary_df.info(), "\n")
print(salary_df.head(), "\n")

# -------------------------------
# CHECK FOR MISSING VALUES
# -------------------------------

print("❓ Missing Values:")
print("\nIBM HR Dataset:\n", ibm_df.isnull().sum())
print("\nHR Dataset v14:\n", hr_df.isnull().sum())
print("\nProduction Staff:\n", prod_df.isnull().sum())
print("\nSalary Grid:\n", salary_df.isnull().sum())

# -------------------------------
# HANDLE COMMON CLEANING TASKS
# -------------------------------

# Optional: Fill NA with defaults or drop rows with critical missing fields
hr_df = hr_df.dropna(subset=['Employee_Name'])  # drop rows without name
prod_df.fillna(0, inplace=True)  # fill numeric performance metrics with 0
salary_df.dropna(inplace=True)   # drop rows with missing salary data

# Fix column names (remove whitespace, standardize format)
ibm_df.columns = ibm_df.columns.str.strip().str.replace(' ', '_')
hr_df.columns = hr_df.columns.str.strip().str.replace(' ', '_')
prod_df.columns = prod_df.columns.str.strip().str.replace(' ', '_')
salary_df.columns = salary_df.columns.str.strip().str.replace(' ', '_')

# -------------------------------
# OPTIONAL: Preview unique values
# -------------------------------

print("\n📌 Unique Job Roles in IBM Dataset:")
print(ibm_df['JobRole'].unique())

print("\n📌 Departments in HR Dataset:")
print(hr_df['Department'].unique())


# Save cleaned datasets
ibm_df.to_csv('cleaned_ibm_hr.csv', index=False)
hr_df.to_csv('cleaned_hrdataset_v14.csv', index=False)
prod_df.to_csv('cleaned_production_staff.csv', index=False)
salary_df.to_csv('cleaned_salary_grid.csv', index=False)
