# iris_analysis.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -------------------------------
# Task 1: Load and Explore Dataset
# -------------------------------

try:
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    print("✅ Dataset loaded successfully.\n")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")

# Display first few rows
print("📌 First 5 rows of the dataset:")
print(df.head())

# Check data types and missing values
print("\n📌 Dataset Info:")
print(df.info())

print("\n📌 Missing Values:")
print(df.isnull().sum())

# Clean dataset (no missing values in Iris, but here's how you'd handle it)
df.dropna(inplace=True)

# -------------------------------
# Task 2: Basic Data Analysis
# -------------------------------

print("\n📊 Statistical Summary:")
print(df.describe())

# Group by species and compute mean
grouped = df.groupby('species').mean()
print("\n📊 Mean values grouped by species:")
print(grouped)

# Observations
print("\n🔍 Observations:")
for species in grouped.index:
    avg_petal = grouped.loc[species, 'petal length (cm)']
    print(f"- {species.title()} has an average petal length of {avg_petal:.2f} cm.")

# -------------------------------
# Task 3: Data Visualization
# -------------------------------

# Line Chart: Average petal length per species
grouped['petal length (cm)'].plot(kind='line', marker='o', title='Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.grid(True)
plt.tight_layout()
plt.show()

# Bar Chart: Average sepal width per species
grouped['sepal width (cm)'].plot(kind='bar', color='skyblue', title='Average Sepal Width per Species')
plt.ylabel('Sepal Width (cm)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Histogram: Distribution of petal length
plt.hist(df['petal length (cm)'], bins=20, color='lightgreen', edgecolor='black')
plt.title('Distribution of Petal Length')
plt.xlabel('Petal Length (cm)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# Scatter Plot: Sepal length vs Petal length
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species')
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.tight_layout()
plt.show()
