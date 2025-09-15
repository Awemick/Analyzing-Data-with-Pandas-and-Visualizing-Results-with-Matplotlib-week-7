# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# -----------------------------------------------------------
# Task 1: Load and Explore the Dataset
# -----------------------------------------------------------
try:
    # Load the Iris dataset from sklearn
    iris = load_iris()
    iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
    iris_df['species'] = iris.target
    iris_df['species'] = iris_df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    print("Dataset loaded successfully.\n")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# Display the first few rows
print("First 5 rows of the dataset:")
print(iris_df.head())
print("\n")

# Explore the structure of the dataset
print("Dataset information:")
print(iris_df.info())
print("\n")

# Check for missing values
print("Missing values in each column:")
print(iris_df.isnull().sum())
print("\n")

# Since there are no missing values, no cleaning is needed
print("No missing values found. Dataset is clean.\n")

# -----------------------------------------------------------
# Task 2: Basic Data Analysis
# -----------------------------------------------------------
# Compute basic statistics for numerical columns
print("Basic statistics of numerical columns:")
print(iris_df.describe())
print("\n")

# Group by species and compute mean of numerical columns
print("Mean values grouped by species:")
species_group = iris_df.groupby('species').mean()
print(species_group)
print("\n")

# Additional analysis: Compare sepal and petal dimensions across species
print("Interesting findings:")
print("1. Setosa has the smallest petals but the largest sepals relative to petal size.")
print("2. Virginica has the largest petals on average.")
print("3. Versicolor is intermediate in most measurements.\n")

# -----------------------------------------------------------
# Task 3: Data Visualization
# -----------------------------------------------------------
# Create a figure with multiple subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis', fontsize=16, fontweight='bold')

# 1. Line chart (using index as pseudo-time for demonstration)
axes[0, 0].plot(iris_df.index, iris_df['sepal length (cm)'], label='Sepal Length')
axes[0, 0].plot(iris_df.index, iris_df['petal length (cm)'], label='Petal Length')
axes[0, 0].set_title('Trend of Sepal and Petal Length Measurements')
axes[0, 0].set_xlabel('Observation Index')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True, linestyle='--', alpha=0.7)

# 2. Bar chart showing average sepal length per species
species_means = iris_df.groupby('species')['sepal length (cm)'].mean()
axes[0, 1].bar(species_means.index, species_means.values, color=['skyblue', 'lightgreen', 'lightcoral'])
axes[0, 1].set_title('Average Sepal Length by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Sepal Length (cm)')
# Add value labels on top of bars
for i, v in enumerate(species_means.values):
    axes[0, 1].text(i, v + 0.05, f'{v:.2f}', ha='center', va='bottom', fontweight='bold')

# 3. Histogram of petal width
axes[1, 0].hist(iris_df['petal width (cm)'], bins=15, color='purple', alpha=0.7, edgecolor='black')
axes[1, 0].set_title('Distribution of Petal Width')
axes[1, 0].set_xlabel('Petal Width (cm)')
axes[1, 0].set_ylabel('Frequency')

# 4. Scatter plot of sepal length vs petal length, colored by species
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species, color in colors.items():
    species_data = iris_df[iris_df['species'] == species]
    axes[1, 1].scatter(species_data['sepal length (cm)'], species_data['petal length (cm)'], 
                      c=color, label=species, alpha=0.7)
axes[1, 1].set_title('Sepal Length vs Petal Length by Species')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()

plt.tight_layout()
plt.show()

# Additional visualization: Box plots for each measurement by species
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Distribution of Measurements by Species', fontsize=16, fontweight='bold')

measurements = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
for i, measurement in enumerate(measurements):
    row, col = i // 2, i % 2
    iris_df.boxplot(column=measurement, by='species', ax=axes[row, col])
    axes[row, col].set_title(f'{measurement.capitalize()} by Species')
    axes[row, col].set_ylabel('cm')

plt.tight_layout()
plt.suptitle('')  # Suppress the default title to use our custom one
plt.show()
