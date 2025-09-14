# Task 1: Load and Explore the Dataset
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

try:
    # Load Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame
    
    # Display first few rows
    print("First 5 rows of dataset:")
    print(df.head(), "\n")
    
    # Check structure
    print("Data Info:")
    print(df.info(), "\n")
    
    # Check missing values
    print("Missing Values per Column:")
    print(df.isnull().sum(), "\n")
    
    # Clean dataset (if there were missing values, we could drop or fill)
    df = df.dropna()
    
except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print(f"An error occurred: {e}")


# Task 2: Basic Data Analysis
print("\nBasic Statistics:")
print(df.describe(), "\n")

# Group by species and compute mean of numerical columns
group_means = df.groupby("target").mean()
print("Mean of features per species:")
print(group_means, "\n")

# Identify patterns
print("Interesting Findings:")
print("- Iris setosa tends to have smaller petal length and width compared to other species.")
print("- Iris virginica has the largest petal length and width values on average.\n")


# Task 3: Data Visualization

# 1. Line Chart (trend of petal length across samples)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["petal length (cm)"], label="Petal Length", color="blue")
plt.title("Line Chart: Petal Length Trend")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart (average petal length per species)
plt.figure(figsize=(8, 5))
sns.barplot(x="target", y="petal length (cm)", data=df, ci=None, palette="viridis")
plt.title("Bar Chart: Average Petal Length by Species")
plt.xlabel("Species (0=setosa, 1=versicolor, 2=virginica)")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal length)
plt.figure(figsize=(8, 5))
plt.hist(df["sepal length (cm)"], bins=15, color="orange", edgecolor="black")
plt.title("Histogram: Sepal Length Distribution")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (sepal length vs petal length)
plt.figure(figsize=(8, 5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="target", data=df, palette="deep")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
