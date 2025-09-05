# Assignment

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Make plots look nice
plt.style.use("seaborn-v0_8")
sns.set_palette("Set2")

print("=== Task 1: Load and Explore Dataset ===")

df = None  # initialize empty

try:
    # Try to load Iris dataset from sklearn
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    df = iris.frame
    print("✅ Loaded Iris dataset from sklearn!\n")

except ModuleNotFoundError:
    print("⚠️ scikit-learn not installed. Falling back to CSV...")
    try:
        # Fallback option: load your own CSV file here
        df = pd.read_csv("data.csv")
        print("✅ Loaded dataset from data.csv\n")
    except FileNotFoundError:
        print("❌ Could not find 'data.csv'. Please add your dataset file.")
    except Exception as e:
        print(f"❌ Error while loading CSV: {e}")

# Only continue if df is successfully loaded
if df is not None:
    print(df.head())
    print("\nDataset Info:")
    print(df.info())
    print("\nMissing Values:\n", df.isnull().sum())

    # Clean dataset
    df = df.dropna()

    # ----------------------------------------
    # Task 2: Basic Data Analysis
    # ----------------------------------------
    print("\n=== Task 2: Basic Data Analysis ===")

    print("\nDescriptive Statistics:\n", df.describe())

    # If 'target' column exists (Iris dataset), do grouping
    if "target" in df.columns:
        grouped = df.groupby("target").mean()
        print("\nMean values by species:\n", grouped)
    else:
        print("\n(No 'target' column for grouping in this dataset.)")

    # ----------------------------------------
    # Task 3: Data Visualization
    # ----------------------------------------
    print("\n=== Task 3: Data Visualization ===")

    # 1. Line Chart
    if "sepal length (cm)" in df.columns:
        df["cumulative_sepal_length"] = df["sepal length (cm)"].cumsum()
        plt.figure(figsize=(8, 5))
        plt.plot(df.index, df["cumulative_sepal_length"], label="Cumulative Sepal Length")
        plt.title("Line Chart: Cumulative Sepal Length Trend")
        plt.xlabel("Index")
        plt.ylabel("Cumulative Sepal Length (cm)")
        plt.legend()
        plt.show()

    # 2. Bar Chart
    if "target" in df.columns and "petal length (cm)" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.barplot(x="target", y="petal length (cm)", data=df, estimator="mean", ci=None)
        plt.title("Bar Chart: Average Petal Length per Species")
        plt.xlabel("Species")
        plt.ylabel("Average Petal Length (cm)")
        plt.show()

    # 3. Histogram
    if "sepal width (cm)" in df.columns:
        plt.figure(figsize=(8, 5))
        plt.hist(df["sepal width (cm)"], bins=15, edgecolor="black")
        plt.title("Histogram: Sepal Width Distribution")
        plt.xlabel("Sepal Width (cm)")
        plt.ylabel("Frequency")
        plt.show()

    # 4. Scatter Plot
    if "sepal length (cm)" in df.columns and "petal length (cm)" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="target", data=df)
        plt.title("Scatter Plot: Sepal Length vs Petal Length")
        plt.xlabel("Sepal Length (cm)")
        plt.ylabel("Petal Length (cm)")
        plt.legend(title="Species")
        plt.show()

    # ----------------------------------------
    # Findings & Observations
    # ----------------------------------------
    print("\n=== Findings & Observations ===")
    print("1. The dataset contains structured measurements of flowers.")
    print("2. If Iris dataset: Setosa has smaller petals, Virginica the largest.")
    print("3. Sepal length correlates positively with petal length.")
    print("4. Data is clean and ready for analysis.")
else:
    print("\n❌ Dataset could not be loaded. Exiting script.")
