
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv('dataset/dataset.csv')

# Show first rows
print(df.head())

# Dataset info
print(df.info())

# Statistical summary
print(df.describe())

# Check missing values
print(df.isnull().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

# Style
sns.set_style('whitegrid')

# 1. Popularity Distribution
plt.figure(figsize=(10,5))
sns.histplot(df['popularity'], bins=20)
plt.title('Popularity Distribution')
plt.show()

# 2. Correlation Heatmap
plt.figure(figsize=(12,8))

numeric_df = df.select_dtypes(include=['float64', 'int64'])

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title('Correlation Heatmap')
plt.show()

# 3. Top 10 Most Popular Genres
plt.figure(figsize=(12,6))

df['track_genre'].value_counts().head(10).plot(kind='bar')

plt.title('Top 10 Genres')
plt.xlabel('Genre')
plt.ylabel('Count')
plt.show()

# 4. Energy vs Danceability
plt.figure(figsize=(8,6))

sns.scatterplot(
    x='energy',
    y='danceability',
    data=df
)

plt.title('Energy vs Danceability')
plt.show()

print("EDA Project Completed Successfully!")
