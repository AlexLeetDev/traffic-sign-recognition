import pandas as pd
import os
import matplotlib.pyplot as plt

# Load train.csv (assumed comma-separated)
train_csv_path = os.path.join('data', 'Train.csv')
df_train = pd.read_csv(train_csv_path)

# Summary
print("📄 First 5 rows of Train.csv:")
print(df_train.head())

print(f"\n🧮 Total training images: {len(df_train)}")
print(f"🔢 Unique classes: {df_train['ClassId'].nunique()}")

# Class distribution
print("\n📊 Class distribution in training set:")
print(df_train['ClassId'].value_counts().sort_index())

# Plot
plt.figure(figsize=(12, 5))
df_train['ClassId'].value_counts().sort_index().plot(kind='bar')
plt.title('Training Set: Number of Images per Class')
plt.xlabel('Class ID')
plt.ylabel('Image Count')
plt.grid(True)
plt.tight_layout()
plt.show()
