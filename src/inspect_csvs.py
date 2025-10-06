import pandas as pd
import os
import matplotlib.pyplot as plt

# Load test CSV file
test_csv_path = os.path.join('data', 'Test.csv')
df_test = pd.read_csv(test_csv_path)

# Preview the CSV
print("📄 First 5 rows of Test.csv:")
print(df_test.head())

# Number of test images
print(f"\n🧮 Total test images: {len(df_test)}")
print(f"🔢 Unique classes in test set: {df_test['ClassId'].nunique()}")

# Class distribution
print("\n📊 Class distribution in test set:")
print(df_test['ClassId'].value_counts().sort_index())

# Plot class distribution
plt.figure(figsize=(12, 5))
df_test['ClassId'].value_counts().sort_index().plot(kind='bar')
plt.title('Test Set: Number of Images per Class')
plt.xlabel('Class ID')
plt.ylabel('Image Count')
plt.grid(True)
plt.tight_layout()
plt.show()