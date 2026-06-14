import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
np.random.seed(SEED)

# Simulate MNIST-style features
# 28x28 = 784 pixels per image
N = 5000
CLASSES = 10  # digits 0-9

print("Generating handwritten digit dataset...")

# Generate pixel features (simplified)
X = np.random.randint(0, 256, (N, 64))  # 8x8 simplified
y = np.random.randint(0, CLASSES, N)

# Make data more realistic per class
for digit in range(CLASSES):
    idx = np.where(y == digit)[0]
    # Each digit has slightly different pixel patterns
    X[idx, digit*6:(digit+1)*6] += np.random.randint(100, 200, (len(idx), 6))
    X[idx] = np.clip(X[idx], 0, 255)

# Create DataFrame
cols = [f"pixel_{i}" for i in range(64)]
df = pd.DataFrame(X, columns=cols)
df['label'] = y

Path("data").mkdir(exist_ok=True)
out = Path("data/digit_data.csv")
df.to_csv(out, index=False)
print(f"Dataset saved -> {out}")
print(f"Rows: {len(df):,} | Classes: {CLASSES}")
print(f"Class distribution:\n{df.label.value_counts().sort_index()}")