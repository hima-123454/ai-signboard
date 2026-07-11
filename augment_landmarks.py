import pandas as pd
import numpy as np

print("Loading dataset...")

df = pd.read_csv("landmarks_dataset_augmented.csv")
labels = df["label"]
features = df.drop("label", axis=1)

new_rows = []

AUG_PER_SAMPLE = 5

for i in range(len(features)):

    x = features.iloc[i].values.astype(np.float32)
    label = labels.iloc[i]

    # original sample
    row = [label] + list(x)
    new_rows.append(row)

    for _ in range(AUG_PER_SAMPLE):

        sample = x.copy()

        # Small Gaussian noise
        sample += np.random.normal(0, 0.01, sample.shape)

        # Random scaling
        scale = np.random.uniform(0.95, 1.05)
        sample *= scale

        # Random translation
        shift = np.random.uniform(-0.02, 0.02)
        sample += shift

        row = [label] + list(sample)

        new_rows.append(row)

columns = ["label"] + list(features.columns)

aug_df = pd.DataFrame(new_rows, columns=columns)

aug_df.to_csv("landmarks_dataset_augmented.csv", index=False)

print("\nFinished!")

print("Original Samples :", len(df))
print("Augmented Samples:", len(aug_df))