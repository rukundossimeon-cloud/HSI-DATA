# pip install spectral pandas numpy scikit-learn matplotlib

import numpy as np
import pandas as pd
import spectral
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# ---- 1. Load the ENVI cube ----
img = spectral.open_image(r"C:\Users\Q.C\Downloads\0000_rimwe_m_lowgain_refl.hdr")
cube = img.load()
wavelengths = img.bands.centers

rois = {
    "PE_PET":    (160, 230, 185, 255),
    "CoPET_PET": (160, 230, 265, 335),
    "CoPLA_PLA": (160, 230, 355, 425),
    "PA_PP":     (295, 365, 195, 265),
    "PE_PP":     (295, 365, 275, 345),
}

colors = {
    "PE_PP":     "#E41A1C",
    "CoPLA_PLA": "#377EB8",
    "PE_PET":    "#4DAF4A",
    "CoPET_PET": "#FF7F00",
    "PA_PP":     "#984EA3",
}

block_size = 4
target_per_class = 250

# ---- 2. Extract raw pixel spectra per class (for plotting BEFORE averaging) ----
raw_pixels_by_class = {}
for label, (r1, r2, c1, c2) in rois.items():
    region = cube[r1:r2, c1:c2, :]
    pixels = region.reshape(-1, region.shape[2])
    pixels = pixels[pixels.sum(axis=1) > 0]
    raw_pixels_by_class[label] = pixels

# ---- 3. Plot each plastic's individual spectrum (all pixels, semi-transparent) + mean ----
fig, axes = plt.subplots(3, 2, figsize=(14, 14))
axes = axes.flatten()
for ax, (label, pixels) in zip(axes, raw_pixels_by_class.items()):
    for spectrum in pixels[::20]:  # plot every 20th pixel to avoid overcrowding
        ax.plot(wavelengths, spectrum, color=colors[label], alpha=0.05)
    mean_spectrum = pixels.mean(axis=0)
    ax.plot(wavelengths, mean_spectrum, color='black', linewidth=2, label='Mean')
    ax.set_title(label)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.legend()
axes[-1].axis('off')  # hide the unused 6th subplot
plt.tight_layout()
plt.savefig(r"C:\Users\Q.C\Downloads\hsi_individual_spectra.png", dpi=150)
plt.show()

# ---- 4. Overlay all 5 mean spectra on one plot for direct comparison ----
plt.figure(figsize=(11, 7))
for label, pixels in raw_pixels_by_class.items():
    mean_spectrum = pixels.mean(axis=0)
    plt.plot(wavelengths, mean_spectrum, color=colors[label], label=label, linewidth=2)
plt.xlabel("Wavelength (nm)")
plt.ylabel("Reflectance")
plt.title("Mean Spectra — 5 Plastic Types")
plt.legend()
plt.tight_layout()
plt.savefig(r"C:\Users\Q.C\Downloads\hsi_mean_spectra_overlay.png", dpi=150)
plt.show()

print("Spectra plots saved to Downloads.")

# ---- 5. Now do block-averaging + subsampling (same as before) ----
all_dfs = []
for label, (r1, r2, c1, c2) in rois.items():
    region = cube[r1:r2, c1:c2, :]
    h, w, b = region.shape
    h_trim = (h // block_size) * block_size
    w_trim = (w // block_size) * block_size
    region = region[:h_trim, :w_trim, :]
    n_blocks_h = h_trim // block_size
    n_blocks_w = w_trim // block_size
    blocks = region.reshape(n_blocks_h, block_size, n_blocks_w, block_size, b)
    block_means = blocks.mean(axis=(1, 3))
    macro_samples = block_means.reshape(-1, b)
    macro_samples = macro_samples[macro_samples.sum(axis=1) > 0]

    df = pd.DataFrame(macro_samples, columns=wavelengths)
    df["label"] = label
    if len(df) > target_per_class:
        df = df.sample(n=target_per_class, random_state=42).reset_index(drop=True)
    all_dfs.append(df)
    print(f"{label}: {df.shape[0]} macro-samples")

final_df = pd.concat(all_dfs, ignore_index=True)
output_path = r"C:\Users\Q.C\Downloads\hsi_5plastics_averaged_250.csv"
final_df.to_csv(output_path, index=False)
print(f"\nSaved to: {output_path}")

feature_cols = final_df.columns[:-1]
X = final_df[feature_cols].values
y = final_df["label"].values

# ---- 6. Train/test split + Random Forest ----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy by RF: {accuracy * 100:.2f}%")

# ---- 7. Confusion matrix plot ----
labels_sorted = list(colors.keys())
cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_sorted)
fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(ax=ax, colorbar=False, cmap="Blues")
plt.title("HSI Random Forest Confusion Matrix")
plt.tight_layout()
plt.savefig(r"C:\Users\Q.C\Downloads\hsi_rf_confusion_matrix.png", dpi=150)
plt.show()

print("\nAll plots and CSV saved to Downloads folder.")