import numpy as np
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix

# 1. File location and RAW loader
folder = Path(__file__).resolve().parent

def load(name):
    data = np.fromfile(folder / name, dtype="<f4", offset=72)
    return data.reshape(135, 152, 152).transpose(1, 2, 0)

# 2. Select wavelengths and load references
wavelength = np.linspace(900, 1700, 135)
selected = wavelength >= 1000

W = load("REF-WHITE_raw(1)")[:, :, selected]
D = load("DARK_raw(1)")[:, :, selected]

denominator = W - D
valid = (denominator > 0.1).all(axis=2)

# 3. List plastic samples
samples = {
    "HDPE": "HDPE-CLEAR_raw",
    "PET": "PET-CLEAR_raw",
    "PS": "PS_raw",
    "PP": "PP-RED_raw(1)"
}

# 4. Reflectance correction and 8 x 8 block means
X, Y, G = [], [], []
block_size = 8

for label, filename in samples.items():
    S = load(filename)[:, :, selected]

    R = np.full_like(S, np.nan)
    np.divide(S - D, denominator, out=R,
              where=denominator > 0.1)
    R = np.clip(R, 0, 2)

    for row in range(0, 152, block_size):
        for col in range(0, 152, block_size):

            block = R[row:row + 8, col:col + 8]
            mask = valid[row:row + 8, col:col + 8]
            spectra = block[mask]

            if len(spectra) > 0:
                X.append(spectra.mean(axis=0))
                Y.append(label)
                G.append(col // block_size)

# 5. Convert to NumPy arrays
X = np.array(X)
Y = np.array(Y)
G = np.array(G)

print("Valid pixels per sample:", valid.sum())
print("Dataset shape:", X.shape)

# 6. Four-fold spatial cross-validation
labels = list(samples)
cm = np.zeros((4, 4), dtype=int)

for i, group in enumerate(np.array_split(np.arange(19), 4)):
    test = np.isin(G, group)

    # Exclude one adjacent block column on each side
    train = (G < group.min() - 1) | (G > group.max() + 1)

    model = ExtraTreesClassifier(
        n_estimators=100, random_state=42, n_jobs=4
    )
    model.fit(X[train], Y[train])
    prediction = model.predict(X[test])

    fold_cm = confusion_matrix(Y[test], prediction, labels=labels)
    cm += fold_cm

    accuracy = np.trace(fold_cm) / fold_cm.sum()
    print(f"Fold {i + 1}: {accuracy * 100:.2f}%")

# 7. Overall accuracy and confusion matrix
accuracy = np.trace(cm) / cm.sum()

print("\nPlastic order:", labels)
print("Confusion matrix (rows actual, columns predicted):")
print(cm)
print("Correct:", np.trace(cm))
print("Total tested:", cm.sum())
print(f"Overall accuracy: {accuracy * 100:.2f}%")
