# pip install spectral pandas

import pandas as pd
import spectral

# ---- 1. Load one ENVI cube ----
img = spectral.open_image("example.hdr")
cube = img.load()                      # (lines, samples, bands)
h, w, b = cube.shape

# ---- 2. Flatten to (pixels x bands) ----
X = cube.reshape(h * w, b)

# ---- 3. Drop background / zero spectra ----
X = X[X.sum(axis=1) > 0]

# ---- 4. Save to CSV ----
df = pd.DataFrame(X, columns=img.bands.centers)
df["label"] = "PET"
df.to_csv("plastic_spectra.csv", index=False)
print(f"Saved {df.shape[0]} pixels x {b} bands")
