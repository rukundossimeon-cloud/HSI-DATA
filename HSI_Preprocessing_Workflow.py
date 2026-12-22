import spectral
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import detrend
from scipy.ndimage import percentile_filter
from scipy.ndimage import grey_opening, grey_closing

# 1. File location
folder = Path(__file__).resolve().parent

# 2. Load sample and white reference
sample = spectral.open_image(
    str(folder / "SAMPLE-REAL_raw.hdr")
)

white = spectral.open_image(
    str(folder / "REFERNCE-REAL_raw.hdr")
)

S = np.asarray(sample.load())
W = np.asarray(white.load())

wavelength = np.array(sample.bands.centers)

# 3. Load dark reference when available
dark_path = folder / "DARK-REAL_raw.hdr"

if dark_path.exists():
    D = np.asarray(
        spectral.open_image(str(dark_path)).load()
    )
else:
    D = 0

print("Sample shape:", S.shape)

# 4. Pixel-by-pixel reflectance correction
denominator = W - D

R = np.full(S.shape, np.nan, dtype=np.float32)

np.divide(
    S - D,
    denominator,
    out=R,
    where=denominator > 0.000001
)

# 5. Select wavelength range
mask = (wavelength >= 1000) & (wavelength <= 1700)

x = wavelength[mask]
R = R[:, :, mask]

# 6. Convert cube into individual spectra
y = R.reshape(-1, len(x))

# Remove invalid spectra
valid = np.isfinite(y).all(axis=1)
y = y[valid]

# 7. Baseline correction of every spectrum
corrected = detrend(y, axis=1)

baseline = y - corrected

# 8. Calculate mean spectra
mean_original = y.mean(axis=0)
mean_baseline = baseline.mean(axis=0)
mean_corrected = corrected.mean(axis=0)

# 9. Visualize results
fig, ax = plt.subplots(2, 2, figsize=(12, 8))

ax[0, 0].plot(wavelength, S.mean(axis=(0, 1)))
ax[0, 0].plot(wavelength, W.mean(axis=(0, 1)))
ax[0, 0].set_title("Raw Sample and White Reference")
ax[0, 0].legend(["Sample", "White"])

ax[0, 1].plot(x, y[::500].T, alpha=0.05)
ax[0, 1].set_title("Individual Reflectance Spectra")

ax[1, 0].plot(x, mean_original, label="Reflectance")
ax[1, 0].plot(x, mean_baseline, "--", label="Baseline")
ax[1, 0].set_title("Before Baseline Correction")
ax[1, 0].legend()

ax[1, 1].plot(x, mean_corrected, color="green")
ax[1, 1].set_title("Mean Corrected Spectrum")

for a in ax.flat:
    a.set_xlabel("Wavelength (nm)")
    a.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# 10. Save mean spectra to CSV
df = pd.DataFrame({
    "Wavelength": x,
    "Reflectance": mean_original,
    "Baseline": mean_baseline,
    "Corrected": mean_corrected
})

df.to_csv(folder / "HSI_Mean_Spectrum.csv", index=False)

# 11. Save all corrected pixel spectra to CSV
df_all = pd.DataFrame(corrected, columns=x)

df_all.to_csv(
    folder / "HSI_All_Spectra.csv",
    index=False
)

print("Processing completed")