# pip install spectral matplotlib numpy

import spectral
import matplotlib.pyplot as plt
import matplotlib.patches as patches

img = spectral.open_image(r"C:\Users\Q.C\Downloads\0000_rimwe_m_lowgain_refl.hdr")
cube = img.load()

# Use a mid-range band for a clear grayscale view
band_data = cube[:, :, 50]

rois = {
    "PE_PET":    (160, 230, 185, 255),
    "CoPET_PET": (160, 230, 265, 335),
    "CoPLA_PLA": (160, 230, 355, 425),
    "PA_PP":     (295, 365, 195, 265),
    "PE_PP":     (295, 365, 275, 345),
}

colors = ['red', 'orange', 'blue', 'purple', 'green']

fig, ax = plt.subplots(figsize=(10, 10))
ax.imshow(band_data, cmap='gray')

for (label, (r1, r2, c1, c2)), color in zip(rois.items(), colors):
    rect = patches.Rectangle((c1, r1), c2 - c1, r2 - r1,
                              linewidth=2, edgecolor=color, facecolor='none', label=label)
    ax.add_patch(rect)
    ax.text(c1, r1 - 5, label, color=color, fontsize=10, weight='bold')

ax.legend(loc='upper right')
ax.set_title("ROI crop regions overlaid on image (Band 50)")
plt.tight_layout()
plt.savefig(r"C:\Users\Q.C\Downloads\hsi_roi_overlay.png", dpi=150)
plt.show()

print("Saved to: C:\\Users\\Q.C\\Downloads\\hsi_roi_overlay.png")