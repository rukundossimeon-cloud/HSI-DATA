"""Plot spectra from the entire HERA sample and reference cubes, without ROIs.
Put this script beside the four original ENVI files and run it.
Requires numpy and matplotlib.
"""
from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt

FOLDER = Path(__file__).resolve().parent
SAMPLE = FOLDER / "SAMPLE-REAL_raw.hdr"
REFERENCE = FOLDER / "REFERNCE-REAL_raw.hdr"


def read_cube(hdr):
    text = hdr.read_text(encoding="utf-8-sig")
    def field(name):
        return re.search(r"^" + re.escape(name) + r"\s*=\s*([^\r\n]+)", text, re.M | re.I).group(1).strip()

    # HERA float32 ENVI BSQ format used by these data files.
    if field("data type") != "4" or field("interleave").lower() != "bsq":
        raise ValueError("Expected a float32 BSQ ENVI cube.")
    h, w, b = map(int, (field("lines"), field("samples"), field("bands")))
    offset = int(field("header offset"))
    dtype = "<f4" if field("byte order") == "0" else ">f4"
    wavelengths = np.array([float(x) for x in re.search(r"wavelength\s*=\s*\{(.*?)\}", text, re.S | re.I).group(1).split(",")])
    binary = hdr.with_suffix("")
    if not binary.exists():
        binary = hdr.with_suffix(".raw")
    cube = np.memmap(binary, dtype=dtype, mode="r", offset=offset, shape=(b, h, w))
    if len(wavelengths) != b:
        raise ValueError("Wavelength count differs from band count.")
    return cube, wavelengths


def plot_cubes(sample_path=SAMPLE, reference_path=REFERENCE, output=None):
    sample, wavelengths = read_cube(sample_path)
    reference, ref_wave = read_cube(reference_path)
    if sample.shape != reference.shape or not np.array_equal(wavelengths, ref_wave):
        raise ValueError("Sample and reference cubes must have matching shapes and wavelengths.")
    # Pixelwise ratio, not ratio of spatial means. No dark cube was supplied.
    ratio = np.full(sample.shape, np.nan, dtype=np.float32)
    np.divide(sample, reference, out=ratio, where=(reference > 0) & np.isfinite(reference) & np.isfinite(sample))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    rng = np.random.default_rng(42)
    pixel_count = sample.shape[1] * sample.shape[2]
    ids = rng.choice(pixel_count, min(500, pixel_count), replace=False)
    stats = []
    for ax, data, title, ylabel, color in zip(
        axes.flat[:3], [sample, reference, ratio],
        ["Sample raw", "White reference raw", "Sample / white reference"],
        ["Raw signal", "Raw signal", "Relative reflectance (ratio)"],
        ["#1767ad", "#d57b22", "#138266"]):
        pixels = data.reshape(len(wavelengths), -1)
        pixels = np.where(np.isfinite(pixels), pixels, np.nan)
        mean = np.nanmean(pixels, axis=1)
        lo, hi = np.nanpercentile(pixels, [5, 95], axis=1)
        stats.append(mean)
        ax.plot(wavelengths, pixels[:,ids], color=color, alpha=.035, linewidth=.5)
        ax.fill_between(wavelengths, lo, hi, color=color, alpha=.18, label="5th–95th percentile (all pixels)")
        ax.plot(wavelengths, mean, color=color, linewidth=2.5, label="Mean (all pixels)")
        ax.set(title=title, xlabel="Wavelength (nm)", ylabel=ylabel)
        ax.grid(alpha=.2)
        if data is ratio:
            # Keep the central distribution visible; extreme ratios are not discarded.
            ax.set_ylim(0, 1.15 * max(float(np.nanmax(hi)), float(np.nanmax(mean))))
            ax.text(.02,.04,"Display zoomed; extreme ratios extend above axis",transform=ax.transAxes,fontsize=8,color="#555")
        ax.legend(fontsize=8)
    ax=axes[1,1]
    ax.plot(wavelengths, stats[0],label="Sample",color="#1767ad",linewidth=2.5)
    ax.plot(wavelengths,stats[1],label="Reference",color="#d57b22",linewidth=2.5)
    ax.set(title="Sample vs reference · entire cube",xlabel="Wavelength (nm)",ylabel="Mean raw signal")
    ax.legend(); ax.grid(alpha=.2)
    fig.suptitle(f"HERA SWIR • Full cube spectra  |  {sample.shape[2]} × {sample.shape[1]} pixels  |  {len(wavelengths)} bands",fontsize=15,fontweight="bold")
    fig.savefig(output or sample_path.parent/"HERA_Full_Cube_Plots.png",dpi=170)
    return fig


if __name__ == "__main__":
    plot_cubes()
    plt.show()
