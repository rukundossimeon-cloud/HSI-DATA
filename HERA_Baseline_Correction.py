"""Full-cube baseline correction by upper-continuum removal.
Place this file beside the HERA sample and reference ENVI files.
"""
from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt

FOLDER=Path(__file__).resolve().parent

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


def upper_continuum(x,y):
    # Monotone upper convex hull. Interpolate between hull vertices.
    vertices=[]
    for i in range(len(x)):
        while len(vertices)>=2:
            a,b=vertices[-2:]
            left=(y[b]-y[a])/(x[b]-x[a])
            right=(y[i]-y[b])/(x[i]-x[b])
            if left>right:
                break
            vertices.pop()
        vertices.append(i)
    return np.interp(x,x[vertices],y[vertices])


def plot_baseline(sample_path,reference_path,output):
    sample,w=read_cube(sample_path)
    ref,v=read_cube(reference_path)
    if sample.shape!=ref.shape or not np.array_equal(w,v):
        raise ValueError("Cube dimensions or wavelengths differ.")
    ratio=np.full(sample.shape,np.nan,dtype=np.float32)
    np.divide(sample,ref,out=ratio,where=(ref>0)&np.isfinite(ref)&np.isfinite(sample))
    ratio[~np.isfinite(ratio)]=np.nan
    mean=np.nanmean(ratio,axis=(1,2))
    median=np.nanmedian(ratio,axis=(1,2))
    # Exploratory band cut: avoid large low-reference ratio excursions near 900 nm.
    keep=(w>=1000)&(w<=1700)
    x=w[keep]; y=mean[keep]
    baseline=upper_continuum(x,y)
    depth=1-y/baseline
    fig,axes=plt.subplots(3,1,figsize=(10,10),constrained_layout=True)
    ax=axes[0]; ax.plot(w,mean,color="#1767ad",lw=2.3,label="Mean of all pixels")
    ax.plot(w,median,color="#7d8590",lw=1.5,ls="--",label="Median of all pixels")
    ax.axvspan(w[0],1000,color="#d97706",alpha=.14,label="Excluded from baseline fit")
    ax.set(title="Before correction | full wavelength range",ylabel="Sample / reference")
    ax.legend(loc="upper right",fontsize=9)
    ax=axes[1]; ax.plot(x,y,color="#1767ad",lw=2.3,label="Mean ratio")
    ax.plot(x,baseline,color="#c35719",ls="--",lw=2,label="Upper continuum baseline")
    ax.fill_between(x,y,baseline,color="#d97706",alpha=.13)
    ax.set(title="Baseline estimation | 1000–1700 nm",ylabel="Sample / reference"); ax.legend(fontsize=9)
    ax=axes[2]; ax.plot(x,depth,color="#087e72",lw=2.4)
    ax.axhline(0,color="#555",lw=.8); ax.fill_between(x,0,depth,color="#087e72",alpha=.14)
    ax.set(title="After correction | continuum-removed absorption depth",ylabel="1 − ratio / baseline")
    for ax in axes:
        ax.set_xlabel("Wavelength (nm)"); ax.grid(alpha=.2)
    fig.suptitle(f"HERA SWIR • Baseline correction of full-cube mean spectrum\n{sample.shape[1]*sample.shape[2]:,} pixels | no ROI selection",fontweight="bold",fontsize=15)
    fig.savefig(output,dpi=175)
    assert np.all(baseline>=y-1e-10) and np.isfinite(depth).all()
    return fig

if __name__=="__main__":
    plot_baseline(FOLDER/"SAMPLE-REAL_raw.hdr",FOLDER/"REFERNCE-REAL_raw.hdr",FOLDER/"HERA_Baseline_Correction.png")
    plt.show()
