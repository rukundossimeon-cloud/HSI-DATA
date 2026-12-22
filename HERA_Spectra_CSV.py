"""HERA ENVI spectrum exporter for Python 3.12 (NumPy, pandas, matplotlib, Tk).
Choose sample, optional white and dark-reference HDR files; drag ROIs and save CSV.
"""
from pathlib import Path
import re
import json
import numpy as np
import pandas as pd

DTYPES = {1:"u1", 2:"i2", 3:"i4", 4:"f4", 5:"f8", 12:"u2", 13:"u4", 14:"i8", 15:"u8"}


def load_envi(header):
    header = Path(header)
    contents = header.read_text(encoding="utf-8-sig", errors="replace")
    meta = {m[0].strip().lower(): m[1].strip().strip("{}").strip()
            for m in re.findall(r"^\s*([^=\n]+?)\s*=\s*(\{[^}]*\}|[^\r\n]*)", contents, re.M)}
    h,w,b = (int(meta[k]) for k in ("lines","samples","bands"))
    offset = int(meta.get("header offset", 0))
    dtype = np.dtype((">" if int(meta.get("byte order",0)) else "<") + DTYPES[int(meta["data type"])])
    interleave = meta.get("interleave","bsq").lower()
    candidates = [header.parent / meta["data file"]] if "data file" in meta else []
    candidates += [header.with_suffix(""), header.with_suffix(".raw"), header.with_suffix(".img"),
                   header.with_suffix(".dat"), header.with_suffix(".bin")]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"No binary file matching {header.name}. Keep the HDR and raw file together.")
    expected = offset+h*w*b*dtype.itemsize
    if path.stat().st_size < expected:
        raise ValueError(f"{path.name} is too short: expected {expected:,} bytes.")
    shapes = {"bsq":(b,h,w),"bil":(h,b,w),"bip":(h,w,b)}
    raw = np.memmap(path,mode="r",dtype=dtype,offset=offset,shape=shapes[interleave])
    cube = raw.transpose(1,2,0) if interleave=="bsq" else raw.transpose(0,2,1) if interleave=="bil" else raw
    wave = np.array([float(x.strip()) for x in meta["wavelength"].split(",")])
    if len(wave)!=b:
        raise ValueError("Wavelength count does not match number of bands.")
    if meta.get("wavelength units","").lower() in ("micrometers","microns","um","µm"):
        wave *= 1000
    return cube, wave


def corrected(sample, white=None, dark=None):
    arr = np.array(sample,dtype=np.float32,copy=True)
    if dark is not None:
        arr -= dark
    if white is not None:
        den = np.array(white,dtype=np.float32,copy=True)
        if dark is not None:
            den -= dark
        valid = np.isfinite(den) & (den>0)
        np.divide(arr,den,out=arr,where=valid)
        arr[~valid] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr


def mean_spectrum(cube, roi):
    x1,y1,x2,y2=roi
    return np.nanmean(cube[y1:y2,x1:x2],axis=(0,1))


def export_csv(cube,wave,rois,folder,prefix,mode,source_paths,block_size=4,target=250):
    folder=Path(folder)
    cols=[f"{x:g}" for x in wave]
    means=[]; blocks=[]; long={"Wavelength_nm":wave}
    metadata=[]
    rng=np.random.default_rng(42)
    for i,(label,roi) in enumerate(rois,1):
        x1,y1,x2,y2=roi
        region=cube[y1:y2,x1:x2]
        mean=mean_spectrum(cube,roi)
        means.append([i,label,*mean])
        long[f"{i}_{label}"]=mean
        h,w,b=region.shape
        # Non-overlapping spatial blocks; no random pixel duplication.
        hh,ww=(h//block_size)*block_size,(w//block_size)*block_size
        if hh and ww:
            reshaped=region[:hh,:ww].reshape(hh//block_size,block_size,ww//block_size,block_size,b)
            values=np.nanmean(reshaped,axis=(1,3)).reshape(-1,b)
            rr,cc=np.indices((hh//block_size,ww//block_size))
            coords=np.column_stack((y1+rr.ravel()*block_size,x1+cc.ravel()*block_size))
            valid=np.isfinite(values).all(axis=1)
            values,coords=values[valid],coords[valid]
            if len(values)>target:
                ix=rng.choice(len(values),target,replace=False)
                values,coords=values[ix],coords[ix]
            blocks.extend([[i,int(r),int(c),*v,label] for v,(r,c) in zip(values,coords)])
        metadata.append({"roi_id":i,"label":label,"x1":x1,"y1":y1,"x2_exclusive":x2,"y2_exclusive":y2})
    files={
      "mean":folder/f"{prefix}_ROI_mean.csv",
      "spectra":folder/f"{prefix}_spectra.csv",
      "training":folder/f"{prefix}_training.csv",
      "metadata":folder/f"{prefix}_metadata.json"
    }
    if any(p.exists() for p in files.values()):
        raise FileExistsError("Output already exists. Choose a different filename prefix.")
    pd.DataFrame(means,columns=["roi_id","label",*cols]).to_csv(files["mean"],index=False)
    pd.DataFrame(long).to_csv(files["spectra"],index=False)
    pd.DataFrame(blocks,columns=["roi_id","block_row","block_col",*cols,"label"]).to_csv(files["training"],index=False)
    files["metadata"].write_text(json.dumps({"mode":mode,"source_files":source_paths,"block_size":block_size,
        "max_blocks_per_roi":target,"roi_bounds":metadata,"wavelength_units":"nm",
        "note":"Training CSV has spatial metadata; exclude roi_id, block_row and block_col from ML features."},indent=2),encoding="utf-8")
    return files,len(blocks)


def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.widgets import RectangleSelector
    from matplotlib.patches import Rectangle

    root=tk.Tk()
    root.withdraw()
    def pick(title,initial=None):
        return filedialog.askopenfilename(parent=root,title=title,initialdir=initial,
                                         filetypes=[("ENVI header","*.hdr"),("All files","*.*")])
    sample_path=pick("Select SAMPLE .hdr")
    if not sample_path:
        root.destroy(); return
    folder=Path(sample_path).parent
    white_path=pick("Select WHITE REFERENCE .hdr (Cancel for raw intensity)",folder)
    dark_path=pick("Select DARK .hdr, if available (otherwise Cancel)",folder) if white_path else ""
    try:
        sample,wave=load_envi(sample_path)
        def matched(path):
            if not path: return None
            a,w=load_envi(path)
            if a.shape!=sample.shape or not np.allclose(w,wave):
                raise ValueError("Sample and reference dimensions or wavelength bands differ.")
            return a
        white,dark=matched(white_path),matched(dark_path)
        cube=corrected(sample,white,dark)
    except Exception as e:
        messagebox.showerror("Could not load ENVI files",str(e),parent=root); root.destroy(); return
    mode="Raw intensity" if white is None else ("Relative reflectance (dark corrected)" if dark is not None else "Sample / white (no dark correction)")
    root.deiconify(); root.title("HERA | Spectra CSV Exporter"); root.geometry("1160x720")
    tk.Label(root,text=Path(sample_path).name+"  |  "+mode,font=("Segoe UI",13,"bold"),pady=10).pack()
    status=tk.StringVar(value="Drag a rectangle over a material, then enter its label. Repeat for each area.")
    tk.Label(root,textvariable=status,anchor="w",padx=12,pady=6).pack(fill="x")
    fig=Figure(figsize=(11,5),dpi=100)
    ax,spec=fig.subplots(1,2)
    fig.subplots_adjust(left=.06,right=.97,bottom=.13,top=.91,wspace=.28)
    preview=np.nanmean(cube,axis=2)
    def limits(img):
        f=img[np.isfinite(img)]
        if not f.size: return 0,1
        low,high=np.percentile(f,[2,98])
        return low, max(high,low+1e-10)
    lo,hi=limits(preview)
    im=ax.imshow(preview,cmap="gray",vmin=lo,vmax=hi,origin="upper")
    ax.set_title("Band-average image"); ax.set_xlabel("Column (pixel)"); ax.set_ylabel("Row (pixel)")
    canvas=FigureCanvasTkAgg(fig,master=root); canvas.get_tk_widget().pack(fill="both",expand=True)
    toolbar=tk.Frame(root,padx=12,pady=8); toolbar.pack(fill="x")
    rois=[]; marks=[]
    palette=["#E69F00","#56B4E9","#009E73","#CC79A7","#F0E442","#D55E00","#0072B2"]
    def redraw():
        spec.clear()
        for i,(name,roi) in enumerate(rois):
            spec.plot(wave,mean_spectrum(cube,roi),label=f"{i+1}: {name}",color=palette[i%len(palette)])
        spec.set_title("Selected mean spectra"); spec.set_xlabel("Wavelength (nm)"); spec.set_ylabel(mode)
        spec.grid(alpha=.2)
        if rois: spec.legend(fontsize=8)
        status.set(f"{len(rois)} ROI(s) selected. Drag another rectangle or export CSV.")
        canvas.draw_idle()
    def onselect(a,b):
        if None in (a.xdata,b.xdata,a.ydata,b.ydata): return
        x1=max(0,int(np.floor(min(a.xdata,b.xdata)+.5)))
        x2=min(cube.shape[1],int(np.ceil(max(a.xdata,b.xdata)+.5)))
        y1=max(0,int(np.floor(min(a.ydata,b.ydata)+.5)))
        y2=min(cube.shape[0],int(np.ceil(max(a.ydata,b.ydata)+.5)))
        if x2-x1<2 or y2-y1<2: return
        name=simpledialog.askstring("Material label","Enter material name (e.g. PET, HDPE, PP):",parent=root)
        if not name or not name.strip(): return
        name=name.strip()
        i=len(rois); color=palette[i%len(palette)]
        rois.append((name,(x1,y1,x2,y2)))
        rect=Rectangle((x1-.5,y1-.5),x2-x1,y2-y1,edgecolor=color,facecolor="none",linewidth=2)
        ax.add_patch(rect); txt=ax.text(x1,y1-3,f"{i+1}: {name}",color=color,fontsize=8,
                                      bbox={"facecolor":"black","alpha":.6,"pad":1,"edgecolor":"none"})
        marks.append((rect,txt)); redraw()
    selector=RectangleSelector(ax,onselect,useblit=False,button=[1],minspanx=2,minspany=2,spancoords="data",interactive=False)
    def undo():
        if rois:
            rois.pop()
            for art in marks.pop(): art.remove()
            redraw()
    def save():
        if not rois:
            messagebox.showinfo("Select a region","Drag at least one labelled rectangle first.",parent=root); return
        selected=filedialog.asksaveasfilename(parent=root,title="Choose output filename prefix",initialdir=folder,
             initialfile=Path(sample_path).stem+"_HSI",defaultextension=".csv",filetypes=[("CSV","*.csv")])
        if not selected: return
        p=Path(selected)
        try:
            files,n=export_csv(cube,wave,rois,p.parent,p.stem,mode,
                              {"sample":sample_path,"white":white_path,"dark":dark_path})
            messagebox.showinfo("Saved",f"Saved {len(rois)} ROI mean spectra and {n} 4×4 training spectra.\n\n"+
                                "\n".join(x.name for x in files.values()),parent=root)
        except Exception as ex: messagebox.showerror("Export failed",str(ex),parent=root)
    def band_change(value):
        i=int(value)
        img=preview if i<0 else cube[:,:,i]
        im.set_data(img); im.set_clim(*limits(img))
        ax.set_title("Band-average image" if i<0 else f"{wave[i]:g} nm")
        canvas.draw_idle()
    tk.Button(toolbar,text="Undo last ROI",command=undo,padx=12).pack(side="left")
    tk.Button(toolbar,text="Export CSV",command=save,bg="#166534",fg="white",padx=18).pack(side="right")
    tk.Label(toolbar,text="Preview band (-1 = average)").pack(side="left",padx=8)
    slider=tk.Scale(toolbar,from_=-1,to=len(wave)-1,orient="horizontal",length=280,command=band_change)
    slider.set(-1); slider.pack(side="left")
    redraw()
    root.mainloop()


if __name__=="__main__":
    main()
