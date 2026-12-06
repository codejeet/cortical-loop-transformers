"""Render the manuscript figures from evidence.json. Run with Python, Matplotlib and CairoSVG."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from cortical_plates import main as render_cortical_plates

ROOT = Path(__file__).resolve().parent
GROUP = json.loads((ROOT / "evidence.json").read_text())
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
ink, grey, teal, rose, grid = "#142e37", "#506771", "#007f77", "#bd5339", "#d7e3e0"
plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","text.color":ink,"axes.labelcolor":ink,
                     "xtick.color":grey,"ytick.color":grey,"pdf.fonttype":42,"axes.edgecolor":grid,
                     "axes.spines.top":False,"axes.spines.right":False})
def output(fig, name):
    fig.savefig(OUT / (name + ".pdf"),bbox_inches="tight",pad_inches=.09)
    plt.close(fig)
def arrow(ax, a,b, color=grey, curve=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=10,linewidth=1.2,
                                 connectionstyle=f"arc3,rad={curve}",color=color,zorder=1))
def box(ax, x,y,w,h,line1,line2="", color=ink, fill="#eef3f1"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.05,rounding_size=.10",fc=fill,ec=color,lw=.95))
    ax.text(x+w/2,y+h*(.63 if line2 else .5),line1,ha="center",va="center",weight="bold",fontsize=9,color=color)
    if line2: ax.text(x+w/2,y+h*.27,line2,ha="center",va="center",fontsize=8,color=grey)

fig,ax=plt.subplots(figsize=(9,3.4))
ax.set(xlim=(0,14),ylim=(-.1,5.45));ax.axis("off")
box(ax,.12,2,2.1,1.05,"Shared input","state + anchor")
box(ax,3.15,4.45,3.4,.75,"Two trunk blocks","Pre-Norm residual",fill="#deebe8")
box(ax,7.62,1.33,2.42,1.05,"Lateral mixer","10 Sinkhorn steps",teal,"#e1f1eb")
box(ax,10.73,1.33,2.61,1.05,"Softmax gates","weighted writeback",rose,"#f6e9e2")
box(ax,10.73,4.45,2.61,.75,"Next trunk state","residual sum",fill="#deebe8")
arrow(ax,(2.28,2.80),(3.12,4.81));arrow(ax,(6.62,4.82),(10.67,4.82))
arrow(ax,(10.1,1.85),(10.67,1.85));arrow(ax,(12.03,2.42),(12.03,4.40),rose)
ys=[3.66,2.85,2.04,1.23]
for i,y in enumerate(ys):
    m=[1,1,2,2][i]
    box(ax,3.2,y-.30,3.29,.57,f"Column {i}    ·    {m} local step"+("s" if m>1 else ""),color=teal,fill="#f1f7f3")
    arrow(ax,(2.29,2.50),(3.10,y));arrow(ax,(6.54,y),(7.56,1.78+.16*(2-i)),teal)
ax.plot([8.82,8.82,4.82],[1.24,.40,.40],color=teal,lw=1,ls='--')
arrow(ax,(4.82,.40),(4.82,.89),teal)
ax.text(6.82,.12,"mixed memory + peer discrepancy for the next tick",ha="center",fontsize=8,color=teal)
ax.text(.12,5.08,"ONE OUTER TICK",fontsize=8,weight="bold",color=grey)
output(fig,"outer-tick")

fig, axes = plt.subplots(1,2,figsize=(9,3.3),gridspec_kw={"width_ratios":[1.24,1]})
fig.subplots_adjust(wspace=.34)
a,b=axes
def gridaxis(ax):
    ax.grid(axis="y",color=grid,lw=.7);ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
for key,lab,col,marker in [("cclt_v4","CCLT-v4",teal,"o"),("loop1d","Single loop",rose,"s")]:
    vals=GROUP["sudoku"][key];ts=list(map(int,vals))
    a.plot(ts,[vals[str(t)]["ood"]/256*100 for t in ts],color=col,label=lab,marker=marker,lw=2.3,ms=4.5)
base=GROUP["sudoku"]["standard"]["1"]["ood"]/256*100
a.axhline(base,c=grey,ls=":",lw=1.6,label="Fixed depth")
a.set_xscale("log",base=2);a.set_xticks([2,4,8,16,32,64],["2","4","8","16","32","64"])
a.set(ylim=(-3,82),yticks=[0,20,40,60,80],xlabel="Outer ticks (log scale)",ylabel="Exact boards (%)")
a.legend(loc="upper center",bbox_to_anchor=(.49,-.27),ncol=3,frameon=False,fontsize=8,handlelength=1.4)
a.set_title("Hard 9 × 9 Sudoku",loc="left",fontsize=12,weight="bold",pad=10)
gridaxis(a)
labs=list(GROUP["ablations"]);nums=[GROUP["ablations"][l]["8"]/256*100 for l in labs]
b.barh(range(4),nums,color=[teal,"#80a79b","#80a79b","#80a79b"],height=.54)
b.set(yticks=range(4),yticklabels=labs,xlim=(0,105),xticks=[0,25,50,75,100],xlabel="Exact boards (%)")
for i,v in enumerate(nums):b.text(v+1,i,f"{v:.1f}",va="center",fontsize=8)
b.invert_yaxis();b.tick_params(length=0);b.spines["left"].set_visible(False)
b.set_title("6 × 6 ablations at eight ticks",loc="left",fontsize=12,weight="bold",pad=10)
output(fig,"puzzles")

fig,ax=plt.subplots(figsize=(8.8,3.65))
keys=["state_id","dag_id","rot3d_id","spartqa","analogy_id","bb_analogy","arc_chal"]
values=np.array([[(GROUP["lesions"][k]["masked"][i]-GROUP["lesions"][k]["intact"])*100 for k in keys] for i in range(8)])
cmap=LinearSegmentedColormap.from_list("change",[rose,"#fcf6ed",teal])
ax.imshow(values,aspect="auto",cmap=cmap,norm=TwoSlopeNorm(vmin=-100,vcenter=0,vmax=20))
for i in range(8):
    for j in range(7):
        v=values[i,j];ax.text(j,i,f"{v:+.1f}" if abs(v)>.05 else "0.0",ha="center",va="center",fontsize=8,
                               color="white" if v < -60 or v > 13 else ink)
ax.set_xticks(range(7),["State\ntracking","Modular\nDAG","3D\nrotation","SpartQA","Procedural\nanalogy","BIG-Bench\nanalogy","ARC-\nChallenge"])
ax.xaxis.tick_top();ax.set_yticks(range(8),["A   Kimi","B   Code","C   FABLE.5","D   Math","E   Tool use","F   Spatial","G   Analogy","H   ARC"])
ax.tick_params(length=0,pad=5);ax.spines[:].set_visible(False)
ax.set_xlabel("Change in exact accuracy after masking a lobe (percentage points)",labelpad=10)
output(fig,"lobe-lesions")

render_cortical_plates()
