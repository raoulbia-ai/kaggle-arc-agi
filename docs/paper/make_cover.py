"""Cover image for the paper-track writeup. Numbers: local trio (journal 2026-09-17 09:21) and squeeze run (17:20)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
SURF="#fcfcfb"; INK="#0b0b0b"; INK2="#52514e"; MUTED="#898781"; BLUE="#2a78d6"; GRID="#e6e5e1"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13})
fig,axes=plt.subplots(1,2,figsize=(12.8,6.4),dpi=150,gridspec_kw={"width_ratios":[3,2],"wspace":0.22})
fig.patch.set_facecolor(SURF)
def bars(ax,labels,vals,fmt,ymax,title,sub):
    ax.set_facecolor(SURF); xs=range(len(vals)); w=0.46
    for x,v in zip(xs,vals):
        ax.bar(x,v,width=w,color=BLUE,edgecolor="none",zorder=3)
        ax.text(x,v+ymax*0.025,fmt(v),ha="center",va="bottom",color=INK,fontsize=17,fontweight="bold")
    ax.set_xlim(-0.6,len(vals)-0.4); ax.set_ylim(0,ymax); ax.set_xticks(list(xs)); ax.set_xticklabels(labels,color=INK2,fontsize=12.5)
    ax.set_yticks([]); ax.tick_params(length=0)
    for s in ("top","right","left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title(title,loc="left",color=INK,fontsize=14.5,fontweight="bold",pad=30)
    ax.text(0,1.035,sub,transform=ax.transAxes,color=INK2,fontsize=12,va="bottom")
bars(axes[0],["Forget everything\n(original player)","Keep knowledge,\ndrop the plan","Keep everything"],[56,10,88],lambda v:f"{v}%",108,
     "After dying: how often is the fatal move repeated at once?","Same AI, same 10 games, measured on our own machine; three rules for the notebook")
bars(axes[1],["Roomy\nmemory","Cramped like\nthe contest machine"],[18,11],lambda v:f"{v} levels",22,
     "Games stuck in a queue lose levels","Same player, same games, same 5 hours")
fig.suptitle("What should a game-playing AI forget when it dies?",x=0.055,y=0.985,ha="left",color=INK,fontsize=22,fontweight="bold")
fig.text(0.055,0.025,"ARC-AGI-3 · Duck harness (Tufa Labs) + Qwen3.8-Flash-Next (keithtyser recipe) · measurements: ours",color=MUTED,fontsize=11)
fig.subplots_adjust(left=0.055,right=0.975,top=0.74,bottom=0.17)
fig.savefig("docs/paper/2026-09-17_cover.png",facecolor=SURF); print("saved")
