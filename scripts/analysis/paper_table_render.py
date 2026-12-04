import json, math, sys
D=json.load(open(sys.argv[1])); res=D["res"]
cols=["SC","SCH","SCH-egof","SCH-egof-id"]
order=["IDM","AIM/FCFS (rule)","Fixed-time light (rule)","IPPO","MAPPO","VDN","QMIX","Central PPO (global)","Uncompressed (own+global)","VDN-full (own+global)",
       "VDN-priv (all cars' states)","CommNet","TarMAC","Direct per-car commands (E2)","COPA-style coach, K = 4 (E3)","MAPS, PPO (paper method, fixed)","MAPS-Q, shuffled z (control)","MAPS-Q, frozen random Master (control)","MAPS-Q, z = 0 (control)","MAPS-Q (ours)"]
# rank: best / second-best per (col, metric); exclude the z=0 control and privileged oracle-like arm from ranking? keep all learned + IDM
rank={}
for c in cols:
    for m,hi in ((0,True),(1,False),(2,False)):
        vals=sorted({round(res[r][c]["mean"][m]*(100 if m<2 else 1),0 if m<2 else 1) for r in order if r in res and c in res[r]}, reverse=hi)
        rank[(c,m)]=vals[:2]
def cell(r,c,m,fmt):
    if r not in res or c not in res[r]: return "–",""
    x=res[r][c]; k=100 if m<2 else 1; mu=x["mean"][m]*k; sd=x["sd"][m]*k
    mur=round(mu,0 if m<2 else 1)
    s=(f"{mu:.0f}" if m<2 else f"{mu:.1f}") + ("" if (sd!=sd) else (f" ± {sd:.0f}" if m<2 else f" ± {sd:.1f}"))
    t="best" if mur==rank[(c,m)][0] else ("second" if len(rank[(c,m)])>1 and mur==rank[(c,m)][1] else "")
    return s,t
md=["| Approach | SC SR ↑ | SC Coll. ↓ | SC ATT ↓ | SCH SR ↑ | SCH Coll. ↓ | SCH ATT ↓ | SCH-egof* SR ↑ | SCH-egof* Coll. ↓ | SCH-egof* ATT ↓ | SCH-egof† SR ↑ | SCH-egof† Coll. ↓ | SCH-egof† ATT ↓ |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
tex=[r"\begin{tabular}{l ccc ccc ccc ccc}", r"\toprule",
     r" & \multicolumn{3}{c}{SC (held-out)} & \multicolumn{3}{c}{SCH (held-out)} & \multicolumn{3}{c}{SCH-egof$^{*}$ (val)} & \multicolumn{3}{c}{SCH-egof$^{\dagger}$ (held-out)} \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
     r"Approach & $SR\uparrow$ & Coll.$\downarrow$ & $ATT\downarrow$ & $SR\uparrow$ & Coll.$\downarrow$ & $ATT\downarrow$ & $SR\uparrow$ & Coll.$\downarrow$ & $ATT\downarrow$ & $SR\uparrow$ & Coll.$\downarrow$ & $ATT\downarrow$ \\", r"\midrule"]
for r in order:
    if r not in res: continue
    if r=="MAPS-Q (ours)": tex.append(r"\midrule")
    mrow=[r.replace("(ours)","**(ours)**") if False else r]; trow=[r.replace("±","$\\pm$")]
    for c in cols:
        for m in range(3):
            s,t=cell(r,c,m,None)
            mrow.append(f"**{s}**" if t=="best" else (f"<u>{s}</u>" if t=="second" else s))
            ts=s.replace("±",r"$\pm$").replace("–","--")
            trow.append(r"\textbf{"+ts+"}" if t=="best" else (r"\underline{"+ts+"}" if t=="second" else ts))
    md.append("| "+" | ".join(mrow)+" |"); tex.append(" & ".join(trow)+r" \\")
tex+= [r"\bottomrule", r"\end{tabular}"]
n={c:{r:res[r][c]["n"] for r in order if r in res and c in res[r]} for c in cols}
open(sys.argv[2],"w").write("\n".join(md)+"\n"); open(sys.argv[3],"w").write("\n".join(tex)+"\n")
print("\n".join(md)); print(json.dumps(n))
