import glob, json, os, sys
import numpy as np, pandas as pd
R="/Users/gil/PycharmProjects/RL-mq/results"; SB="/Users/gil/PycharmProjects/RL-sb/results"; S=sys.argv[1]
def seeds(pattern):
    out=[]
    for d in sorted(glob.glob(pattern)):
        p=os.path.join(d,"episodes.csv")
        if not os.path.exists(p): continue
        e=pd.read_csv(p)
        sr=e.success.mean(); col=e.collision.mean()
        att=[]
        for _,r in e[e.success==1].iterrows():
            v=json.loads(str(r.per_vehicle_arrival_step).replace("None","null").replace("nan","null"))
            att+= [x for x in v if x is not None]
        out.append((sr,col,np.mean(att) if att else np.nan, len(e)))
    return out
COLS={
 "SC": {"split":"eval_id (held-out configs), P2/P5", "rows":{
   "IDM": f"{SB}/P2/F/idm/seed_*/eval_id_trained",
   "AIM/FCFS (rule)": f"{R}/E5/fcfs/SC/eval_id",
   "Fixed-time light (rule)": f"{R}/E5/traffic_light/SC/eval_id",
   "IPPO": f"{R}/P5/F4/ippo/seed_*/eval_id_trained",
   "MAPPO": f"{R}/P5/F4/mappo/seed_*/eval_id_trained",
   "VDN": f"{R}/P5/F4/vdn/seed_*/eval_id_trained",
   "QMIX": f"{R}/P5/F4/qmix/seed_*/eval_id_trained",
   "Central PPO (global)": f"{R}/P5/F4/central_ppo/seed_*/eval_id_trained",
   "Uncompressed (own+global)": f"{R}/P5/F4/uncompressed/seed_*/eval_id_trained",
   "VDN-full (own+global)": f"{R}/P5/F4/vdn_full/seed_*/eval_id_trained",
   "MAPS, PPO (paper method, fixed)": f"{R}/P5/F4/maps_v2/seed_*/eval_id_trained",
   "MAPS-Q, z = 0 (control)": f"{R}/P5/F4/maps_q3_zero_z/seed_*/eval_id_trained",
   "MAPS-Q (ours)": f"{R}/P5/F4/maps_q3/seed_*/eval_id_trained"}},
 "SCH": {"split":"eval_id (held-out configs), P6", "rows":{
   "IDM": f"{R}/IDM_SCH/seed_*/eval_id_trained",
   "AIM/FCFS (rule)": f"{R}/E5/fcfs/SCH/eval_id",
   "Fixed-time light (rule)": f"{R}/E5/traffic_light/SCH/eval_id",
   "IPPO": f"{R}/P6/SCH/ippo/seed_*/eval_id_trained",
   "MAPPO": f"{R}/P6/SCH/mappo/seed_*/eval_id_trained",
   "VDN": f"{R}/P6/SCH/vdn/seed_*/eval_id_trained",
   "QMIX": f"{R}/P6/SCH/qmix/seed_*/eval_id_trained",
   "Central PPO (global)": f"{R}/P6/SCH/central_ppo/seed_*/eval_id_trained",
   "Uncompressed (own+global)": f"{R}/P6/SCH/uncompressed/seed_*/eval_id_trained",
   "VDN-full (own+global)": f"{R}/P6/SCH/vdn_full/seed_*/eval_id_trained",
   "MAPS-Q, z = 0 (control)": f"{R}/P6/SCH/maps_q3_zero_z/seed_*/eval_id_trained",
   "MAPS-Q (ours)": f"{R}/P6/SCH/maps_q3/seed_*/eval_id_trained"}},
 "SCH-egof": {"split":"eval_val (selection, exploratory), P9", "rows":{
   "IDM": f"{R}/IDM_SCH/seed_*/eval_val_trained",
   "VDN": f"{R}/P9/L/SCH/vdn/seed_*/eval_val_trained",
   "VDN-full (own+global)": f"{R}/P9/S/SCH/vdn_full/seed_*/eval_val_trained",
   "VDN-priv (all cars' states)": f"{R}/P9/L/SCH/vdn_priv/seed_*/eval_val_trained",
   "CommNet": f"{R}/P9/S/SCH/commnet/seed_*/eval_val_trained",
   "TarMAC": f"{R}/P9/S/SCH/tarmac/seed_*/eval_val_trained",
   "MAPS-Q, z = 0 (control)": f"{R}/P9/S/SCH/C_zero_z/seed_*/eval_val_trained",
   "Direct per-car commands (E2)": f"{R}/E23/E2_cmd/seed_*/eval_val_trained",
   "COPA-style coach, K = 4 (E3)": f"{R}/E23/E3_copa_k4/seed_*/eval_val_trained",
   "MAPS-Q (ours)": f"{R}/P9/S/SCH/M2_plain/seed_*/eval_val_trained"}},
 "SCH-egof-id": {"split":"eval_id (held-out configs), P10 confirmation; SCH chosen post hoc", "rows":{
   "IDM": f"{R}/IDM_SCH/seed_*/eval_id_trained",
   "AIM/FCFS (rule)": f"{R}/E5/fcfs/SCH/eval_id",   # E5: rules ignore the obs frame
   "Fixed-time light (rule)": f"{R}/E5/traffic_light/SCH/eval_id",
   "VDN": f"{R}/P10/vdn/seed_*/eval_id_trained",
   "VDN-full (own+global)": f"{R}/P10/vdn_full/seed_*/eval_id_trained",
   "VDN-priv (all cars' states)": f"{R}/P10/vdn_priv/seed_*/eval_id_trained",
   "TarMAC": f"{R}/P10/tarmac/seed_*/eval_id_trained",
   "MAPS-Q, shuffled z (control)": f"{R}/P10/C_shuffled/seed_*/eval_id_trained",
   "MAPS-Q, frozen random Master (control)": f"{R}/P10/C_randproj/seed_*/eval_id_trained",
   "MAPS-Q, z = 0 (control)": f"{R}/P10/C_zero_z/seed_*/eval_id_trained",
   "MAPS-Q (ours)": f"{R}/P10/M2_plain/seed_*/eval_id_trained"}},
}
res={}
for c,spec in COLS.items():
    for row,pat in spec["rows"].items():
        v=seeds(pat)
        if not v: print("MISSING",c,row,pat); continue
        a=np.array([x[:3] for x in v],float)
        sd=np.nanstd(a,0,ddof=1) if len(a)>1 else np.full(3,np.nan)
        res.setdefault(row,{})[c]={"n":len(a),"eps":v[0][3],"mean":np.nanmean(a,0).tolist(),"sd":sd.tolist()}
json.dump({"cols":{c:s["split"] for c,s in COLS.items()},"res":res},open(f"{S}/paper_table.json","w"),indent=1)
for row,d in res.items():
    print(f"{row:34s}", " | ".join(f"{c}: SR {100*x['mean'][0]:.0f}±{100*x['sd'][0]:.0f} C {100*x['mean'][1]:.0f}±{100*x['sd'][1]:.0f} ATT {x['mean'][2]:.1f}±{x['sd'][2]:.1f} n={x['n']} eps={x['eps']}" for c,x in d.items()))
