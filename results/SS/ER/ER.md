# ER: evaluation-only conditions, final models, success % [95% seed bootstrap]

| cars | method | condition | success | seeds |
|---|---|---|---|---|
| 8 | q_both | none | 93.9 [91.6, 96.0] | 10 |
| 8 | q_both | dyn50 | 92.6 [89.8, 95.1] | 10 |
| 8 | q_both | lat1 | 88.9 [84.6, 92.8] | 10 |
| 8 | q_both | lat2 | 81.7 [76.4, 87.3] | 10 |
| 8 | q_both | loss25 | 91.3 [88.8, 93.8] | 10 |
| 8 | q_both | loss50 | 88.4 [85.4, 91.5] | 10 |
| 8 | qmix | none | 83.9 [78.0, 89.8] | 5 |
| 8 | qmix | dyn50 | 81.1 [74.4, 88.9] | 5 |
| 10 | q_both | none | 93.7 [92.0, 95.1] | 30 |
| 10 | q_both | dyn50 | 93.4 [92.3, 94.4] | 30 |
| 10 | qmix | none | 86.3 [83.4, 88.9] | 30 |
| 10 | qmix | dyn50 | 84.7 [82.1, 87.1] | 30 |
| 12 | q_both | none | 89.0 [87.5, 90.3] | 20 |
| 12 | q_both | dyn50 | 88.9 [87.2, 90.5] | 20 |
| 12 | q_both | lat1 | 83.2 [81.1, 85.3] | 20 |
| 12 | q_both | lat2 | 77.7 [74.8, 80.3] | 20 |
| 12 | q_both | loss25 | 87.8 [86.3, 89.4] | 20 |
| 12 | q_both | loss50 | 83.3 [81.3, 85.2] | 20 |
| 12 | qmix | none | 81.8 [79.5, 83.9] | 20 |
| 12 | qmix | dyn50 | 79.0 [76.4, 81.5] | 20 |

## Collisions
```
{
 "8/q_both/taxonomy": {
  "collisions": 97,
  "turns": {
   "left+right": 0.34,
   "left+straight": 0.196,
   "right+straight": 0.155,
   "right+right": 0.124,
   "left+left": 0.113,
   "straight+straight": 0.041,
   "right+right+right": 0.01,
   "left+left+right": 0.01
  },
  "meeting": {
   "crossing or merging": 0.505,
   "head-on": 0.258,
   "same direction": 0.237
  },
  "step": {
   "6-10": 0.588,
   "11-15": 0.268,
   "1-5": 0.144,
   "16+": 0.0
  },
  "median_distance_m": 7.547184905645284
 },
 "8/qmix/taxonomy": {
  "collisions": 129,
  "turns": {
   "left+right": 0.233,
   "right+right": 0.225,
   "right+straight": 0.209,
   "left+straight": 0.14,
   "straight+straight": 0.093,
   "left+right+right": 0.031,
   "left+right+straight": 0.023,
   "left+left+straight": 0.023
  },
  "meeting": {
   "crossing or merging": 0.682,
   "same direction": 0.271,
   "head-on": 0.047
  },
  "step": {
   "6-10": 0.775,
   "1-5": 0.147,
   "11-15": 0.078,
   "16+": 0.0
  },
  "median_distance_m": 7.746612162745724
 },
 "10/q_both/taxonomy": {
  "collisions": 303,
  "turns": {
   "left+right": 0.337,
   "right+straight": 0.172,
   "left+straight": 0.152,
   "right+right": 0.125,
   "left+left": 0.086,
   "straight+straight": 0.073,
   "left+right+straight": 0.02,
   "left+left+straight": 0.013
  },
  "meeting": {
   "crossing or merging": 0.512,
   "same direction": 0.294,
   "head-on": 0.195
  },
  "step": {
   "11-15": 0.37,
   "6-10": 0.33,
   "16+": 0.162,
   "1-5": 0.139
  },
  "median_distance_m": 7.271863585079137
 },
 "10/qmix/taxonomy": {
  "collisions": 659,
  "turns": {
   "left+right": 0.237,
   "right+right": 0.215,
   "left+straight": 0.164,
   "right+straight": 0.162,
   "straight+straight": 0.112,
   "left+right+straight": 0.02,
   "left+right+right": 0.02,
   "left+left+right": 0.017
  },
  "meeting": {
   "crossing or merging": 0.627,
   "same direction": 0.261,
   "head-on": 0.112
  },
  "step": {
   "6-10": 0.666,
   "11-15": 0.203,
   "1-5": 0.088,
   "16+": 0.042
  },
  "median_distance_m": 6.88839603971781
 },
 "12/q_both/taxonomy": {
  "collisions": 352,
  "turns": {
   "right+straight": 0.27,
   "right+right": 0.244,
   "left+right": 0.202,
   "left+straight": 0.165,
   "left+left": 0.048,
   "straight+straight": 0.04,
   "left+right+straight": 0.017,
   "left+straight+straight": 0.006
  },
  "meeting": {
   "crossing or merging": 0.719,
   "same direction": 0.173,
   "head-on": 0.108
  },
  "step": {
   "16+": 0.511,
   "6-10": 0.196,
   "11-15": 0.185,
   "1-5": 0.108
  },
  "median_distance_m": 5.407397274136176
 },
 "12/qmix/taxonomy": {
  "collisions": 581,
  "turns": {
   "left+right": 0.31,
   "right+right": 0.215,
   "right+straight": 0.181,
   "left+straight": 0.15,
   "straight+straight": 0.05,
   "left+left+right": 0.048,
   "left+right+straight": 0.024,
   "left+left": 0.007
  },
  "meeting": {
   "crossing or merging": 0.749,
   "same direction": 0.224,
   "head-on": 0.028
  },
  "step": {
   "6-10": 0.355,
   "11-15": 0.31,
   "16+": 0.239,
   "1-5": 0.096
  },
  "median_distance_m": 8.697700845625814
 }
}
```
