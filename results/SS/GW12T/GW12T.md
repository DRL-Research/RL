# GW12: guided MAPS with a teacher that is wrong in 20% of the cells, 12 cars, no disturbances

Final success: guided 74.6, maps_weak 78.5, copy_weak 46.4

| test (paired by teacher, Holm over 2) | difference [95% CI] | p Holm bootstrap | p Holm t | significant? |
|---|---|---:|---:|---|
| guided - copying | +28.3 [+24.2, +32.0] | 0.0000 | 0.0000 | yes |
| guided - (MAPS - 2 points) | -1.9 [-5.6, +1.9] | 0.8401 | 0.8298 | no |
| guided - MAPS (described) | -3.9 [-7.6, -0.1] | | | |
