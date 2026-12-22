# Paper figures, 2026-12-22

Rebuild from the repo root (matplotlib and numpy only):

    python docs/figures/paper/2026-12-22-collect-figure-data.py   # reads committed results from three git branches
    python docs/figures/paper/2026-12-22-make-paper-figures.py
    python docs/figures/paper/2026-12-22-make-results-table.py

Each figure is a vector PDF for LaTeX and a 300 dpi PNG preview. Captions are in `2026-12-22-figure-captions.tex`. The source commits are recorded in `data/2026-12-22-figure-data.json`, and every plotted value in `data/2026-12-22-plotted-values.json`. The scene files in `data/` are simulator resets of the first `eval_id` episode of each layout.

## Reference papers

| paper | results figures | seeds and uncertainty |
|---|---|---|
| [QMIX](https://arxiv.org/abs/1803.11485) | row of learning-curve panels, one legend on top, heuristic as a dashed line | 20 runs, mean, 95% CI |
| [MAPPO](https://arxiv.org/abs/2103.01955) | small multiples of curves, bar charts for ablations, large tables | mostly 6 seeds, median or mean with SD |
| [TarMAC](https://arxiv.org/abs/1810.11187) | paired curve panels, compact tables | 5 seeds (3 for the curves), 95% CI on curves |
| [CommNet](https://arxiv.org/abs/1605.07736) | traffic-junction drawing beside a line plot, tables | mean and SD |
| [COPA](https://arxiv.org/abs/2105.08692) | curves, bars with error bars, sensitivity lines, table on unseen team sizes | 3 to 5 seeds, standard error on the StarCraft curves |
| [On-ramp merging MARL](https://arxiv.org/abs/2105.05701) | three panels by traffic density, collision and speed tables | 3 seeds, SD |
| [QMIX at a non-signalized intersection](https://arxiv.org/abs/2211.07967) | reward and collision curves, simulator snapshots, small table | 3 seeds |
| [rliable](https://arxiv.org/abs/2108.13264) | point-and-interval plots | recommends bootstrap 95% CIs over runs |
| [Gorsane et al.](https://arxiv.org/abs/2209.10485) | sample-efficiency curves, interval tables | recommends the mean with 95% CIs, stratified bootstrap when aggregating tasks |

Taken from them: panels by car count with one shared legend, shaded bands, booktabs table, drawings of the task. Changed: bootstrap 95% intervals instead of SD, seeds shown as dots, seed counts printed, a marker and dash per method so the plots survive greyscale.

## Things to know before using these

- **Seed counts.** Fill baselines show 5 seeds, but their pre-registered tests read 3. The two extra seeds are descriptive.
- **No-message control.** It trails MAPS on the primary endpoint but nearly catches up by 12k episodes (0.921 vs 0.937).
- **Transfer to more cars fails** and is drawn at the same scale as the transfer that works.
- **Double intersection** is interim for 10 and 12 cars and partial for 8 cars.
- **Earlier rounds.** These are the latest rounds. Earlier 10- and 12-car rounds (C4, C6) did not separate MAPS from tuned QMIX and belong in the paper's disclosures.
