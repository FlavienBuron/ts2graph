# Online appendix of the thesis (`docs/thesis/v1`)

The thesis cites its online appendix at `https://flavienburon.github.io/ts2graph/thesis/v1` (`\onlineurl` in
`main.tex`). GitHub Pages serves the `docs/` folder of `main` at `https://flavienburon.github.io/ts2graph/`, so the
appendix lives in `docs/thesis/v1/`, next to the existing dashboard (`docs/index.html`), which stays unchanged apart
from a link (`docs-index.patch` in this folder).

This folder holds the generator of these pages. Every number, caption and table number on the pages is read from the
compiled thesis tree, so the pages cannot drift from the PDF. Nothing is typed into the scripts.

## What the pages show

| Page | Content |
|---|---|
| Home (`index.html`) | Version, DOI, how to use the pages, the index of every table and figure (number, title, page, printed in the thesis or online only, form on the site), how to cite |
| Data and setup (`setup.html`) | Tables 5.1 and A.1 to A.5 |
| Selection and sweeps (`sweeps.html`) | Tables 6.1, 6.2, A.6 and O.1 to O.7, Figures 6.1 and O.1 |
| Robustness (`robustness.html`) | Tables 6.7, A.13 to A.15, A.17 and O.8, Figures 6.2 and O.2 to O.4 |
| Edges and the core (`edges.html`) | Tables 6.3 to 6.6, A.7 to A.12 and O.9 to O.18, Figures 6.3 to 6.5 and O.5 to O.7 |
| Topology (`topology.html`) | Tables 6.8 and O.19, Figures 6.6, A.1 and O.8, and the text "Topology of the selected graphs" (Annex A.4.1 of v11.1) |
| Additional experiments (`additional.html`) | Tables A.16, A.18 to A.22 and O.20 to O.23 |

- Tables keep the numbering, caption and rows of the PDF. A click on a column header sorts the rows (within each group
  of rows), and each table has a CSV file. Long tables of the export have filters (dataset, construction).
- Figures, and the tables that are grids (sweeps, conditions, pairs of graphs), have an interactive chart: values on
  hover, drag to zoom, click a legend entry to hide a series, selectors where the PDF shows one panel per dataset,
  metric or condition. "As in the PDF" shows the printed figure. Every chart has a CSV of its values.
- Tables 3.1, 5.2 and 6.9 and the drawings of Chapters 4 and 5 hold no results and stay in the PDF only.
- The pages work without a server: `docs/thesis/v1/index.html` can be opened directly from the disk.
- On a phone, wide charts keep their desktop layout and scroll sideways.

Colors of the relations on the dark pages: GEO blue `#338ced`, PS orange `#e76624`, ED green `#00a888`, SED violet
`#9887ef`. The pink of the PDF was too close to the orange on the dark background in the color-vision check, so SED is
violet here; each relation also has its own marker shape.

## Build

Requirements: Python 3.9 or later (standard library only; tested with 3.9, 3.11 and 3.13). Optional: Pillow (shrinks the
PNG figures of the PDF from 6.6 MB to 2.8 MB), `pdftoppm` of poppler (only for figures that exist as PDF only), and the `plotly` Python
package, whose `plotly.min.js` is copied once into `assets/` (or give the file with `--plotly`).

1. Compile the thesis completely (`latexmk`), so that `main.aux`, `chapters/*.aux` and `main.bbl` are current.
2. From the root of the repository:

   ```
   python tools/thesis_site/build.py --thesis ../MasterThesis --out docs/thesis/v1 \
       --export tools/thesis_site/dashboard_export [--pdf ../MasterThesis/main.pdf] [--doi 10.5281/zenodo.NNNNNNN]
   ```

3. Check the pages against the thesis:

   ```
   python tools/thesis_site/verify.py --thesis ../MasterThesis --site docs/thesis/v1 --export tools/thesis_site/dashboard_export
   ```

   It reads the numbers of every table again from the LaTeX (with its own plain reader, not the parser of the build),
   compares them with the pages and the CSV files, compares every value drawn in a chart with its source table (Figure
   6.1 point by point), and checks every link, anchor, CSV file and image. Exit code 1 on a failure.

4. Preview: `python -m http.server -d docs 8000`, then open `http://localhost:8000/thesis/v1/`.

The build prints a report:

| Line | Meaning |
|---|---|
| `NO DATA: Table O.7 …` | the table exists only in the export; the page shows a notice until the build gets `--export` |
| `static only: Figure O.2 …` | the chart needs the export; the page shows the figure of the PDF until then |
| `stand-in values: Table 6.7 …` | the table file of the thesis is still a stand-in (`% STAND-IN`, values "?") |
| `partial: Table O.7 …` | the export has some of the metrics that the caption of Table O.7 names, but not all |
| `check ok: …` / `CHECK FAILED: …` | values computed from the export compared with the thesis tables (lowest MAE of every condition, node-level means and medians, core and common edges); the build exits with 1 on a failure (`--allow-mismatch` to override) |

## The export (8 figures, 3 tables)

Eight figures and three tables of the online appendix need values that no table of the thesis holds: Figures 6.4, O.2
to O.8 and Tables O.7, O.8 and O.19. They are read from an export folder given to the build with `--export`.

### What `dashboard_export/` holds now (from Results.zip and robustness_outputs.zip)

`dashboard_export/` in this folder was written by `export_from_results.py` from the results archive (Results.zip, Tier 0
of 1 December and Tiers 3 to 11 of 8 December 2026) and from the robustness outputs (robustness_outputs.zip), except
`nodes.csv`:

| File | From | Items |
|---|---|---|
| `sweep_metrics.csv` | `tables/pred_secondary.csv` | Table O.7, and RMSE, RMSE/MAE, MRE, Pearson correlation and C_b in the metric selector of Figures 6.1 and O.1 |
| `rob_sweeps.csv` | `open_questions_outputs/oq0_runs.csv` (grid runs) | Figures O.2 to O.4 |
| `node_overlap_stats.csv` | `figures/ann_node_overlap.html` | Figure O.5 (mean, median, quartiles, 10th and 90th percentiles of each pair) |
| `topology_sweeps.csv` | `robustness_outputs/rob_mae_sweeps.csv` | Figure O.8 (seven topology measures at the 19 intermediate levels, main condition) |
| `graphs_conditions.csv` | `robustness_outputs/rob_within.csv` | Table O.8 |
| `corr_stability.csv` | `robustness_outputs/rob_corr_stability.csv` | Table O.19 |
| `edges.csv` | `backbone_export/` (matrices of the core, of the edges common to all five graphs and of each graph without the core) | Figures 6.4, O.6 and O.7 (the edges of the ten selected graphs of Table 6.3) |
| `nodes.csv` | AirQ: the stations table of `full437.h5`, as saved in the map output of `analysis.ipynb` (cell 38); METR-LA: `graph_sensor_locations.csv` of the METR-LA data (DCRNN), the `sensor_locations_la.csv` of the notebook | Figures 6.4, O.6 and O.7 (longitude and latitude of each node, in the order of the adjacency matrices) |

To write it again, for example after new runs:

```
python tools/thesis_site/export_from_results.py --results ../Results --robustness ../robustness_outputs \
    --thesis ../MasterThesis --out tools/thesis_site/dashboard_export
```

Without `--robustness`, the three files of the robustness outputs stay as they are. `nodes.csv` is not written by the
script: it stays in the folder, and the script uses it to check the distances of the maps.

Before it writes the files, the script compares them with the thesis: the MAE, CCC and density with Tables O.1 to O.6,
the main condition with Tables O.1 and O.2, the lowest MAE of every construction and condition and the empty graph with
Tables A.13 and A.14, the lowest-MAE s with Table A.15, and the node-level means and medians with Tables A.8 and A.9.
With `--robustness`, it also compares every MAE of the topology sweeps with the grid runs and their main condition with
Tables O.1, O.2, O.5 and O.6, the levels where the path length of METR-LA is left out with the caption of Figure O.8,
and the ranges and counts that Section 6.2.6 and Annex A.3 quote with Tables O.8 and O.19. The ten graphs of the maps
are compared with the matrices of the edges common to two and three graphs and with the edge counts of Table 6.3, and,
with the coordinates of `nodes.csv`, with the edge counts, nodes, components and distances (median, 90th percentile) of
Tables O.12 and O.14; a wrong node order changes the distances. With the thesis v14.5: 2,412 values of the tables and
every quoted range and count, no difference. It exits with 1 if a value differs. The Pearson
correlation and C_b are left empty for the graphs without edges (s = 0), where they are undefined, as in Table A.6.

### Still missing

No archive holds the values of three columns of Table O.7, so the table shows the metrics that the export has:

| Items | File | What is needed |
|---|---|---|
| Table O.7, three columns | `sweep_metrics.csv` | MAPE, sMAPE and the cosine similarity, which the caption of Table O.7 and Section 5.5.1 name (the run files have them as `prediction_metrics.fixed_mape`, `fixed_smape` and `fixed_cosine`, but no CSV file of the archives) |

`export_dashboard_data.py` is a notebook cell (`# %%` markers) that writes these files from the data frames of the
analysis notebook, with the schemas at its top. Run it after the cells that create the data frames, adapt the names in
its last block, and give it the folder `tools/thesis_site/dashboard_export` (the files it does not write stay as they
are). The build then compares the maps with the thesis: the core and the edges common to two to five graphs (Tables
O.12 and O.14).

robustness_outputs.zip also holds files that no table or figure of the thesis uses, so the pages do not show them:
`rob_graphs.csv` (size, density, degrees and components of each selected graph in each condition), `rob_between.csv`
(the selected graphs of two constructions compared in each condition), `rob_corr_levels.csv`, `rob_level_identity.csv`,
`rob_ranks.csv`, `rob_mae_conditions.csv` (the export takes the lowest MAE of each condition from the grid runs instead)
and the `rob_stats_*` and `rob_topology_cache.csv` files.

## Before publishing

- Fill the item of "Still missing" above (Table O.7).
- Table O.7: the caption and Section 5.5.1 name MAPE, sMAPE and the cosine similarity, which the export does not have.
  Either add them to `sweep_metrics.csv`, or change the caption and the text to the metrics that it has.
- Build again from the final thesis (`main.aux` and `main.bbl` current), then run `verify.py`.

## Publish

1. Unzip the package at the root of the repository (it adds `docs/thesis/v1/` and `tools/thesis_site/` and changes no
   existing file), then add the link from the dashboard to the appendix: `git apply tools/thesis_site/docs-index.patch`.
2. Commit on a branch, open a pull request and merge it into `main`. In the repository settings, Pages: deploy from
   the branch `main`, folder `/docs` (the repository already has `docs/.nojekyll`).
3. Archive a release on Zenodo: enable the repository in Zenodo's GitHub integration, then create a release on GitHub
   (for example the tag `thesis-v1`). Zenodo asks for a license; the repository has none yet.
4. Build again with `--doi <the DOI>` (shown on the Home page and in "how to cite"), commit, and add the DOI to the
   thesis.

A later version of the thesis gets its own folder (`docs/thesis/v2`), and `v1` stays as published, since the PDF of v1
links to its pages.

## Versions of the generator

- 1.3 (14 December 2026): the maps of Figures 6.4, O.6 and O.7 are interactive: `edges.csv` rebuilt from
  `backbone_export/` by `export_from_results.py`, and `nodes.csv` with the coordinates of the stations and sensors, both
  compared with Tables 6.3, O.12 and O.14. The legend of Figure 6.4 names the core. Built from the thesis v14.5.
- 1.2 (14 December 2026): Figure O.8 and Tables O.8 and O.19 from the robustness outputs (`--robustness` of
  `export_from_results.py`), compared with the thesis before they are written. Table O.18 shows the two tables of the
  five-graph tests (AirQ and METR-LA) that the thesis inputs from v14.5, each with its CSV file, and `verify.py` checks
  every table of an item that inputs several. The number of components in Figure O.8 has a log axis with the ticks 1,
  2, 5, 10, and so on. Several changes of the selectors at once give one drawing (two drawings in the same step closed
  the tab in Chrome). Built from the thesis v14.5.
- 1.1 (13 December 2026): export from Results.zip (`export_from_results.py`, `dashboard_export/`): Figures O.2 to O.5 and
  Table O.7 are interactive, and the metric selector of Figures 6.1 and O.1 offers RMSE, RMSE/MAE, MRE, the Pearson
  correlation and C_b. Figure O.5 can be drawn from the statistics of the figure (`node_overlap_stats.csv`). The build
  compares the lowest MAE of the robustness sweeps with Tables A.13 and A.14. Built from the thesis v14.4.
- 1.0 (13 December 2026): first version, built from the thesis v14.

## Files

| File | Role |
|---|---|
| `build.py` | builds the pages: configuration of the pages and charts, HTML, CSV, report |
| `latex.py` | labels and numbers from the `.aux` files, citation numbers from `main.bbl`, LaTeX text to HTML |
| `tables.py` | tabular environments to tables (header levels, groups of rows, spans, numbers) and CSV |
| `items.py` | the tables and figures of the chapters and of the online appendix (`annex-online.tex`, `online-appendix-source.tex`) |
| `figures.py` | the chart specifications (plotly.js) |
| `verify.py` | the independent check of the built pages |
| `export_dashboard_data.py` | the notebook cell of the export |
| `export_from_results.py` | the export from the folder of results (Results.zip), with its checks against the thesis |
| `dashboard_export/` | the export written from Results.zip (`manifest.json` lists the source of each file) |
| `assets/thesis.css`, `assets/thesis.js` | style and behavior of the pages (tabs, sorting, filters, charts) |
| `docs-index.patch` | adds the link to the appendix and a note on the exploratory runs to `docs/index.html` |
