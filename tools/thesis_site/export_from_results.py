#!/usr/bin/env python3
"""Writes the export of the online appendix from the folder of results (Results.zip, unpacked), without the notebook.

    python tools/thesis_site/export_from_results.py --results ../Results --thesis ../MasterThesis \
        --out tools/thesis_site/dashboard_export [--robustness ../robustness_outputs]

Files read from the results, and what they become:

| results file                              | export file              | items                                            |
|-------------------------------------------|--------------------------|--------------------------------------------------|
| tables/pred_secondary.csv                 | sweep_metrics.csv        | Table O.7, metric selector of Figures 6.1 and O.1 |
| open_questions_outputs/oq0_runs.csv       | rob_sweeps.csv           | Figures O.2 to O.4 (grid runs of every condition) |
| figures/ann_node_overlap.html             | node_overlap_stats.csv   | Figure O.5 (box statistics of the figure)         |
| robustness_outputs/rob_mae_sweeps.csv     | topology_sweeps.csv      | Figure O.8 (main condition, 19 intermediate levels) |
| robustness_outputs/rob_within.csv         | graphs_conditions.csv    | Table O.8                                         |
| robustness_outputs/rob_corr_stability.csv | corr_stability.csv       | Table O.19                                        |
| backbone_export/*_adj.npy                 | edges.csv                | Figures 6.4, O.6 and O.7 (ten selected graphs)    |

The files of robustness_outputs need --robustness (the folder, unpacked); without it, they stay as they are. nodes.csv
(coordinates of the stations and sensors) is not written here: it stays in the export folder, and the distances of the
maps are checked with it. The Pearson correlation and C_b are left empty where the graph has no edges (s = 0): the
imputed values are then nearly constant and both are undefined, as in the table of the secondary metrics. Before
writing, every file is compared with the thesis: the MAE, CCC and density of pred_secondary.csv with Tables O.1 to O.6;
the main condition of oq0_runs.csv with Tables O.1 and O.2, the lowest MAE of every construction and condition and the
empty graph with Tables A.13 and A.14, and the lowest-MAE s with Table A.15; the means and medians of the node-level
statistics with Tables A.8 and A.9; every MAE of rob_mae_sweeps.csv with oq0_runs.csv, and its main condition with
Tables O.1, O.2, O.5 and O.6 (MAE and density); the values that Section 6.2.6 quotes from rob_within.csv and Annex A.3
from rob_corr_stability.csv with the text of these sections; the ten graphs of the maps with the edge counts of Table
6.3 and, with nodes.csv, with the counts, components and distances of Tables O.12 and O.14. The files are written in any
case; the exit code is 1 if a value differs. Standard library only.
"""
import argparse
import csv
import datetime as dt
import json
import math
import re
import sys
from pathlib import Path

DATASET = {"airq": "AirQ", "metr_la": "METR-LA"}
MECH = {"mcar_blocks": "MCAR blocks", "aligned_blocks": "Aligned blocks"}
CONS = [f"{r}-{s}" for r in ("GEO", "PS", "ED", "SED") for s in ("K", "T")]
SWEEP_METRICS = [("rmse", 3), ("rmse_over_mae", 3), ("mre", 4), ("pearson", 3), ("c_b", 3)]
UNDEFINED_EMPTY = ("pearson", "c_b")     # left empty for the graphs without edges (as in Table A.6)


class Checks:
    def __init__(self):
        self.failures, self.notes = [], []

    def __call__(self, cond, msg):
        if not cond:
            self.failures.append(msg)
        return cond


def num(v):
    if v is None:
        return None
    v = str(v).strip()
    if v == "" or v.lower() in ("nan", "none", "null"):
        return None
    try:
        x = float(v)
    except ValueError:
        return None
    return None if math.isnan(x) else x


def fmt(x, d):
    return "" if x is None else f"{x:.{d}f}"


def matches(value, text):
    """True if value, rounded as the number in text, gives text."""
    t = num(text)
    if t is None or value is None:
        return False
    d = len(text.split(".")[1]) if "." in text else 0
    return abs(value - t) <= 0.5 * 10 ** -d + 1e-9


# --- LaTeX tables ------------------------------------------------------------------------------------------------
def tex_rows(text):
    rows = []
    for line in text.splitlines():
        line = re.sub(r"(?<!\\)%.*$", "", line).strip()
        if not line.endswith("\\\\") or line.startswith(("\\multicolumn", "\\toprule", "\\midrule")):
            continue
        cells = [c.strip() for c in line[:-2].split("&")]
        cells = [re.sub(r"\\text(bf|it)\{([^}]*)\}", r"\2", c) for c in cells]
        cells = [c.replace("$-$", "-").replace("$+$", "+").replace("$", "").replace(",", "").replace("\\quad", "").strip()
                 for c in cells]
        rows.append(cells)
    return rows


def sweep_table(path):
    """Tables O.1 to O.6: {(construction, s): text}."""
    rows = tex_rows(path.read_text(encoding="utf-8"))
    head, out = rows[0], {}
    for r in rows[1:]:
        s = num(r[0])
        if s is not None:
            for j, c in enumerate(head[1:], 1):
                out[(c, round(s, 2))] = r[j]
    return out


def typed_tabular(thesis, label):
    """The tabular of a table typed into chapters/annex-rob.tex."""
    text = (thesis / "chapters/annex-rob.tex").read_text(encoding="utf-8")
    end = text.index("\\label{" + label + "}")
    start = text.rindex("\\begin{tabular}", 0, end)
    return text[start:text.index("\\end{tabular}", start)]


def rob_tables(thesis, ds):
    """Tables A.13 and A.14: minima {(construction, (mechanism, level)): text} and empty graph {condition: text}."""
    body = typed_tabular(thesis, {"AirQ": "tab:ann-rob-mae-airq", "METR-LA": "tab:ann-rob-mae-metrla"}[ds])
    conds = [("MCAR blocks", 30), ("MCAR blocks", 50), ("MCAR blocks", 70), None,
             ("Aligned blocks", 10), ("Aligned blocks", 30), ("Aligned blocks", 60), ("Aligned blocks", 90), None]
    minima, empty = {}, {}
    for cells in tex_rows(body):
        if cells[0] in CONS or cells[0].startswith("Empty graph"):
            for c, cond in zip(cells[1:], conds):
                if cond:
                    v = c.split("(")[0].strip()
                    if cells[0] in CONS:
                        minima[(cells[0], cond)] = v
                    else:
                        empty[cond] = v
    return minima, empty


def rob_config(thesis):
    """Table A.15: {dataset: {(construction, condition): lowest-MAE s}} for the six other conditions."""
    body = typed_tabular(thesis, "tab:ann-rob-config")
    conds = [("MCAR blocks", 50), ("MCAR blocks", 70), ("Aligned blocks", 10), ("Aligned blocks", 30),
             ("Aligned blocks", 60), ("Aligned blocks", 90)]
    out, ds = {}, None
    for line in body.splitlines():
        if "{AirQ}" in line:
            ds = "AirQ"
        elif "{METR-LA}" in line:
            ds = "METR-LA"
        rows = tex_rows(line)
        if ds and rows and rows[0][0] in CONS:
            for c, cond in zip(rows[0][5:], conds):
                out.setdefault(ds, {})[(rows[0][0], cond)] = c
    return out


def node_table(thesis, code):
    out = {}
    for r in tex_rows((thesis / f"tables/ann_node_{code}.tex").read_text(encoding="utf-8")):
        if "/" in r[0]:
            out[frozenset(x.strip() for x in r[0].split("/"))] = dict(jaccard=(r[3], r[4]), overlap=(r[7], r[8]),
                                                                      name=r[0])
    return out


# --- plotly HTML (fig.write_html) ------------------------------------------------------------------------------------
def plotly_figure(path):
    """data and layout: the arguments of Plotly.newPlot in an HTML file written by plotly."""
    s = path.read_text(encoding="utf-8")
    i = s.rfind("Plotly.newPlot(")
    if i < 0:
        raise ValueError(f"no Plotly.newPlot in {path}")
    dec = json.JSONDecoder()
    data, end = dec.raw_decode(s, s.index("[", i))
    layout, _ = dec.raw_decode(s, s.index("{", end))
    return data, layout


# --- the three files -------------------------------------------------------------------------------------------------
def sweep_metrics(results, thesis, out, check):
    rows = list(csv.DictReader((results / "tables/pred_secondary.csv").open(encoding="utf-8")))
    n = 0
    for metric in ("mae", "ccc", "density"):
        for code, suffix in (("airq", "airq"), ("metr_la", "metrla")):
            table = sweep_table(thesis / f"tables/ann_sweep_{metric}_{suffix}.tex")
            for r in rows:
                if r["dataset_name"] == code:
                    key = (r["technique"], round(float(r["s"]), 2))
                    n += 1
                    check(key in table and matches(num(r[metric]), table[key]),
                          f"pred_secondary.csv {metric} {code} {key}: {r[metric]}, table {table.get(key)}")
    check.notes.append(f"pred_secondary.csv: {n} values of MAE, CCC and density compared with Tables O.1 to O.6")
    with (out / "sweep_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "construction", "s"] + [m for m, _ in SWEEP_METRICS])
        for r in sorted(rows, key=lambda r: (list(DATASET).index(r["dataset_name"]), CONS.index(r["technique"]),
                                             float(r["s"]))):
            empty = num(r["density"]) == 0       # empty graph: constant imputation, Pearson and C_b undefined
            w.writerow([DATASET[r["dataset_name"]], r["technique"], f"{float(r['s']):.2f}"]
                       + [("" if empty and m in UNDEFINED_EMPTY else fmt(num(r[m]), d)) for m, d in SWEEP_METRICS])
    return len(rows)


def rob_sweeps(results, thesis, out, check):
    data = {}
    for r in csv.DictReader((results / "open_questions_outputs/oq0_runs.csv").open(encoding="utf-8")):
        if r["search"] != "grid":
            continue
        key = (DATASET[r["dataset"]], r["technique"], MECH[r["pattern"]], int(round(float(r["level"]) * 100)),
               round(float(r["s"]), 2))
        mae = num(r["test_mae"])
        check(key not in data or data[key] == mae, f"oq0_runs.csv: two runs for {key}")
        data[key] = mae
    conds = sorted({(k[0], k[2], k[3]) for k in data})
    for ds, mech, lvl in conds:
        for c in CONS:
            n = sum(1 for k in data if (k[0], k[1], k[2], k[3]) == (ds, c, mech, lvl))
            check(n == 21, f"oq0_runs.csv: {ds} {c} {mech} {lvl}%: {n} values of s (21 expected)")
    n_min = n_s = n_main = 0
    config = rob_config(thesis)
    for ds in ("AirQ", "METR-LA"):
        minima, empty = rob_tables(thesis, ds)
        for (c, cond), text in minima.items():
            pts = [(k[4], v) for k, v in data.items() if (k[0], k[1], k[2], k[3]) == (ds, c) + cond and k[4] > 0
                   and v is not None]
            best = min(pts, key=lambda p: p[1]) if pts else (None, None)
            n_min += 1
            check(matches(best[1], text), f"lowest MAE {ds} {c} {cond[0]} {cond[1]}%: {best[1]} in oq0_runs.csv "
                                          f"(s = {best[0]}), {text} in Table A.13/A.14")
            s_text = config.get(ds, {}).get((c, cond))
            if s_text is not None:
                n_s += 1
                check(best[0] is not None and abs(best[0] - float(s_text)) < 1e-9,
                      f"lowest-MAE s {ds} {c} {cond[0]} {cond[1]}%: {best[0]} in oq0_runs.csv, {s_text} in Table A.15")
        for cond, text in empty.items():
            vals = [v for k, v in data.items() if (k[0], k[2], k[3]) == (ds,) + cond and k[4] == 0 and v is not None]
            n_min += 1
            check(vals and matches(sum(vals) / len(vals), text),
                  f"empty graph {ds} {cond[0]} {cond[1]}%: mean over the {len(vals)} sweeps at s = 0, table {text}")
        table = sweep_table(thesis / f"tables/ann_sweep_mae_{'airq' if ds == 'AirQ' else 'metrla'}.tex")
        for (c, s), text in table.items():
            n_main += 1
            check(matches(data.get((ds, c, "MCAR blocks", 30, s)), text),
                  f"main condition {ds} {c} s = {s}: {data.get((ds, c, 'MCAR blocks', 30, s))}, table {text}")
    check.notes.append(f"oq0_runs.csv: {len(data)} grid runs in {len(conds)} conditions; {n_main} values of the main "
                       f"condition compared with Tables O.1 and O.2, {n_min} lowest and empty-graph MAEs with Tables "
                       f"A.13 and A.14, {n_s} lowest-MAE s with Table A.15")
    order = lambda k: (["AirQ", "METR-LA"].index(k[0]), CONS.index(k[1]),  # noqa: E731
                       ["MCAR blocks", "Aligned blocks"].index(k[2]), k[3], k[4])
    with (out / "rob_sweeps.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "construction", "mechanism", "level", "s", "mae"])
        for k in sorted(data, key=order):
            w.writerow([k[0], k[1], k[2], k[3], f"{k[4]:.2f}", fmt(data[k], 6)])
    return len(data)


def node_overlap_stats(results, thesis, out, check):
    data, layout = plotly_figure(results / "figures/ann_node_overlap.html")
    tables = {"AirQ": node_table(thesis, "airq"), "METR-LA": node_table(thesis, "metrla")}
    rows, n = [], 0
    for t in data:
        ax = layout["xaxis" + t.get("xaxis", "x")[1:]]
        measure = "jaccard" if "jaccard" in ax["title"]["text"].lower() else "overlap"
        ds = "AirQ" if ax["domain"][0] < 0.5 else "METR-LA"
        for name, mean, (p10, q1, med, q3, p90) in zip(t["y"], t["x"], t["customdata"]):
            row = tables[ds].get(frozenset(x.strip() for x in name.split(" vs ")))
            if not check(row is not None, f"ann_node_overlap.html: {ds} {name} is not a pair of Table A.8/A.9"):
                continue
            n += 2
            check(matches(mean, row[measure][0]), f"node level {ds} {name} {measure} mean {mean}, table {row[measure][0]}")
            check(matches(med, row[measure][1]), f"node level {ds} {name} {measure} median {med}, table {row[measure][1]}")
            check(p10 <= q1 <= med <= q3 <= p90, f"node level {ds} {name} {measure}: percentiles out of order")
            rows.append([ds, row["name"], measure] + [fmt(v, 6) for v in (mean, med, q1, q3, p10, p90)])
    check(len(rows) == 40, f"ann_node_overlap.html: {len(rows)} box statistics (40 expected)")
    check.notes.append(f"ann_node_overlap.html: {len(rows)} box statistics; {n} means and medians compared with "
                       f"Tables A.8 and A.9")
    rows.sort(key=lambda r: (["AirQ", "METR-LA"].index(r[0]), r[2]))
    with (out / "node_overlap_stats.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "pair", "measure", "mean", "median", "q1", "q3", "p10", "p90"])
        w.writerows(rows)
    return len(rows)


# --- robustness outputs (--robustness) --------------------------------------------------------------------------------
TOPOLOGY = [("density", "density"), ("degree_std", "degree_std"), ("conn_ratio", "connectivity_ratio"),
            ("clustering", "clustering_coefficient"), ("alg_conn", "normalized_algebraic_connectivity"),
            ("path_length", "average_shortest_path_length"), ("components", "component_count")]
TOPOLOGY_NAMES = {"density": "Density", "degree_std": "Degree standard deviation",
                  "connectivity_ratio": "Connectivity ratio", "clustering_coefficient": "Clustering coefficient",
                  "normalized_algebraic_connectivity": "Normalized algebraic connectivity",
                  "average_shortest_path_length": "Average shortest-path length",
                  "component_count": "Number of components"}
GEOGRAPHIC = ("GEO-K", "GEO-T")
CONDITIONS = ["30% MCAR blocks", "50% MCAR blocks", "70% MCAR blocks", "10% aligned blocks", "30% aligned blocks",
              "60% aligned blocks", "90% aligned blocks"]
NUMBER_WORDS = dict(enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                              "fifteen sixteen".split()))


def condition_name(pattern, rate):
    """'30% MCAR blocks', '10% aligned blocks', as in the text of the thesis."""
    return f"{int(round(float(rate) * 100))}% {'MCAR blocks' if pattern == 'mcar_blocks' else 'aligned blocks'}"


def chapter_text(thesis, name):
    """The text of a chapter without comments, in single spaces."""
    text = (thesis / "chapters" / name).read_text(encoding="utf-8")
    return re.sub(r"\s+", " ", re.sub(r"(?<!\\)%.*", "", text))


def in_text(check, text, phrase, where):
    """A phrase written from the data, with its numbers rounded as in the thesis, must occur in the text."""
    return check(phrase in text, f"{where}: the data give “{phrase}”, which the text does not have")


def three(x):
    return "" if x is None else f"{x:.3f}"


def topology_sweeps(rob, thesis, out, check):
    """Figure O.8: the seven topology measures of every construction at the 19 intermediate levels of the sweep, main
    condition. The MAE of every run of rob_mae_sweeps.csv is compared with rob_sweeps.csv (oq0_runs.csv, the same
    runs), and the main condition with Tables O.1, O.2, O.5 and O.6."""
    rows = list(csv.DictReader((rob / "rob_mae_sweeps.csv").open(encoding="utf-8")))
    with (out / "rob_sweeps.csv").open(encoding="utf-8") as f:
        grid = {(r["dataset"], r["construction"], r["mechanism"], int(r["level"]), round(float(r["s"]), 2)): num(r["mae"])
                for r in csv.DictReader(f)}
    main, seen = {}, set()
    for r in rows:
        key = (DATASET[r["dataset_name"]], r["technique"], MECH[r["pattern"]], int(round(float(r["rate"]) * 100)),
               round(float(r["s"]), 2))
        check(key not in seen, f"rob_mae_sweeps.csv: two rows for {key}")
        seen.add(key)
        mae, other = num(r["mae"]), grid.get(key)
        check(mae is not None and other is not None and abs(mae - other) <= 1e-6,
              f"rob_mae_sweeps.csv: MAE {mae} for {key}, oq0_runs.csv {other}")
        if key[2:4] == ("MCAR blocks", 30):
            main[(key[0], key[1], key[4])] = r
    check(seen == set(grid), f"rob_mae_sweeps.csv and oq0_runs.csv: {len(seen ^ set(grid))} runs not in both")
    n_tab = 0
    for ds, code in (("AirQ", "airq"), ("METR-LA", "metrla")):
        for metric in ("mae", "density"):
            for (c, s), text in sweep_table(thesis / f"tables/ann_sweep_{metric}_{code}.tex").items():
                r = main.get((ds, c, s))
                n_tab += 1
                check(r is not None and matches(num(r[metric]), text),
                      f"rob_mae_sweeps.csv, main condition, {ds} {c} s = {s}: {metric} {r and r[metric]}, table {text}")
    # Caption of Figure O.8: the computation returns a path length of zero, not a valid value for a graph with edges,
    # for GEO-K of METR-LA at all 19 levels and for GEO-T at 13 of them; both curves are not shown (left empty here).
    levels = sorted({k[2] for k in main if 0 < k[2] < 1})
    zero = {c: [s for s in levels if num(main[("METR-LA", c, s)]["average_shortest_path_length"]) == 0]
            for c in GEOGRAPHIC}
    caption = chapter_text(thesis, "online-appendix-source.tex")
    where = "caption of Figure O.8 (chapters/online-appendix-source.tex)"
    if len(zero["GEO-K"]) == len(levels):
        in_text(check, caption, f"GEO-K at all {len(levels)} levels", where)
    else:
        check(False, f"{where}: path length of GEO-K on METR-LA zero at {len(zero['GEO-K'])} of {len(levels)} levels")
    in_text(check, caption, f"GEO-T at {len(zero['GEO-T'])} of them", where)
    other_zero = [(ds, c, s) for (ds, c, s), r in main.items() if 0 < s < 1 and not (ds == "METR-LA" and c in GEOGRAPHIC)
                  and num(r["density"]) and num(r["average_shortest_path_length"]) == 0]
    check(not other_zero, f"rob_mae_sweeps.csv: path length zero for a graph with edges at {other_zero[:4]}")
    out_rows = []
    for (ds, c, s), r in main.items():
        if not 0 < s < 1:
            continue
        cells = []
        for col, src in TOPOLOGY:
            v = num(r[src])
            if v is None or (col == "path_length" and ds == "METR-LA" and c in GEOGRAPHIC):
                cells.append("")
            elif col == "components":
                cells.append(str(int(round(v))))
            else:
                cells.append(fmt(v, 6))
        out_rows.append([ds, c, f"{s:.2f}"] + cells)
    out_rows.sort(key=lambda t: (["AirQ", "METR-LA"].index(t[0]), CONS.index(t[1]), float(t[2])))
    with (out / "topology_sweeps.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "construction", "s"] + [col for col, _ in TOPOLOGY])
        w.writerows(out_rows)
    check.notes.append(f"rob_mae_sweeps.csv: {len(rows)} MAE values compared with oq0_runs.csv, {n_tab} values of the "
                       f"main condition with Tables O.1, O.2, O.5 and O.6; path length of METR-LA zero for GEO-K at "
                       f"{len(zero['GEO-K'])} and GEO-T at {len(zero['GEO-T'])} of {len(levels)} levels (caption of "
                       f"Figure O.8)")
    return len(out_rows)


def graphs_conditions(rob, thesis, out, check):
    """Table O.8: each of the five graphs per dataset (Table 6.3) compared with the graph of the same construction at
    30% MCAR blocks and at the previous level of the same mechanism, at the s of the main condition and at the
    lowest-MAE s of each condition (rob_within.csv). The values quoted in Section 6.2.6 are compared with its text."""
    rows = list(csv.DictReader((rob / "rob_within.csv").open(encoding="utf-8")))
    text = chapter_text(thesis, "results.tex")
    where = "Section 6.2.6 (chapters/results.tex)"

    def pick(choice, comparison, b=None, a=None, ds=None, value_dependent=True):
        return [r for r in rows if r["s_choice"] == choice and r["comparison"] == comparison
                and (b is None or condition_name(r["pattern_b"], r["rate_b"]) == b)
                and (a is None or condition_name(r["pattern_a"], r["rate_a"]) == a)
                and (ds is None or DATASET[r["dataset_name"]] == ds)
                and (r["technique"] not in GEOGRAPHIC) == value_dependent]

    def span(sel, col="edge_jaccard"):
        v = [num(r[col]) for r in sel]
        return f"{min(v):.3f}", f"{max(v):.3f}"

    lo, hi = span(pick("fixed", "vs_main", b="70% MCAR blocks"))
    in_text(check, text, f"lies between {lo} and {hi} at 70", where)
    (lo1, hi1), (lo2, hi2) = span(pick("fixed", "vs_main", b="10% aligned blocks")), span(pick("fixed", "vs_main", b="50% MCAR blocks"))
    in_text(check, text, f"Jaccard index {lo1} to {hi1}, against {lo2} to {hi2}", where)
    geo = pick("fixed", "vs_main", value_dependent=False) + pick("fixed", "consecutive", value_dependent=False)
    check(geo and all(r["same_graph"] == "true" for r in geo),
          f"{where}: a geographic graph changes between conditions at the s of the main condition")
    consecutive = pick("optimum", "consecutive")
    moved = [r for r in consecutive if abs(float(r["s_a"]) - float(r["s_b"])) > 1e-9]
    in_text(check, text, f"Among the {len(consecutive)} comparisons between consecutive levels, it changes in {len(moved)}",
            where)
    lo, hi = span(moved, "overlap_coefficient")
    in_text(check, text, f"overlap coefficient {lo} to {hi}", where)
    same = pick("fixed", "consecutive", a="30% aligned blocks", b="60% aligned blocks", ds="METR-LA")
    check(same and all(r["same_graph"] == "true" for r in same),
          f"{where}: a value-dependent graph of METR-LA differs between 30% and 60% aligned blocks at the s of the main "
          f"condition")
    lo, hi = span(pick("fixed", "consecutive", a="60% aligned blocks", b="90% aligned blocks", ds="METR-LA"))
    in_text(check, text, f"Jaccard index {lo} to {hi} with the graph at 60", where)
    check.notes.append(f"rob_within.csv: {len(rows)} comparisons; the ranges and counts of Section 6.2.6 compared with "
                       f"its text")

    choice = {"fixed": "s of the main condition", "optimum": "lowest-MAE s"}
    comparison = {"vs_main": "with 30% MCAR blocks", "consecutive": "with the previous level"}
    order = lambda r: (["airq", "metr_la"].index(r["dataset_name"]), ["fixed", "optimum"].index(r["s_choice"]),  # noqa: E731
                       ["vs_main", "consecutive"].index(r["comparison"]), CONS.index(r["technique"]),
                       CONDITIONS.index(condition_name(r["pattern_b"], r["rate_b"])))
    with (out / "graphs_conditions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["Dataset", "Graph", "Choice of s", "Comparison", "Condition", "Compared with", "s", "s (compared)",
                    "Edges", "Edges (compared)", "Shared edges", "Jaccard index", "Overlap coefficient",
                    "Node Jaccard index (median)"])
        for r in sorted(rows, key=order):
            w.writerow([DATASET[r["dataset_name"]], r["technique"], choice[r["s_choice"]], comparison[r["comparison"]],
                        condition_name(r["pattern_b"], r["rate_b"]), condition_name(r["pattern_a"], r["rate_a"]),
                        f"{float(r['s_b']):.2f}", f"{float(r['s_a']):.2f}", int(float(r["edges_b"])),
                        int(float(r["edges_a"])), int(float(r["shared_edges"])), three(num(r["edge_jaccard"])),
                        three(num(r["overlap_coefficient"])), three(num(r["node_jaccard_median"]))])
    return len(rows)


def corr_stability(rob, thesis, out, check):
    """Table O.19: range of the raw and partial Spearman coefficients between each topology measure and the MAE across
    the levels of each mechanism (rob_corr_stability.csv). The values quoted in Annex A.3 are compared with its text."""
    rows = list(csv.DictReader((rob / "rob_corr_stability.csv").open(encoding="utf-8")))
    text = chapter_text(thesis, "annex-topo.tex")
    where = "Annex A.3, stability under other missingness conditions (chapters/annex-topo.tex)"
    by = {}
    for r in rows:
        by.setdefault((DATASET[r["dataset_name"]], r["technique"]), []).append(r)
    location = {}
    for k, rs in by.items():
        locs = {r["minimum_location"] for r in rs}
        check(len(locs) == 1, f"rob_corr_stability.csv: {k} has its minimum at {sorted(locs)}")
        location[k] = sorted(locs)[0]

    def largest(k, col, min_levels=1):
        v = [num(r[col]) for r in by[k] if num(r[col]) is not None
             and int(float(r[col.replace("_range", "_n_defined")] or 0)) >= min_levels]
        return max(v) if v else None

    sparse = [k for k in by if location[k] == "sparse"]
    others = [k for k in by if location[k] != "sparse"]
    exception = ("METR-LA", "GEO-T")
    in_text(check, text, f"For the {NUMBER_WORDS.get(len(sparse), len(sparse))} constructions with a sparse minimum",
            where)
    in_text(check, text, f"is {max(largest(k, 'spearman_range') for k in sparse if k != exception):.3f}, with the "
                         f"exception of GEO-T on METR-LA", where)
    in_text(check, text, f"each of the other {NUMBER_WORDS.get(len(others), len(others))} constructions", where)
    o = [largest(k, "spearman_range") for k in others]
    in_text(check, text, f"lies between {min(o):.3f} and {max(o):.3f}", where)
    airq_geo = [("AirQ", c) for c in GEOGRAPHIC]
    in_text(check, text, f"at most {max(largest(k, 'spearman_range') for k in airq_geo):.3f}", where)
    rises = [num(r["mae_best_change"]) for k in airq_geo for r in by[k]]
    in_text(check, text, f"{min(rises):.3f} to {max(rises):.3f} from the lowest to the highest level", where)
    in_text(check, text, f"GEO-T is {largest(exception, 'spearman_range'):.3f}", where)
    above = [k for k in by if (largest(k, "partial_spearman_range", 2) or 0) > 0.5]
    in_text(check, text, f"above 0.5 for {len(above)} of the {len(by)} constructions", where)
    check.notes.append(f"rob_corr_stability.csv: {len(rows)} ranges; the values of Annex A.3 compared with its text")

    measures = [src for _, src in TOPOLOGY]
    order = lambda r: (["airq", "metr_la"].index(r["dataset_name"]), CONS.index(r["technique"]),  # noqa: E731
                       ["mcar_blocks", "aligned_blocks"].index(r["pattern"]), measures.index(r["topology"]))
    with (out / "corr_stability.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["Dataset", "Construction", "Location of the minimum", "Mechanism", "Measure", "Levels",
                    "Raw: smallest", "Raw: largest", "Raw: range", "Partial: levels defined", "Partial: smallest",
                    "Partial: largest", "Partial: range", "Rise of the lowest MAE"])
        for r in sorted(rows, key=order):
            n_partial = int(float(r["partial_spearman_n_defined"] or 0))
            w.writerow([DATASET[r["dataset_name"]], r["technique"], r["minimum_location"], MECH[r["pattern"]],
                        TOPOLOGY_NAMES[r["topology"]], int(float(r["n_levels"])),
                        three(num(r["spearman_min"])), three(num(r["spearman_max"])), three(num(r["spearman_range"])),
                        n_partial, three(num(r["partial_spearman_min"])), three(num(r["partial_spearman_max"])),
                        three(num(r["partial_spearman_range"])) if n_partial >= 2 else "",
                        three(num(r["mae_best_change"]))])
    return len(rows)


# --- maps of Figures 6.4, O.6 and O.7 (backbone_export/ of Results.zip) -----------------------------------------------
def read_npy(path):
    """A 2-D .npy matrix (C order) as a list of rows, with the standard library only."""
    import array
    import ast
    import struct
    raw = path.read_bytes()
    if raw[:6] != b"\x93NUMPY":
        raise ValueError(f"{path.name}: not a .npy file")
    hlen, start = (struct.unpack("<H", raw[8:10])[0], 10) if raw[6] == 1 else (struct.unpack("<I", raw[8:12])[0], 12)
    header = ast.literal_eval(raw[start:start + hlen].decode("latin1"))
    shape, descr = header["shape"], header["descr"]
    codes = {"f4": "f", "f8": "d", "i4": "i", "i8": "q", "u1": "B", "b1": "B", "i1": "b"}
    if header["fortran_order"] or len(shape) != 2 or descr[1:] not in codes:
        raise ValueError(f"{path.name}: unsupported matrix ({descr}, {shape})")
    a = array.array(codes[descr[1:]])
    a.frombytes(raw[start + hlen:])
    if (descr[0] == ">") != (sys.byteorder == "big") and descr[0] in "<>":
        a.byteswap()
    n, m = shape
    return [a[i * m:(i + 1) * m] for i in range(n)]


def edge_set(rows):
    """Unordered node pairs (i < j) connected in either direction."""
    n = len(rows)
    return {(i, j) for i in range(n) for j in range(i + 1, n) if rows[i][j] or rows[j][i]}


def tex_sections(text):
    """Rows of a LaTeX table with the dataset of their block ("AirQ" or "METR-LA", from the \\textit{...} headers)."""
    out, ds = [], None
    for line in text.splitlines():
        m = re.search(r"\\textit\{(AirQ|METR-LA)\}", line)
        if m and line.strip().startswith("\\multicolumn"):
            ds = m.group(1)
            continue
        for cells in tex_rows(line):
            out.append((ds, cells))
    return out


def km(a, b):
    """Great-circle distance in km between two (lon, lat) points."""
    p1, p2 = math.radians(a[1]), math.radians(b[1])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(b[0] - a[0]) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def percentile(values, q):
    v = sorted(values)
    pos = (len(v) - 1) * q / 100
    lo = math.floor(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def components(edges):
    """Number of connected components of the nodes with an edge, and their sizes, largest first."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        parent[find(a)] = find(b)
    sizes = {}
    for x in list(parent):
        r = find(x)
        sizes[r] = sizes.get(r, 0) + 1
    return sorted(sizes.values(), reverse=True)


def backbone_graphs(results, thesis, out, check):
    """edges.csv: the five selected graphs of each dataset (Table 6.3), rebuilt from the matrices of backbone_export/:
    each smaller graph is the core plus that graph without the core, and the largest graph is the edges common to all
    five plus the largest graph without the core. Compared with the matrices of the edges common to two and three graphs,
    with the edge counts of Table 6.3 and, if nodes.csv is in the export folder, with the distances and components of
    Tables O.12 and O.14."""
    import hashlib
    base = results / "backbone_export"
    man = {(r["dataset"], r["variant"]): r
           for r in csv.DictReader((base / "backbone_graphs_manifest.csv").open(encoding="utf-8"))}
    graphs, n_matrices = {}, 0
    for code, ds in DATASET.items():
        def matrix(variant, code=code):
            nonlocal n_matrices
            r = man[(code, variant)]
            path = base / r["file"]
            check(hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"],
                  f"{path.name}: checksum differs from backbone_graphs_manifest.csv")
            e = edge_set(read_npy(path))
            check(len(e) == int(r["edges"]), f"{path.name}: {len(e)} edges, {r['edges']} in the manifest")
            n_matrices += 1
            return e
        smaller = re.search(r"\(([^)]*)\)", man[(code, "k4")]["definition"]).group(1).split(", ")
        order = man[(code, "k5")]["definition"].split("all of ")[1].split(", ")
        largest = [g for g in order if g not in smaller][0]
        core, common5 = matrix("k4"), matrix("k5")
        g = {}
        for name in order:
            minus = matrix(name.lower().replace("-", "_") + "_minus_core")
            check(not (minus & core), f"{ds}: {name} without the core shares edges with the core")
            g[name] = minus | (core if name in smaller else common5)
        for k in (2, 3):
            common = set.intersection(*(g[x] for x in order[:k]))
            check(common == matrix(f"k{k}"), f"{ds}: edges common to {', '.join(order[:k])} differ from k{k}")
        check(set.intersection(*(g[x] for x in smaller)) == core, f"{ds}: the four smaller graphs do not give the core")
        graphs[ds] = (order, smaller, largest, g)

    # Table 6.3: edges of each graph
    rows = tex_sections((thesis / "tables/edge_graphs.tex").read_text(encoding="utf-8"))
    head = next(c for _, c in rows if c[0] == "Graph")
    j_edges, n_counts = head.index("Edges"), 0
    for ds, cells in rows:
        if ds in graphs and cells[0] in graphs[ds][3]:
            n_counts += 1
            check(len(graphs[ds][3][cells[0]]) == int(cells[j_edges]),
                  f"{ds} {cells[0]}: {len(graphs[ds][3][cells[0]])} edges, Table 6.3 {cells[j_edges]}")
    check(n_counts == 10, f"Table 6.3: {n_counts} graphs found instead of 10")
    note = (f"backbone_export: {n_matrices} matrices; the ten selected graphs rebuilt, compared with the edges common to "
            f"two and three graphs and with the edge counts of Table 6.3")

    # Tables O.12 and O.14, with the coordinates of nodes.csv
    nodes_path = out / "nodes.csv"
    if nodes_path.exists():
        xy = {}
        for r in csv.DictReader(nodes_path.open(encoding="utf-8")):
            xy[(r["dataset"], int(r["node"]))] = (float(r["lon"]), float(r["lat"]))
        n_values = 0

        def same(value, text, what):
            nonlocal n_values
            n_values += 1
            check(matches(value, text), f"{what}: {value} from the export, {text} in the thesis")

        def dist(ds, edges):
            return [km(xy[(ds, a)], xy[(ds, b)]) for a, b in edges]
        k_rows = tex_sections((thesis / "tables/edge_backbone_k.tex").read_text(encoding="utf-8"))
        words = {"Two": 2, "Three": 3, "Four": 4, "Five": 5}
        for ds, cells in k_rows:
            if ds in graphs and cells[0] in words:
                order, _, _, g = graphs[ds]
                k = words[cells[0]]
                common = set.intersection(*(g[x] for x in order[:k]))
                sizes = components(common)
                what = f"{ds}, {k} graphs (Table O.14)"
                check(cells[1] == order[k - 1], f"{what}: added graph {order[k - 1]}, table {cells[1]}")
                same(len(common), cells[2], what + " edges")
                same(100 * len(common) / len(g[order[0]]), cells[3], what + " share of the best graph")
                same(sum(sizes), cells[4], what + " nodes")
                same(len(sizes), cells[5].split("(")[0], what + " components")
                same(sizes[0], cells[5].split("(")[1].rstrip(")"), what + " largest component")
                same(statistics_median(dist(ds, common)), cells[6], what + " median distance")
        o_rows = tex_sections((thesis / "tables/edge_backbone.tex").read_text(encoding="utf-8"))
        counts = {"Four (core)": 4, "Three": 3, "Two": 2, "One": 1}
        for ds, cells in o_rows:
            if ds not in graphs:
                continue
            order, smaller, _, g = graphs[ds]
            n = sum(1 for d, _ in xy if d == ds)
            if cells[0] in counts:
                c = counts[cells[0]]
                edges = [e for e in set.union(*(g[x] for x in smaller)) if sum(e in g[x] for x in smaller) == c]
            elif cells[0].endswith("without the core"):
                edges = list(g[cells[0].split(" without")[0]] - g[smaller[0]].intersection(*(g[x] for x in smaller)))
            elif cells[0] == "All node pairs":
                edges = [(a, b) for a in range(n) for b in range(a + 1, n)]
            else:
                continue
            what = f"{ds}, {cells[0]} (Table O.12)"
            d = dist(ds, edges)
            same(len(edges), cells[1], what + " edges")
            same(statistics_median(d), cells[2], what + " median distance")
            same(percentile(d, 90), cells[3], what + " 90th percentile")
        note += f"; {n_values} counts, distances and components of Tables O.12 and O.14 compared, with nodes.csv"
    else:
        note += "; nodes.csv missing, so the distances of Tables O.12 and O.14 are not compared"
    check.notes.append(note)

    with (out / "edges.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "graph", "source", "target"])
        n = 0
        for ds, (order, _, _, g) in graphs.items():
            for name in order:
                for a, b in sorted(g[name]):
                    w.writerow([ds, name, a, b])
                    n += 1
    return n


def statistics_median(values):
    return percentile(values, 50)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True, help="the folder of Results.zip, unpacked")
    ap.add_argument("--thesis", required=True, help="the LaTeX tree of the thesis")
    ap.add_argument("--out", required=True, help="the export folder (created if needed)")
    ap.add_argument("--robustness", help="the folder robustness_outputs, unpacked (Figure O.8, Tables O.8 and O.19)")
    args = ap.parse_args(argv)
    results, thesis, out = Path(args.results), Path(args.thesis), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    check = Checks()
    written = dt.date.today().isoformat()
    try:
        before = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        before = {}
    manifest = {
        "sweep_metrics.csv": dict(rows=sweep_metrics(results, thesis, out, check), source="tables/pred_secondary.csv",
                                  note="main condition: RMSE, RMSE/MAE, MRE, Pearson correlation and C_b at every s"),
        "rob_sweeps.csv": dict(rows=rob_sweeps(results, thesis, out, check),
                               source="open_questions_outputs/oq0_runs.csv (search = grid)",
                               note="test MAE of every grid run in the seven missingness conditions"),
        "node_overlap_stats.csv": dict(rows=node_overlap_stats(results, thesis, out, check),
                                       source="figures/ann_node_overlap.html",
                                       note="box statistics of Figure O.5: mean, median, quartiles, 10th and 90th "
                                            "percentiles"),
    }
    if (results / "backbone_export/backbone_graphs_manifest.csv").exists():
        manifest["edges.csv"] = dict(
            rows=backbone_graphs(results, thesis, out, check),
            source="backbone_export/ (core, edges common to all five graphs, each graph without the core)",
            note="edges of the five selected graphs of each dataset (Table 6.3) as unordered node pairs")
    if args.robustness:
        rob = Path(args.robustness)
        manifest["topology_sweeps.csv"] = dict(
            rows=topology_sweeps(rob, thesis, out, check), source="robustness_outputs/rob_mae_sweeps.csv",
            note="seven topology measures at the 19 intermediate levels, main condition (30% MCAR blocks); path length "
                 "of GEO-K and GEO-T of METR-LA left empty, as in Figure O.8")
        manifest["graphs_conditions.csv"] = dict(
            rows=graphs_conditions(rob, thesis, out, check), source="robustness_outputs/rob_within.csv",
            note="each selected graph compared with the same construction at 30% MCAR blocks and at the previous level, "
                 "at the s of the main condition and at the lowest-MAE s")
        manifest["corr_stability.csv"] = dict(
            rows=corr_stability(rob, thesis, out, check), source="robustness_outputs/rob_corr_stability.csv",
            note="range of the raw and partial Spearman coefficients across the levels of each mechanism; partial "
                 "range only where defined at two levels or more")
    for v in manifest.values():
        v["written"] = written
    # the files that this run does not write stay, with their entries (the robustness outputs without --robustness,
    # nodes.csv, and the files of the notebook cell)
    for name, entry in before.items():
        if name not in manifest and (out / name).exists():
            manifest[name] = entry
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    for note in check.notes:
        print("checked:", note)
    for f in check.failures:
        print("DIFFERS:", f)
    print(f"{out}: {', '.join(manifest)}; {len(check.failures)} difference(s) from the thesis")
    return 1 if check.failures else 0


if __name__ == "__main__":
    sys.exit(main())
