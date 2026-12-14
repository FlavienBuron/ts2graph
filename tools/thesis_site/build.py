#!/usr/bin/env python3
"""Builds the thesis section of the dashboard (the online appendix) from a compiled thesis tree.

    python tools/thesis_site/build.py --thesis ../MasterThesis --out docs/thesis/v1 \
        [--export dashboard_export] [--doi 10.5281/zenodo.NNNN] [--pdf ../MasterThesis/main.pdf]

--thesis  the LaTeX tree after a complete build (main.aux, chapters/*.aux and main.bbl are read for the numbers of the
          tables, figures and sections, and for the citation numbers).
--export  the folder written by the export cell (export_dashboard_data.py). Without it, the items whose values are in
          no table of the thesis show the figure of the PDF, or a notice for the three tables of the online appendix
          that have no figure.
--pdf     copies the PDF of the thesis into the site (thesis.pdf) and links the Home page and the section references to it.

Every value shown comes from the thesis build (tables/*.tex, the tabulars typed into the chapters) or from the export;
nothing is typed into this script. verify.py compares the pages with the thesis tables afterwards.
"""
import argparse
import csv
import datetime as dt
import html
import io
import json
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import figures as F  # noqa: E402
from items import chapter_items, moved_text, online_items  # noqa: E402
from latex import (UNKNOWN, Context, add_bib_fallbacks, command_args, html_text, plain_text,  # noqa: E402
                   read_citations, read_labels)
from tables import parse_table, part_csv  # noqa: E402

GENERATOR_VERSION = "1.3"

# ----------------------------------------------------------------------------------------------------------------
# structure of the site: pages, their items (by label, in reading order) and their introductions (LaTeX)
# ----------------------------------------------------------------------------------------------------------------
PAGES = [
    dict(file="setup.html", title="Data and setup", items=[
        "tab:datasets", "tab:ann-impl-intervals", "tab:ann-obs", "tab:ann-ed-norm", "tab:ann-edk-edges",
        "tab:ann-geo-indeg"],
         intro=r"The datasets (Section~\ref{subsec:datasets}), the intervals removed by the aligned blocks "
               r"(Annex~\ref{ann:implementation}) and the properties of the constructions that the analysis of "
               r"Chapter~\ref{chap:res} uses (Annex~\ref{ann:constructions})."),
    dict(file="sweeps.html", title="Selection and sweeps", items=[
        "tab:selection", "tab:pred-minima", "fig:mae-landscape", "ofig:ccc-sweep", "tab:ann-secondary",
        "otab:sweep-mae-airq", "otab:sweep-mae-metrla", "otab:sweep-ccc-airq", "otab:sweep-ccc-metrla",
        "otab:sweep-density-airq", "otab:sweep-density-metrla", "otab:further-metrics"],
         intro=r"The selected configuration of each construction, the imputation error along the sparsification sweep "
               r"under the main condition (MCAR blocks, 30\%) and the secondary metrics (Section~\ref{sec:pred-perf} "
               r"and Annex~\ref{ann:mae_sweeps})."),
    dict(file="robustness.html", title="Robustness", items=[
        "fig:rob-mae", "tab:ann-rob-mae-airq", "tab:ann-rob-mae-metrla", "tab:ann-rob-config",
        "ofig:rob-sweeps-selected", "ofig:rob-sweeps-airq", "ofig:rob-sweeps-metrla", "tab:rob-coverage-split",
        "tab:ann-rob-coverage", "otab:graphs-conditions"],
         intro=r"The error of the constructions under the other missingness conditions, MCAR blocks at 50\% and 70\% "
               r"of the entries and aligned blocks at 10\% to 90\% of the series (Sections~\ref{sec:robustness}, "
               r"\ref{sub:rob_mechanism} and~\ref{sub:observed-neighbors}, Annex~\ref{ann:robustness})."),
    dict(file="edges.html", title="Edges and the core", items=[
        "tab:edge-graphs", "fig:edge-overlap", "tab:ann-edge-pairs", "tab:ann-node-airq", "tab:ann-node-metrla",
        "ofig:node-overlap", "otab:edge-nbhd", "fig:edge-backbone-map", "tab:edge-frequency", "otab:freq-five",
        "otab:edge-backbone", "otab:edge-own", "otab:edge-backbone-k", "ofig:backbone-k-airq",
        "ofig:backbone-k-metrla", "fig:edge-descriptors", "tab:ann-desc-airq-4", "tab:ann-desc-metrla-4",
        "otab:desc-five-airq", "otab:desc-five-metrla", "tab:edge-probabilities", "otab:tests-airq",
        "otab:tests-metrla", "otab:prob-five", "tab:edge-backbone-runs", "tab:edge-backbone-seeds"],
         intro=r"The edges of the selected graphs: the overlap of the graphs, the edges that several graphs share (the "
               r"core), their descriptors, and the runs with graphs derived from the selected configurations "
               r"(Section~\ref{sec:explain} and Annex~\ref{ann:edge_level})."),
    dict(file="topology.html", title="Topology", items=[
        "tab:optimal-topo", "@text:topology-selected", "fig:spearman", "fig:partial_spearman", "ofig:topo-sweeps",
        "otab:corr-stability"],
         intro=r"The topology of the selected graphs, measure by measure, and the correlations between the topology "
               r"measures and the MAE along the sweep (Section~\ref{sec:topo-perf-asso} and Annex~\ref{ann:topo})."),
    dict(file="additional.html", title="Additional experiments", items=[
        "tab:ann-val-selection", "otab:val-ranks", "tab:ann-ed-divided", "otab:sweep-ed-divided",
        "tab:ann-geo-symmetric", "otab:sweep-geo-symmetric", "tab:ann-grid-selection", "tab:ann-selfloops",
        "tab:ann-layers", "otab:depth-sweep"],
         intro=r"The additional experiments of Annex~\ref{ann:add}: selection by the validation error, the divided "
               r"Euclidean distance, the symmetrized geographic graphs of METR-LA, self-loops and two layers."),
]

# charts built from the thesis tables (kind, options)
TABLE_CHARTS = {
    "fig:mae-landscape": ("sweep", dict(default="mae")),
    "ofig:ccc-sweep": ("sweep", dict(default="ccc")),
    "otab:sweep-mae-airq": ("sweep", dict(default="mae", datasets=["AirQ"], only="mae")),
    "otab:sweep-mae-metrla": ("sweep", dict(default="mae", datasets=["METR-LA"], only="mae")),
    "otab:sweep-ccc-airq": ("sweep", dict(default="ccc", datasets=["AirQ"], only="ccc")),
    "otab:sweep-ccc-metrla": ("sweep", dict(default="ccc", datasets=["METR-LA"], only="ccc")),
    "otab:sweep-density-airq": ("sweep", dict(default="density", datasets=["AirQ"], only="density")),
    "otab:sweep-density-metrla": ("sweep", dict(default="density", datasets=["METR-LA"], only="density")),
    "fig:rob-mae": ("rob_mae", {}),
    "tab:ann-rob-mae-airq": ("condition_heatmap", dict(dataset="AirQ")),
    "tab:ann-rob-mae-metrla": ("condition_heatmap", dict(dataset="METR-LA")),
    "fig:edge-overlap": ("edge_overlap", {}),
    "tab:ann-edge-pairs": ("pair_matrix", dict(measures=["J", "J/J_max", "O", "|A ∩ B|", "ΔMAE"], grouped=True)),
    "tab:ann-node-airq": ("pair_matrix", dict(measures=["Jaccard index / mean", "Jaccard index / median",
                                                        "Overlap coefficient / mean", "Overlap coefficient / median",
                                                        "Degree correlation / Spearman"], dataset="AirQ")),
    "tab:ann-node-metrla": ("pair_matrix", dict(measures=["Jaccard index / mean", "Jaccard index / median",
                                                          "Overlap coefficient / mean", "Overlap coefficient / median",
                                                          "Degree correlation / Spearman"], dataset="METR-LA")),
    "otab:edge-nbhd": ("pair_matrix", dict(measures=["Edge in both graphs / mean", "Edge in one graph / mean"],
                                           pair_col=1, by_first_col=True)),
    "fig:edge-descriptors": ("descriptors", {}),
    "fig:spearman": ("spearman", dict(section="A.")),
    "fig:partial_spearman": ("spearman", dict(section="B.")),
    "otab:sweep-ed-divided": ("variant_sweep", {}),
    "otab:sweep-geo-symmetric": ("variant_sweep", {}),
    "otab:depth-sweep": ("depth", {}),
}
# charts built from the analysis export
EXPORT_CHARTS = {
    "fig:edge-backbone-map": "map_core",
    "ofig:backbone-k-airq": "map_k",
    "ofig:backbone-k-metrla": "map_k",
    "ofig:rob-sweeps-selected": "rob_sweeps_selected",
    "ofig:rob-sweeps-airq": "rob_sweeps",
    "ofig:rob-sweeps-metrla": "rob_sweeps",
    "ofig:node-overlap": "node_overlap",
    "ofig:topo-sweeps": "topo_sweeps",
}
# tables of the online appendix whose values come only from the export
EXPORT_TABLES = {
    "otab:further-metrics": "sweep_metrics.csv",
    "otab:graphs-conditions": "graphs_conditions.csv",
    "otab:corr-stability": "corr_stability.csv",
}
# panels of Figure O.2 (caption of the figure)
ROB_SELECTED_CASES = [("AirQ", "GEO-K", "MCAR blocks"), ("METR-LA", "GEO-T", "MCAR blocks"),
                      ("AirQ", "SED-K", "Aligned blocks"), ("AirQ", "SED-T", "MCAR blocks")]
# supplementary tables shown with an item (the caption of O.18 refers to them by file name)
EXTRA_TABLES = {
    "otab:prob-five": [("tables/ann_tests_airq", "Cliff's δ and Holm-adjusted p-values with all five graphs, AirQ"),
                       ("tables/ann_tests_metrla", "Cliff's δ and Holm-adjusted p-values with all five graphs, METR-LA")],
}
# titles of the further table files of an item that inputs several
EXTRA_TITLES = {"tables/ann_tests_metrla": "METR-LA", "tables/ann_tests_airq": "AirQ"}
CAPTION_REPLACE = {
    "otab:prob-five": (r"in tables/ann_tests_airq.tex and tables/ann_tests_metrla.tex", "in the two tables below"),
}
PAGE_OF_DATASET = {"airq": "AirQ", "metrla": "METR-LA", "metr-la": "METR-LA", "metr_la": "METR-LA"}


# ----------------------------------------------------------------------------------------------------------------
def esc(s):
    return html.escape(str(s), quote=True)


class Build:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.thesis).resolve()
        self.out = Path(args.out).resolve()
        self.export = Path(args.export).resolve() if args.export else None
        self.labels = read_labels(self.root)
        self.cites = read_citations(self.root)
        self.report = []
        self._rob_checked = False
        self.items = {}
        for it in chapter_items(self.root, self.labels) + online_items(self.root, self.labels):
            self.items[it.label] = it
        self.listed_short = {}
        self.page_of = {}
        for p in PAGES:
            for lab in p["items"]:
                self.page_of[lab] = p["file"]
        links, aliases = {}, {}
        for lab, it in self.items.items():
            if lab in self.page_of:
                links[lab] = f"{self.page_of[lab]}#{it.anchor}"
            if it.float_label:
                aliases[it.float_label] = lab
        self.pdf_url = "thesis.pdf" if args.pdf else None
        cited_anywhere = set()
        src = (self.root / "chapters" / "online-appendix-source.tex").read_text(encoding="utf-8")
        for k in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", src):
            cited_anywhere.update(x.strip() for x in k.split(","))
        add_bib_fallbacks(self.root, self.cites, cited_anywhere)
        self.ctx = Context(self.labels, self.cites, links, aliases, self.pdf_url, args.online_url)
        self.meta = self.read_meta()
        self.tables = {}
        self.chart_specs = {}
        self.cited = set()

    # -- thesis metadata --------------------------------------------------------------------------------------
    def read_meta(self):
        text = (self.root / "main.tex").read_text(encoding="utf-8")
        meta = {}
        for key in ("title", "subtitle", "thesistype", "author"):
            m = re.search(r"\\" + key + r"\{", text)
            if m:
                _, a, _ = command_args(text, m.end() - 1, 1, 0)
                meta[key] = plain_text(a[0])
        sup = []
        for key in ("supervisor", "cosupervisori", "cosupervisorii"):
            m = re.search(r"\\" + key + r"\{", text)
            if m:
                _, a, _ = command_args(text, m.end() - 1, 3, 0)
                sup.append((plain_text(a[0] + " " + a[1]), plain_text(a[2])))
        meta["supervisors"] = sup
        pdf = self.root / "main.pdf"
        meta["thesis_date"] = dt.date.fromtimestamp(pdf.stat().st_mtime).isoformat() if pdf.exists() else ""
        return meta

    # -- tables -----------------------------------------------------------------------------------------------
    def table_of(self, item):
        """Parsed table of an item: its \\input table file or its inline tabular."""
        if item.label in self.tables:
            return self.tables[item.label]
        t = None
        files = [i for i in item.inputs if i.startswith("tables/")]
        if files:
            path = self.root / (files[0] + ".tex")
            t = parse_table(path.read_text(encoding="utf-8"), self.ctx, files[0])
            t.file_text = path.read_text(encoding="utf-8")
        elif item.inline_tabular:
            t = parse_table(item.body, self.ctx, item.label)
            t.file_text = item.body
        if t is not None:
            t.stand_in = "STAND-IN" in getattr(t, "file_text", "")
        self.tables[item.label] = t
        return t

    def table_file(self, name):
        path = self.root / (name + ".tex")
        return parse_table(path.read_text(encoding="utf-8"), self.ctx, name)

    # -- export -----------------------------------------------------------------------------------------------
    def read_export(self, name):
        if not self.export:
            return None
        path = self.export / name
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k, v in list(r.items()):
                r[k] = _auto(v)
            if "dataset" in r:
                r["dataset"] = PAGE_OF_DATASET.get(str(r["dataset"]).lower(), r["dataset"])
        return rows

    # -- charts -----------------------------------------------------------------------------------------------
    def sweep_inputs(self):
        get = lambda lab: self.table_of(self.items[lab])  # noqa: E731
        sweeps = {"mae": {}, "ccc": {}, "density": {}}
        for metric in sweeps:
            for ds, suffix in (("AirQ", "airq"), ("METR-LA", "metrla")):
                lab = f"otab:sweep-{metric}-{suffix}"
                if lab in self.items and get(lab):
                    sweeps[metric][ds] = F.sweep_values(get(lab))
        extra = self.read_export("sweep_metrics.csv")
        if extra:
            metrics = [k for k in extra[0] if k not in ("dataset", "construction", "s") and isinstance(extra[0][k], (int, float))]
            for m in metrics:
                d = {}
                for r in extra:
                    d.setdefault(r["dataset"], {}).setdefault(r["construction"], []).append((r["s"], r[m]))
                for ds in d:
                    for c in d[ds]:
                        d[ds][c].sort(key=lambda p: p[0])
                sweeps[m] = d
        minima = F.minima_s(get("tab:pred-minima"))
        return sweeps, sweeps["density"], minima

    def build_chart(self, item):
        lab = item.label
        if lab in TABLE_CHARTS:
            kind, opt = TABLE_CHARTS[lab]
            if kind == "sweep":
                sweeps, density, minima = self.sweep_inputs()
                if opt.get("only"):
                    sweeps = {opt["only"]: sweeps[opt["only"]]}
                return F.sweep_chart(sweeps, density, minima, datasets=opt.get("datasets", F.DATASETS),
                                     default=opt["default"])
            if kind == "rob_mae":
                return F.rob_mae_chart({"AirQ": self.table_of(self.items["tab:ann-rob-mae-airq"]),
                                        "METR-LA": self.table_of(self.items["tab:ann-rob-mae-metrla"])})
            if kind == "condition_heatmap":
                return F.condition_heatmap(self.table_of(item), opt["dataset"])
            if kind == "edge_overlap":
                return F.edge_overlap_chart(self.table_of(self.items["tab:ann-edge-pairs"]))
            if kind == "pair_matrix":
                part = self.table_of(item).parts[0]
                if opt.get("grouped"):
                    order = self._graph_order()
                    return F.pair_matrix_chart(part, opt["measures"], datasets=F.DATASETS,
                                               dataset_of_row=lambda r: r.groups[-1] if r.groups else None,
                                               order_by=lambda ds, g: sorted(g, key=lambda x: order.get((ds, x), 99)))
                if opt.get("by_first_col"):
                    order = self._graph_order()
                    return F.pair_matrix_chart(part, opt["measures"], datasets=F.DATASETS, pair_col=opt["pair_col"],
                                               dataset_of_row=lambda r: r.cells[0].text,
                                               order_by=lambda ds, g: sorted(g, key=lambda x: order.get((ds, x), 99)))
                order = self._graph_order()
                ds = opt["dataset"]
                return F.pair_matrix_chart(part, opt["measures"],
                                           order_by=lambda _, g: sorted(g, key=lambda x: order.get((ds, x), 99)))
            if kind == "descriptors":
                return F.descriptor_chart({"AirQ": self.table_of(self.items["tab:ann-desc-airq-4"]),
                                           "METR-LA": self.table_of(self.items["tab:ann-desc-metrla-4"])})
            if kind == "spearman":
                corr = self.table_file("tables/ann_topo_corr")
                return F.spearman_chart(corr, opt["section"], item.title)
            if kind == "variant_sweep":
                return F.variant_sweep_chart(self.table_of(item).parts[0])
            if kind == "depth":
                return F.depth_chart(self.table_of(item).parts[0])
        if lab in EXPORT_CHARTS:
            return self.export_chart(item, EXPORT_CHARTS[lab])
        return None

    def _graph_order(self):
        """(dataset, graph) -> rank by number of edges, from Table 6.3 (the order of Figure 6.3)."""
        part = self.table_of(self.items["tab:edge-graphs"]).parts[0]
        j = F.col_index(part, "Edges")
        order = {}
        for ds in F.DATASETS:
            rows = [r for r in part.data_rows() if r.groups and r.groups[-1] == ds]
            for k, r in enumerate(sorted(rows, key=lambda r: r.cells[j].num or 0)):
                order[(ds, r.cells[0].text)] = k
        return order

    def _selected_graphs(self, ds):
        """The five graphs of a dataset (Table 6.3) by MAE, the largest graph, the most accurate graph."""
        part = self.table_of(self.items["tab:edge-graphs"]).parts[0]
        jm, je = F.col_index(part, "MAE"), F.col_index(part, "Edges")
        rows = [r for r in part.data_rows() if r.groups and r.groups[-1] == ds]
        by_mae = sorted(rows, key=lambda r: r.cells[jm].num)
        largest = max(rows, key=lambda r: r.cells[je].num).cells[0].text
        names = [r.cells[0].text for r in by_mae]
        return names, largest, names[0]

    def export_chart(self, item, kind):
        if kind in ("map_core", "map_k"):
            nodes, edges = self.read_export("nodes.csv"), self.read_export("edges.csv")
            if not nodes or not edges:
                return None
            node_xy = {(r["dataset"], str(r["node"])): (r["lon"], r["lat"], r.get("name", r["node"])) for r in nodes}
            graphs = {}
            for r in edges:
                a, b = sorted((str(r["source"]), str(r["target"])))
                if a != b:
                    graphs.setdefault((r["dataset"], r["graph"]), set()).add((a, b))
            if kind == "map_core":
                return self._map_core(node_xy, graphs)
            ds = "AirQ" if item.label.endswith("airq") else "METR-LA"
            return self._map_k(ds, node_xy, graphs, item)
        if kind in ("rob_sweeps", "rob_sweeps_selected"):
            rows = self.read_export("rob_sweeps.csv")
            if not rows:
                return None
            if not self._rob_checked:
                self._rob_checked = True
                self._check_rob_minima(rows)
            if kind == "rob_sweeps_selected":
                return F.rob_sweeps_chart(rows, cases=ROB_SELECTED_CASES)
            ds = "AirQ" if item.label.endswith("airq") else "METR-LA"
            return F.rob_sweeps_chart(rows, datasets=[ds])
        if kind == "node_overlap":
            rows = self.read_export("node_overlap.csv")
            if rows:
                stats = F.node_overlap_stats(rows)
            else:               # the statistics of the figure only (mean, median, quartiles, 10th and 90th percentiles)
                srows = self.read_export("node_overlap_stats.csv")
                if not srows:
                    return None
                stats = {(r["dataset"], str(r["pair"]), str(r["measure"]).lower()):
                         dict(n=r.get("n"), mean=r["mean"], med=r["median"], q1=r["q1"], q3=r["q3"], lo=r["p10"],
                              hi=r["p90"]) for r in srows}
            stats, order = self._node_pairs(stats)
            shaded = {}
            for ds in list(order):
                _, largest, _ = self._selected_graphs(ds)
                with_largest = [p for p in order[ds] if largest in [x.strip() for x in p.split("/")]]
                order[ds] = [p for p in order[ds] if p not in with_largest] + with_largest
                shaded[ds] = set(with_largest)
            return F.node_overlap_chart(stats, order, shaded)
        if kind == "topo_sweeps":
            rows = self.read_export("topology_sweeps.csv")
            if not rows:
                return None
            _, _, minima = self.sweep_inputs()
            return F.topology_sweeps_chart(rows, minima)
        return None

    def _node_pairs(self, stats):
        """Names the pairs of the node-level statistics as in Tables A.8 and A.9 (whatever the order of the two graphs),
        checks their means and medians against these tables, and returns (statistics, order of the rows)."""
        order, canon_stats = {}, dict(stats)
        for ds, lab in (("AirQ", "tab:ann-node-airq"), ("METR-LA", "tab:ann-node-metrla")):
            if lab not in self.items:
                continue
            part = self.table_of(self.items[lab]).parts[0]
            table_rows = [r for r in part.data_rows() if "/" in r.cells[0].text]
            canon = {frozenset(x.strip() for x in r.cells[0].text.split("/")): r.cells[0].text for r in table_rows}
            for (d, pair, measure) in list(canon_stats):
                if d != ds:
                    continue
                name = canon.get(frozenset(x.strip() for x in re.split(r"/| vs ", pair)))
                if name and name != pair:
                    canon_stats[(d, name, measure)] = canon_stats.pop((d, pair, measure))
            order[ds] = [r.cells[0].text for r in table_rows]
            failed, checked = [], 0
            for tr in table_rows:
                pair = tr.cells[0].text
                for measure, head in (("jaccard", "Jaccard index"), ("overlap", "Overlap coefficient")):
                    st = canon_stats.get((ds, pair, measure))
                    if not st:
                        failed.append(f"{pair} {head.lower()} missing")
                        continue
                    for stat, value in (("mean", st.get("mean")), ("median", st.get("med"))):
                        cell = tr.cells[F.col_index(part, f"{head} / {stat}")]
                        if cell.num is None or not isinstance(value, (int, float)):
                            continue
                        decimals = len(cell.text.split(".")[1]) if "." in cell.text else 0
                        checked += 1
                        if abs(value - cell.num) > 0.5 * 10 ** -decimals + 1e-9:
                            failed.append(f"{pair} {head.lower()} {stat} {value:.{decimals}f} (table {cell.text})")
            title = self.items[lab].title
            if failed:
                more = f" and {len(failed) - 3} more" if len(failed) > 3 else ""
                self.report.append(f"CHECK FAILED: node-level values of {ds} from the export differ from {title}: "
                                   f"{'; '.join(failed[:3])}{more}")
            else:
                self.report.append(f"check ok: node-level means and medians of {ds} ({checked} values, {title})")
        return canon_stats, order

    def _check_rob_minima(self, rows):
        """The lowest MAE of every construction in every condition of rob_sweeps.csv against Tables A.13 and A.14."""
        by = {}
        for r in rows:
            if isinstance(r.get("mae"), (int, float)) and r["s"] > 0:
                by.setdefault((r["dataset"], r["construction"], r["mechanism"], int(r["level"])), []).append(r["mae"])
        for ds, lab in (("AirQ", "tab:ann-rob-mae-airq"), ("METR-LA", "tab:ann-rob-mae-metrla")):
            if lab not in self.items:
                continue
            part = self.table_of(self.items[lab]).parts[0]
            cols = F.condition_columns(part)
            failed, checked = [], 0
            for row in part.data_rows():
                cons = row.cells[0].text
                if not re.fullmatch(r"(GEO|PS|ED|SED)-[KT]", cons):
                    continue
                for mech, lvl, j, _ in cols:
                    cell = row.cells[j]
                    vals = by.get((ds, cons, mech, int(lvl)))
                    if cell.num is None:
                        continue
                    if not vals:
                        failed.append(f"{cons} {mech} {lvl}% missing")
                        continue
                    decimals = len(cell.text.split("(")[0].strip().split(".")[1]) if "." in cell.text else 0
                    checked += 1
                    if abs(min(vals) - cell.num) > 0.5 * 10 ** -decimals + 1e-9:
                        failed.append(f"{cons} {mech} {lvl}%: {min(vals):.{decimals}f} (table {cell.text.split('(')[0].strip()})")
            title = self.items[lab].title
            if failed:
                self.report.append(f"CHECK FAILED: lowest MAE of the sweeps of rob_sweeps.csv differs from {title}: "
                                   + "; ".join(failed))
            else:
                self.report.append(f"check ok: lowest MAE of every construction and condition of {ds} ({checked} "
                                   f"values, {title})")

    def _map_core(self, node_xy, graphs):
        panels = []
        for ds in F.DATASETS:
            names, largest, best = self._selected_graphs(ds)
            smaller = [g for g in names if g != largest]
            sets = [graphs.get((ds, g)) for g in smaller]
            if any(s is None for s in sets):
                self.report.append(f"map: graphs of {ds} missing in edges.csv ({smaller})")
                return None
            core = set.intersection(*sets)
            self._check_count(f"core of {ds}", len(core), "otab:edge-backbone", ds, "Four (core)", "Edges")
            other = graphs[(ds, best)] - core
            ns = [n for (d, n) in node_xy if d == ds]
            title = f"{ds}, {best}"
            if ds == "AirQ":
                north, south = _split_by_latitude([(n, node_xy[(ds, n)][1]) for n in ns])
                panels.append((f"{ds}-north", f"(a) {title}, northern stations ({len(north)})", core, other, north))
                panels.append((f"{ds}-south", f"(b) {title}, southern stations ({len(south)})", core, other, south))
            else:
                panels.append((ds, f"(c) {title} ({len(ns)} sensors)", core, other, ns))
        nodes = {n: v for (d, n), v in node_xy.items()}
        # node ids may repeat across datasets: build one chart per panel with the nodes of its dataset
        spec = {"controls": [], "views": {}, "height": 640}
        opts = []
        for key, title, hi, ctx, subset in panels:
            ds = key.split("-")[0] if key.startswith("AirQ") else "METR-LA"
            sub_nodes = {n: node_xy[(ds, n)] for n in subset}
            one = F.map_chart(sub_nodes, [(key, title, hi, ctx, subset)], names=F.CORE_NAMES)
            spec["views"].update(one["views"])
            opts.append([key, title])
        spec["controls"] = [dict(id="panel", label="Panel", options=opts, value=opts[0][0])]
        return spec

    def _map_k(self, ds, node_xy, graphs, item):
        names, largest, best = self._selected_graphs(ds)
        order = [g for g in names if g != largest] + [largest]
        if any((ds, g) not in graphs for g in order):
            self.report.append(f"map: graphs of {ds} missing in edges.csv ({order})")
            return None
        ns = [n for (d, n) in node_xy if d == ds]
        sub_nodes = {n: node_xy[(ds, n)] for n in ns}
        regions = [("all", "", ns)]
        if ds == "AirQ":      # as in the PDF and in Figure 6.4: northern and southern stations apart
            north, south = _split_by_latitude([(n, node_xy[(ds, n)][1]) for n in ns])
            regions = [("north", f"Northern stations ({len(north)})", north),
                       ("south", f"Southern stations ({len(south)})", south)]
        panels, k_options = [], []
        common = graphs[(ds, order[0])]
        for k in range(1, len(order)):
            common = common & graphs[(ds, order[k])]
            label = ", ".join(order[: k + 1])
            self._check_count(f"edges common to {label}", len(common), "otab:edge-backbone-k", ds,
                              ["Two", "Three", "Four", "Five"][k - 1], "Edges")
            other = graphs[(ds, best)] - common
            title = f"{label}: {len(common):,} common edges"
            k_options.append([f"k{k + 1}", title])
            for rk, _, subset in regions:
                key = f"k{k + 1}" if rk == "all" else f"k{k + 1}|{rk}"
                panels.append((key, title, set(common), other, subset))
        spec = F.map_chart(sub_nodes, panels)
        spec["controls"] = [dict(id="graphs", label="Graphs", options=k_options, value=k_options[0][0])]
        if len(regions) > 1:
            spec["controls"].append(dict(id="region", label="Stations", options=[[rk, rl] for rk, rl, _ in regions],
                                         value=regions[0][0]))
        return spec

    def _check_count(self, what, value, table_label, ds, row_label, col):
        """Compares a count computed from the export with the thesis table that prints it."""
        try:
            part = self.table_of(self.items[table_label]).parts[0]
            j = F.col_index(part, col)
            for r in part.data_rows():
                if r.groups and ds in r.groups[-1] and r.cells[0].text == row_label:
                    if r.cells[j].num != value:
                        self.report.append(f"CHECK FAILED: {what} = {value} from the export, {r.cells[j].text} in "
                                           f"{self.items[table_label].title}")
                    else:
                        self.report.append(f"check ok: {what} = {value} ({self.items[table_label].title})")
                    return
        except Exception as e:  # noqa: BLE001
            self.report.append(f"check skipped for {what}: {e}")

    # -- images of the PDF figures ----------------------------------------------------------------------------
    def figure_image(self, item):
        """Copies the figure file of the PDF (PNG, or the first page of a PDF figure converted with pdftoppm) to
        img/<anchor>.png, at most 1600 px wide. Returns the relative path or None."""
        if not item.graphics:
            return None
        g = item.graphics[0]
        src_png = self.root / (g + ".png")
        src_pdf = self.root / (g + ".pdf")
        dst = self.out / "img" / f"{item.anchor}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src_png.exists():
            try:
                from PIL import Image
                im = Image.open(src_png).convert("RGB")
                if im.width > 1600:
                    im = im.resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS)
                im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(dst, optimize=True)
            except ImportError:
                shutil.copyfile(src_png, dst)
            return f"img/{dst.name}"
        if src_pdf.exists() and shutil.which("pdftoppm"):
            subprocess.run(["pdftoppm", "-png", "-r", "160", "-singlefile", "-scale-to-x", "1600", "-scale-to-y", "-1",
                            str(src_pdf), str(dst.with_suffix(""))], check=True)
            return f"img/{dst.name}"
        self.report.append(f"no image for {item.title} ({g})")
        return None

    # -- html -------------------------------------------------------------------------------------------------
    def table_html(self, table, item_id, src_kind="main"):
        out = []
        for k, part in enumerate(table.parts):
            ncols = part.ncols
            out.append(f'<div class="table-wrap"><table class="data" data-sortable="1" data-src="{esc(src_kind)}">')
            out.append("<thead>")
            for i, row in enumerate(part.header):
                last = i == len(part.header) - 1
                out.append("<tr>")
                col = 0
                for c in row:
                    attrs = f' colspan="{c.span}"' if c.span > 1 else ""
                    align = (c.align or part.aligns[min(col, ncols - 1)])
                    cls = f"a-{align}"
                    if last and c.span == 1:
                        label = part.columns[col]["text"] if col < len(part.columns) else ""
                        out.append(f'<th class="{cls} sortable" data-col="{col}" scope="col" aria-sort="none">'
                                   f'<button type="button" title="Sort by {esc(label)}">{c.html or "&nbsp;"}'
                                   f'<span class="arrow" aria-hidden="true"></span></button></th>')
                    else:
                        out.append(f'<th class="{cls}"{attrs} scope="col">{c.html}</th>')
                    col += c.span
                out.append("</tr>")
            out.append("</thead>")
            current = None
            open_body = False
            for r in part.rows:
                if r.kind == "group":
                    if open_body:
                        out.append("</tbody>")
                    cls = "section" if r.level == 0 else "group"
                    out.append(f'<tbody class="{cls}-head"><tr class="{cls}"><th colspan="{ncols}" scope="rowgroup">'
                               f"{r.cells[0].html}</th></tr></tbody>")
                    open_body = False
                    continue
                if not open_body or (r.rule_before and current is not None):
                    if open_body:
                        out.append("</tbody>")
                    out.append('<tbody class="rows">')
                    open_body = True
                current = r
                trc = ' class="space"' if r.space_before else ""
                out.append(f"<tr{trc}>")
                col = 0
                for c in r.cells:
                    align = c.align or part.aligns[min(col, ncols - 1)]
                    attrs = f' colspan="{c.span}"' if c.span > 1 else ""
                    cls = [f"a-{align}"]
                    if c.filled:
                        cls.append("filled")
                    if c.bold:
                        cls.append("b")
                    v = f' data-v="{c.num:g}"' if c.num is not None else ""
                    tag = "th" if col == 0 else "td"
                    scope = ' scope="row"' if tag == "th" else ""
                    out.append(f'<{tag} class="{" ".join(cls)}"{attrs}{v}{scope}>{c.html}</{tag}>')
                    col += c.span
                out.append("</tr>")
            if open_body:
                out.append("</tbody>")
            out.append("</table></div>")
        return "\n".join(out)

    def write_csv(self, rel, text):
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return rel

    def item_html(self, item):
        it_id = item.anchor
        caption = item.caption
        if item.label in CAPTION_REPLACE:
            a, b = CAPTION_REPLACE[item.label]
            caption = caption.replace(a, b)
        cap_html = html_text(caption, self.ctx)
        for key in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", caption):
            self.cited.update(k.strip() for k in key.split(","))
        short = html_text(item.short, self.ctx)
        badge = ('<span class="badge online" title="Shown only in the online appendix">Online appendix</span>'
                 if item.online else '<span class="badge pdf" title="Printed in the thesis">In the PDF</span>')
        views, downloads, status = [], [], []
        table = None
        if item.kind == "table":
            table = self.table_of(item)
        chart = None
        try:
            chart = self.build_chart(item)
        except Exception as e:  # noqa: BLE001
            self.report.append(f"CHART FAILED for {item.title}: {type(e).__name__}: {e}")
            chart = None
        image = self.figure_image(item) if item.kind == "figure" else None
        export_table = None
        if item.label in EXPORT_TABLES:
            export_table = self.export_table(item)

        if chart:
            self.chart_specs[it_id] = chart
            csv_text = chart_csv(chart)
            if csv_text and item.kind == "figure":
                downloads.append((self.write_csv(f"csv/{it_id}.csv", csv_text), "Data of the chart (CSV)"))
            controls = '<div class="controls"></div>'
            views.append(("chart", "Interactive chart" if item.kind == "figure" else "Chart",
                          f'{controls}<div class="plot" data-chart="{it_id}" style="height:{chart["height"]}px" '
                          f'role="img" aria-label="Interactive version of {esc(item.title)}"></div>'))
            status.append("interactive")
        files = [i for i in item.inputs if i.startswith("tables/")]
        suffix = " (five graphs)" if item.label == "otab:prob-five" else ""
        if table is not None:
            views.insert(0, ("table", "Table", self.table_html(table, it_id)))
            for k, part in enumerate(table.parts):
                name = f"csv/{it_id}{'' if k == 0 else f'-{k + 1}'}.csv"
                if len(files) > 1 and len(table.parts) == 1:
                    label = "CSV, " + EXTRA_TITLES.get(files[0], files[0].split("/")[-1]) + suffix
                else:
                    label = "CSV" if len(table.parts) == 1 else f"CSV, part {k + 1}"
                downloads.append((self.write_csv(name, part_csv(part)), label))
            if getattr(table, "stand_in", False):
                self.report.append(f"stand-in values: {item.title} ({table.source}) is a stand-in table of the thesis build")
        if export_table is not None:
            views.insert(0, ("table", "Table", export_table[0]))
            downloads.append((self.write_csv(f"csv/{it_id}.csv", export_table[1]), "CSV"))
        # tables shown below the first one: the further table files of an item that inputs several (Table O.18 from
        # v14.5) and the supplementary tables of EXTRA_TABLES, except the file that is already the first table
        extras = [(n, EXTRA_TITLES.get(n, n.split("/")[-1])) for n in files[1:]]
        extras += [(n, title) for n, title in EXTRA_TABLES.get(item.label, []) if n not in files]
        if len(files) > 1 and table is not None and views and views[0][0] == "table":
            first = f'<h4 class="extra-title">{esc(EXTRA_TITLES.get(files[0], files[0].split("/")[-1]))}</h4>'
            views[0] = (views[0][0], views[0][1], first + views[0][2])
        for k, (name, title) in enumerate(extras, 2):
            t = self.table_file(name)
            block = f'<h4 class="extra-title">{esc(title)}</h4>' + self.table_html(t, f"{it_id}-{k}", "extra")
            views[0] = (views[0][0], views[0][1], views[0][2] + block)
            label = title.split(", ")[-1] + suffix
            downloads.append((self.write_csv(f"csv/{it_id}-{k}.csv", part_csv(t.parts[0])), f"CSV, {label}"))
        if image:
            views.append(("image", "As in the PDF",
                          f'<img src="{image}" alt="{esc(item.title)} as printed in the thesis" loading="lazy">'))
        if not views:
            views.append(("pending", "Values",
                          '<p class="pending">The values of this item are not included in this build of the online '
                          'appendix.</p>'))
            self.report.append(f"NO DATA: {item.title} ({item.label}); run the export cell and build with --export")
            status.append("pending")
        elif item.kind == "figure" and not chart:
            self.report.append(f"static only: {item.title} shows the figure of the PDF (no chart data)")
            status.append("static")

        tabs = ""
        if len(views) > 1:
            tabs = '<div class="tabs" role="tablist">' + "".join(
                f'<button type="button" role="tab" data-view="{v}" aria-selected="{"true" if i == 0 else "false"}">{label}</button>'
                for i, (v, label, _) in enumerate(views)) + "</div>"
        body = "".join(f'<div class="view" data-view="{v}"{"" if i == 0 else " hidden"}>{content}</div>'
                       for i, (v, _, content) in enumerate(views))
        dl = ""
        if downloads:
            dl = '<div class="downloads">' + "".join(
                f'<a class="action small" href="{esc(path)}" download>{esc(label)}</a>' for path, label in downloads) + "</div>"
        self.item_status[item.label] = status or ["table"]
        return (f'<section class="item" id="{it_id}" data-label="{esc(item.label)}">'
                f'<div class="item-head"><h2><a class="num" href="#{it_id}">{esc(item.title)}</a> '
                f'<span class="short">{_first_sentence(short)}</span></h2>{badge}</div>'
                f'<p class="caption">{cap_html}</p>{tabs}{body}{dl}</section>')

    def export_table(self, item):
        """Table O.7, O.8 or O.19 from the export: an HTML table (sortable, with filters when it is long) and its CSV.
        Numbers are shown as written in the CSV; numbers with more than four decimals are rounded (three decimals, one
        from 100)."""
        name = EXPORT_TABLES[item.label]
        path = self.export / name if self.export else None
        if not path or not path.exists():
            return None
        with path.open(encoding="utf-8") as f:
            raw = list(csv.DictReader(f))
        if not raw:
            return None
        cols = list(raw[0].keys())
        if name == "sweep_metrics.csv":
            missing = [F.METRIC_LABELS[m] for m in ("mre", "mape", "smape", "pearson", "cosine") if m not in cols]
            if missing:
                self.report.append(f"partial: {item.title} has no column for {', '.join(missing)}, which its caption "
                                   f"names")
        for r in raw:
            if "dataset" in r:
                r["dataset"] = PAGE_OF_DATASET.get(str(r["dataset"]).lower(), r["dataset"])
        if name == "sweep_metrics.csv":
            cons_order = [f"{rel}-{sp}" for rel in F.REL_ORDER for sp in ("K", "T")]
            rank = lambda v, order: order.index(v) if v in order else len(order)  # noqa: E731
            raw.sort(key=lambda r: (rank(r.get("dataset"), F.DATASETS), rank(r.get("construction"), cons_order),
                                    _auto(r.get("s")) or 0))
        heads = [EXPORT_HEADERS.get(c, F.METRIC_LABELS.get(c, c)) for c in cols]
        numeric = [all(isinstance(_auto(r[c]), (int, float)) or _auto(r[c]) is None for r in raw) for c in cols]
        decimals, rounded = {}, False
        for j, c in enumerate(cols):         # one number of decimals per column
            texts = [str(r[c]).strip() for r in raw if isinstance(_auto(r[c]), float)]
            if c == "s":
                decimals[c] = 2
            elif texts:
                d = [_decimals(t) for t in texts]
                decimals[c] = 3 if max(d) > 4 else max(d)
                rounded |= max(d) > 4
        body = []
        for r in raw:
            cells = []
            for j, c in enumerate(cols):
                v = _auto(r[c])
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if c in decimals:
                        txt = f"{float(v):,.{decimals[c]}f}".replace("-", "−")
                    else:
                        txt = _fmt_num(v)
                    cells.append(f'<td class="a-r" data-v="{v:g}">{txt}</td>')
                else:
                    cells.append(f'<td class="a-{"r" if numeric[j] else "l"}">{esc("–" if v is None else v)}</td>')
            body.append("<tr>" + "".join(cells) + "</tr>")
        if rounded:
            self.report.append(f"{item.title}: columns with more than four decimals shown with three (round them in "
                               f"the export to choose the precision)")
        filters = [str(j) for j, h in enumerate(heads) if h.lower() in FILTER_HEADERS and len({r[cols[j]] for r in raw}) > 1]
        attr = f' data-filters="{",".join(filters)}"' if len(raw) > 12 and filters else ""
        head = "".join(f'<th class="sortable a-{"r" if numeric[j] else "l"}" data-col="{j}" scope="col" '
                       f'aria-sort="none"><button type="button">{esc(h)}<span class="arrow" aria-hidden="true"></span>'
                       f'</button></th>' for j, h in enumerate(heads))
        tall = " tall" if len(raw) > 40 else ""
        html_t = (f'<div class="table-wrap{tall}"><table class="data" data-sortable="1"{attr}><thead><tr>{head}</tr>'
                  f'</thead><tbody class="rows">{"".join(body)}</tbody></table></div>')
        out = io.StringIO()
        w = csv.writer(out, lineterminator="\n")
        w.writerow(heads)
        for r in raw:
            w.writerow([r[c] for c in cols])
        return html_t, out.getvalue()

    def topology_text_html(self):
        text = moved_text(self.root, "% v11.1 Annex A.4.1 (Topology of the Selected Graphs), moved whole",
                          "% subsection Topology of the selected graphs (end)")
        if not text:
            self.report.append("topology text not found in online-appendix-source.tex")
            return ""
        for key in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", text):
            self.cited.update(k.strip() for k in key.split(","))
        text = re.sub(r"\\subsection\{[^}]*\}\\label\{[^}]*\}", "", text)
        out = ['<section class="text" id="topology-of-the-selected-graphs"><h2>Topology of the selected graphs</h2>',
               '<p class="note">This text describes the selected graphs of Table '
               f'{_link_item(self, "tab:optimal-topo")} measure by measure, without reference to their error. '
               'It was part of the annex of the thesis in earlier versions.</p>']
        for block in re.split(r"\n\s*\n", text):
            block = block.strip()
            if not block:
                continue
            m = re.match(r"\\paragraph\{([^}]*)\}\\label\{[^}]*\}\s*", block)
            if m:
                out.append(f"<h3>{html_text(m.group(1).rstrip('.'), self.ctx)}</h3>")
                block = block[m.end():]
            if block:
                out.append(f"<p>{html_text(block, self.ctx)}</p>")
        out.append("</section>")
        return "\n".join(out)

    def references_html(self, keys):
        if not keys:
            return ""
        bbl = (self.root / "main.bbl").read_text(encoding="utf-8", errors="replace")
        items = []
        for key in sorted(keys, key=lambda k: (self.cites.get(k, {}).get("number") or 999, k)):
            info = self.cites.get(key)
            if not info:
                continue
            if info.get("number"):
                items.append(f'<li><span class="refnum">[{info["number"]}]</span> {esc(_reference(bbl, key))}</li>')
            else:
                items.append(f'<li><span class="refnum">[{esc(info["label"])}]</span> {esc(_bib_reference(info["bib"]))}</li>')
        return f'<section class="refs"><h2>References</h2><ul>{"".join(items)}</ul></section>'

    # -- pages ------------------------------------------------------------------------------------------------
    def page(self, file, title, body, scripts=(), description=""):
        nav = ['<a href="index.html"' + (' aria-current="page"' if file == "index.html" else "") + ">Home</a>"]
        for p in PAGES:
            cur = ' aria-current="page"' if p["file"] == file else ""
            nav.append(f'<a href="{p["file"]}"{cur}>{esc(p["title"])}</a>')
        nav.append(f'<a href="{esc(self.args.exploratory_url)}" class="ext">Exploratory runs (earlier setup)</a>')
        meta = self.meta
        doi = (f'<a href="https://doi.org/{esc(self.args.doi)}">doi:{esc(self.args.doi)}</a>' if self.args.doi
               else "DOI to be assigned")
        foot = (f'<footer><p>Online appendix {esc(self.args.version)} of the {esc(meta.get("thesistype", "thesis")).lower()} '
                f'“{esc(meta.get("title", ""))}” by {esc(meta.get("author", ""))} · {doi} · built on '
                f'{esc(self.args.date)} from the thesis build of {esc(meta.get("thesis_date", ""))}.</p>'
                f'<p>Every table can be sorted by a click on a column header and downloaded as CSV. In the CSV files, '
                f'empty cells stand for “–” in the tables. Charts: hover for the values, drag to zoom (double-click to '
                f'reset), click a legend entry to hide a series.</p></footer>')
        scripts_html = "".join(f'<script src="{s}"></script>' for s in scripts)
        return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} · Online appendix {esc(self.args.version)} · ts2graph</title>
<meta name="description" content="{esc(description or title)}">
<link rel="icon" href="data:,">
<link rel="stylesheet" href="assets/thesis.css">
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<nav class="breadcrumb"><a href="{esc(self.args.exploratory_url)}">&#8678; Dashboard</a></nav>
<header>
<p class="kicker">Online appendix {esc(self.args.version)}{"" if title == meta.get("title") else " · " + esc(meta.get("title", ""))}</p>
<h1>{esc(title)}</h1>
</header>
<nav class="pages" aria-label="Pages of the online appendix">{"".join(nav)}</nav>
<main id="main">
{body}
</main>
{foot}
{scripts_html}
</body>
</html>
"""

    def run(self):
        if self.out.exists():
            for sub in ("csv", "img", "data"):
                shutil.rmtree(self.out / sub, ignore_errors=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.item_status = {}
        missing = [lab for p in PAGES for lab in p["items"] if not lab.startswith("@") and lab not in self.items]
        if missing:
            raise SystemExit(f"items not found in the thesis build: {missing}")
        # every data item of the thesis must be on a page
        on_pages = {lab for p in PAGES for lab in p["items"]}
        for lab, it in self.items.items():
            if lab not in on_pages and not it.tikz and not (it.kind == "table" and not it.inputs and lab in PDF_ONLY_TABLES):
                self.report.append(f"NOT ON ANY PAGE: {it.title} ({lab})")

        for p in PAGES:
            self.chart_specs = {}
            self.cited = set()
            parts = [f'<p class="lead">{html_text(p["intro"], self.ctx)}</p>', self.page_toc(p)]
            for lab in p["items"]:
                if lab == "@text:topology-selected":
                    parts.append(self.topology_text_html())
                else:
                    parts.append(self.item_html(self.items[lab]))
            parts.append(self.references_html(self.cited))
            scripts = []
            if self.chart_specs:
                data_rel = f"data/{p['file'].replace('.html', '')}.js"
                (self.out / "data").mkdir(parents=True, exist_ok=True)
                payload = json.dumps(self.chart_specs, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
                                     default=_json_default)
                (self.out / data_rel).write_text(
                    "window.THESIS_CHARTS=Object.assign(window.THESIS_CHARTS||{}," + payload + ");\n", encoding="utf-8")
                scripts = ["assets/plotly.min.js", data_rel]
            scripts.append("assets/thesis.js")
            (self.out / p["file"]).write_text(self.page(p["file"], p["title"], "\n".join(parts), scripts,
                                                        plain_text(p["intro"], self.ctx)), encoding="utf-8")
        (self.out / "index.html").write_text(self.page("index.html", self.meta.get("title", "Thesis"), self.home(),
                                                       ["assets/thesis.js"]), encoding="utf-8")
        self.assets()
        if self.args.pdf:
            shutil.copyfile(self.args.pdf, self.out / "thesis.pdf")
        (self.out / ".build.json").write_text(json.dumps(dict(
            generator=GENERATOR_VERSION, built=self.args.date, thesis=str(self.root.name), thesis_date=self.meta.get("thesis_date"),
            export=str(self.export.name) if self.export else None, status=self.item_status), indent=1), encoding="utf-8")
        if UNKNOWN:
            self.report.append(f"LaTeX commands not converted: {dict(UNKNOWN)}")
        if self.ctx.unresolved:
            self.report.append(f"UNRESOLVED references: {dict(self.ctx.unresolved)}")
        return self.report

    def page_toc(self, p):
        links = []
        for lab in p["items"]:
            if lab.startswith("@"):
                links.append('<a href="#topology-of-the-selected-graphs">Text: topology of the selected graphs</a>')
                continue
            it = self.items[lab]
            links.append(f'<a href="#{it.anchor}">{esc(it.title)}</a>')
        return '<nav class="toc" aria-label="Items on this page">' + " ".join(links) + "</nav>"

    def home(self):
        meta = self.meta
        sup = "; ".join(f"{esc(n)}" for n, _ in meta.get("supervisors", []))
        inst = meta["supervisors"][0][1] if meta.get("supervisors") else ""
        pdf = (f'<a class="action" href="thesis.pdf">Thesis (PDF)</a>' if self.args.pdf else "")
        doi = (f'<a href="https://doi.org/{esc(self.args.doi)}">https://doi.org/{esc(self.args.doi)}</a>' if self.args.doi
               else "to be assigned (archived release on Zenodo)")
        cards = []
        for p in PAGES:
            n_t = sum(1 for lab in p["items"] if lab in self.items and self.items[lab].kind == "table")
            n_f = sum(1 for lab in p["items"] if lab in self.items and self.items[lab].kind == "figure")
            cards.append(f'<a class="card" href="{p["file"]}"><strong>{esc(p["title"])}</strong>'
                         f'<span>{n_t} table{"s" if n_t != 1 else ""}, {n_f} figure{"s" if n_f != 1 else ""}</span>'
                         f'<span class="card-intro">{plain_text(p["intro"], self.ctx)}</span></a>')
        rows = []
        everything = sorted(self.items.values(), key=lambda i: i.sort_key())
        for it in everything:
            page = self.page_of.get(it.label)
            st = self.item_status.get(it.label, [])
            if page:
                where = f'<a href="{page}#{it.anchor}">{esc(_page_title(page))}</a>'
                fmt_ = ("Interactive chart" if "interactive" in st and it.kind == "figure" else
                        "Figure as in the PDF" if "static" in st else
                        "Not in this build" if "pending" in st else
                        "Table and chart" if "interactive" in st else "Table")
            else:
                where, fmt_ = "—", "PDF only (no data)"
            short = _first_sentence(html_text(it.list_text if it.online and it.list_text else it.short, self.ctx))
            sort_v = _number_sort(it)
            rows.append(f'<tr><th class="a-l" scope="row" data-v="{sort_v}">{esc(it.title)}</th><td class="a-l">{short}</td>'
                        f'<td class="a-l">{where}</td><td class="a-l">{"Online appendix" if it.online else "Thesis"}</td>'
                        f'<td class="a-l">{fmt_}</td></tr>')
        index = ('<div class="table-wrap"><table class="data index" data-sortable="1"><thead><tr>'
                 + "".join(f'<th class="a-l sortable" data-col="{j}" scope="col" aria-sort="none"><button type="button">{h}'
                           f'<span class="arrow" aria-hidden="true"></span></button></th>'
                           for j, h in enumerate(["Number", "Title", "Page", "Printed in", "On this site"]))
                 + '</tr></thead><tbody class="rows">' + "".join(rows) + "</tbody></table></div>")
        cite = (f'{esc(meta.get("author", ""))}. <em>Online appendix of “{esc(meta.get("title", ""))}: '
                f'{esc(meta.get("subtitle", ""))}”</em>, version {esc(self.args.version)}, {esc(self.args.date[:4])}. '
                f'{"https://doi.org/" + esc(self.args.doi) if self.args.doi else esc(self.args.online_url)}')
        return f"""
<section class="intro">
<p class="lead"><strong>{esc(meta.get("subtitle", ""))}</strong>. {esc(meta.get("thesistype", ""))}
by {esc(meta.get("author", ""))}, {esc(inst)}. Supervision: {sup}.</p>
<p>This online appendix shows, in an interactive form, every table and figure of Chapters 5 and 6 and of the annex of
the thesis that is computed from the results, together with the tables and figures that the thesis cites by an online
number (O.1, O.2, …) without printing them. The numbers and captions are those of the PDF, and every value comes from
the same analysis outputs as the PDF.</p>
<ul class="howto">
<li>Tables: click a column header to sort (within each group of rows), and download the values as CSV.</li>
<li>Charts: hover for the values, drag to zoom (double-click to reset), click a legend entry to hide a series, and use
the selectors where the PDF shows one panel per dataset, metric or condition. “As in the PDF” shows the printed figure.</li>
</ul>
<p class="meta">Version {esc(self.args.version)} · built {esc(self.args.date)} · DOI: {doi} {pdf}</p>
</section>
<section><h2>Pages</h2><div class="cards">{"".join(cards)}</div></section>
<section><h2>Index of the tables and figures</h2>
<p>Tables 3.1, 5.2 and 6.9 and the drawings of Chapters 4 and 5 hold no results and appear in the PDF only.</p>
{index}</section>
<section><h2>Exploratory runs</h2>
<p>The <a href="{esc(self.args.exploratory_url)}">pages of the dashboard</a> outside this appendix show exploratory runs
with the GRIN and STGI models that preceded the experiments of the thesis. Their setup differs from the one described in
Chapter 5 of the thesis, so their values cannot be compared with those of the thesis.</p></section>
<section><h2>How to cite</h2><p class="cite-text">{cite}</p></section>
"""

    def assets(self):
        dst = self.out / "assets"
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("thesis.css", "thesis.js"):
            shutil.copyfile(HERE / "assets" / name, dst / name)
        plotly = dst / "plotly.min.js"
        src = Path(self.args.plotly) if self.args.plotly else None
        if src is None:
            try:
                import plotly  # noqa: F401
                src = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
            except ImportError:
                src = None
        if src and src.exists():
            shutil.copyfile(src, plotly)
        elif not plotly.exists():
            self.report.append("plotly.min.js not found: install plotly or pass --plotly path/to/plotly.min.js")


PDF_ONLY_TABLES = {"tab:notation", "tab:exp-constructions", "tab:synth-findings"}


def _page_title(file):
    return next((p["title"] for p in PAGES if p["file"] == file), file)


def _link_item(build, label):
    it = build.items[label]
    return f'<a href="{build.page_of.get(label, "")}#{it.anchor}">{esc(it.number)}</a>'


def _first_sentence(s):
    return s


def _number_sort(it):
    head, _, tail = it.number.partition(".")
    base = int(head) if head.isdigit() else (100 if head == "A" else 200)
    sub = int(re.match(r"\d+", tail).group(0)) if re.match(r"\d+", tail) else 0
    return base * 1000 + sub + (0 if it.kind == "table" else 500000)


def _auto(v):
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return None
    try:
        if re.fullmatch(r"[+-]?\d+", s):
            return int(s)
        return float(s)
    except ValueError:
        return s


EXPORT_HEADERS = {"dataset": "Dataset", "construction": "Construction", "s": "s"}
FILTER_HEADERS = {"dataset", "construction", "graph", "graphs", "pair", "mechanism", "condition", "measure", "choice of s",
                  "comparison", "location of the minimum"}


def _decimals(text):
    """Decimals of a number as written in a CSV file (a number in exponent notation counts as many)."""
    if "e" in text.lower():
        return 99
    return len(text.split(".")[1]) if "." in text else 0


def _fmt_num(v):
    if isinstance(v, int):
        return f"{v:,}".replace("-", "−")
    if abs(v) >= 100:
        return f"{v:,.1f}".replace("-", "−")
    return f"{v:.3f}".replace("-", "−")


def _json_default(o):
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(type(o))


def _split_by_latitude(nodes_lat):
    """Divides nodes at the largest gap between their sorted latitudes (as the panels of Figure 6.4)."""
    s = sorted(nodes_lat, key=lambda x: x[1])
    gaps = [(s[i + 1][1] - s[i][1], i) for i in range(len(s) - 1)]
    _, i = max(gaps)
    south = [n for n, _ in s[: i + 1]]
    north = [n for n, _ in s[i + 1:]]
    return north, south


def chart_csv(spec):
    """Values plotted in a chart, one row per point: the selector values, the series, x, y (or the cell value of a
    heatmap, the statistics of a box). Helper traces (empty-graph lines, legend entries, reference lines) are skipped
    except the empty graph, which is part of the figure."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    ctrl = [c["label"] for c in spec.get("controls", [])]
    w.writerow(ctrl + ["series", "x", "y", "value"])
    n = 0
    for key, view in spec["views"].items():
        keys = key.split("|") if ctrl else []
        for tr in view["data"]:
            if tr.get("hoverinfo") == "skip" and tr.get("name") != "Empty graph (s = 0)" and tr["type"] != "box":
                continue
            name = tr.get("name", "")
            if tr["type"] in ("scatter", "scattergl"):
                if tr.get("mode") == "lines" and tr.get("line", {}).get("dash") == "dot":
                    xs, ys = tr["x"][:1], tr["y"][:1]
                    name = name or "Empty graph"
                else:
                    xs, ys = tr["x"], tr["y"]
                if tr.get("hoverinfo") == "skip" and name != "Empty graph (s = 0)":
                    continue
                if name.startswith("Other edges") or name.startswith("Common edges"):
                    continue
                for x, y in zip(xs, ys):
                    if x is None or y is None:
                        continue
                    w.writerow(keys + [name or _series_from_hover(tr), x, y, ""])
                    n += 1
            elif tr["type"] == "heatmap":
                for i, yv in enumerate(tr["y"]):
                    for j, xv in enumerate(tr["x"]):
                        z = tr["z"][i][j]
                        w.writerow(keys + [name, xv, yv, "" if z is None else z])
                        n += 1
            elif tr["type"] == "box":       # Figure O.5: whiskers at the 10th and 90th percentiles
                for k, yv in enumerate(tr["y"]):
                    for stat, label in (("lowerfence", "10th percentile"), ("q1", "first quartile"),
                                        ("median", "median"), ("q3", "third quartile"),
                                        ("upperfence", "90th percentile"), ("mean", "mean")):
                        if stat in tr:
                            w.writerow(keys + [label, "", yv, tr[stat][k]])
                            n += 1
    return out.getvalue() if n else ""


def _series_from_hover(tr):
    h = tr.get("hovertemplate", "")
    return h.split("<br>")[0]


def _bib_reference(f):
    authors = [a.strip() for a in f.get("author", "").split(" and ") if a.strip()]
    names = []
    for a in authors:
        if "," in a:
            fam, given = [x.strip() for x in a.split(",", 1)]
        else:
            given, fam = " ".join(a.split()[:-1]), a.split()[-1]
        initials = " ".join(p[0] + "." for p in re.split(r"[\s~]+", given) if p)
        names.append(f"{initials} {fam}".strip())
    who = ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1] if names else ""
    venue = plain_text(f.get("journal") or f.get("booktitle") or "")
    return ", ".join(x for x in [who, f"“{plain_text(f.get('title', ''))}”", venue, f.get("year", "")] if x) + "."


def _reference(bbl, key):
    """Short IEEE-like reference of a bibliography entry."""
    m = re.search(r"\\entry\{" + re.escape(key) + r"\}(.*?)\\endentry", bbl, re.S)
    if not m:
        return key
    e = m.group(1)
    names = []
    for block in re.findall(r"\{\{hash=[^}]*\}\{(.*?)\}\}%", e, re.S):
        fam = re.search(r"family=\{([^}]*)\}", block)
        given = re.search(r"giveni=\{([^}]*)\}", block)
        prefix = re.search(r"prefix=\{([^}]*)\}", block)
        if fam:
            gi = plain_text(given.group(1).replace("\\bibinitperiod", ".").replace("\\bibinitdelim", " ")) if given else ""
            names.append(" ".join(x for x in [gi, prefix.group(1) if prefix else "", fam.group(1)] if x))
    f = lambda k: (re.search(r"\\field\{" + k + r"\}\{(.*)\}\s*$", e, re.M) or [None, None])[1]  # noqa: E731
    title, journal, book, year = f("title"), f("journaltitle"), f("booktitle"), f("year")
    who = ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1] if names else ""
    venue = plain_text(journal or book or "")
    return ", ".join(x for x in [who, f"“{plain_text(title or '')}”", venue, year] if x) + "."


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thesis", required=True, help="compiled thesis tree (with main.aux, main.bbl)")
    ap.add_argument("--out", required=True, help="output folder, e.g. docs/thesis/v1")
    ap.add_argument("--export", help="folder of the analysis export (CSV files)")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    ap.add_argument("--doi", default="")
    ap.add_argument("--pdf", help="PDF of the thesis to publish with the pages")
    ap.add_argument("--plotly", help="plotly.min.js to copy (default: the one of the installed plotly package)")
    ap.add_argument("--online-url", default="https://flavienburon.github.io/ts2graph/thesis/v1")
    ap.add_argument("--exploratory-url", default="../../index.html")
    ap.add_argument("--allow-mismatch", action="store_true",
                    help="exit with 0 even if the export differs from the thesis (CHECK FAILED)")
    args = ap.parse_args(argv)
    report = Build(args).run()
    print(f"built {args.out}")
    for line in report:
        print(" -", line)
    failed = [line for line in report if line.startswith("CHECK FAILED")]
    if failed:
        print(f"{len(failed)} check(s) failed: the export does not match the thesis. The pages were written for "
              f"inspection; do not publish them until the export is fixed.")
        return 0 if args.allow_mismatch else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
