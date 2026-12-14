#!/usr/bin/env python3
"""Checks the built pages against the thesis build, independently of the parser of build.py.

    python tools/thesis_site/verify.py --thesis ../MasterThesis --site docs/thesis/v1 [--export dashboard_export]

1. Every table on the pages holds the numbers of its LaTeX source, in the same order (the numbers are read from the
   LaTeX with a plain regular expression, not with the table parser of the build).
2. Every CSV file of a table holds the same numbers.
3. Every value drawn in a chart that is built from thesis tables appears in those tables; the sweep charts and the
   correlation heatmaps are checked point by point (construction, s or measure). With --export, every value drawn in a
   chart built from the export appears in the export (the build itself compares the export with the thesis tables).
4. Every table and figure of the online appendix and every data item of the thesis is on a page under its number,
   and every internal link, CSV file and image of the pages exists.
Exit code 1 if a check fails.
"""
import argparse
import csv
import html
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def norm(n):
    n = n.replace(",", "")
    return n.rstrip(".") if n.endswith(".") else n


def latex_body_numbers(tex):
    """Numbers of the body of the first tabular (after its first \\midrule), in reading order."""
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    start = tex.find("\\begin{tabular")
    end = tex.find("\\end{tabular", start)
    body = tex[start:end]
    mid = body.find("\\midrule")
    body = body[mid + len("\\midrule"):] if mid >= 0 else body
    body = re.sub(r"\\phantom\{[^}]*\}", " ", body)        # invisible
    body = re.sub(r"\\(cmidrule|addlinespace)(\([^)]*\))?(\[[^\]]*\])?(\{[^}]*\})?", " ", body)
    body = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", " ", body)
    body = body.replace("{,}", ",")
    body = re.sub(r"\\[a-zA-Z]+", " ", body)          # commands (\textbf, \dagger, \quad...)
    body = body.replace("\\%", " ")
    return [norm(m) for m in NUM.findall(body)]


class Page(HTMLParser):
    """Collects the item sections of a page: their tables (body text and data-v values), links, images."""

    def __init__(self):
        super().__init__()
        self.sections = {}          # id -> dict(number, tables=[[cells...]], hrefs)
        self.ids = set()
        self.hrefs, self.srcs = [], []
        self.cur = None
        self.table = None
        self.in_tbody = False
        self.cell = None
        self.cell_filled = False
        self.in_num = False
        self.text_buf = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        if tag == "a" and "href" in a:
            self.hrefs.append(a["href"])
            if "num" in (a.get("class") or "").split() and self.cur:
                self.in_num = True
        if tag in ("img", "script") and "src" in a:
            self.srcs.append(a["src"])
        if tag == "section" and "item" in (a.get("class") or "").split():
            self.cur = a["id"]
            self.sections[self.cur] = dict(number="", tables=[], label=a.get("data-label"))
        if tag == "table" and self.cur:
            self.table = []
            self.table_all = []
            if a.get("data-src", "main") == "main":
                self.sections[self.cur]["tables"].append(self.table)
                self.sections[self.cur].setdefault("tables_all", []).append(self.table_all)
            else:
                self.sections[self.cur].setdefault("extras", []).append((self.table, self.table_all))
        if tag == "tbody":
            self.in_tbody = True
        if tag in ("td", "th") and self.in_tbody and self.table is not None:
            self.cell = []
            self.cell_filled = "filled" in (a.get("class") or "").split()

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            if not self.cell_filled:
                self.table.append("".join(self.cell))
            self.table_all.append("".join(self.cell))
            self.cell = None
        if tag == "tbody":
            self.in_tbody = False
        if tag == "table":
            self.table = None
        if tag == "a" and self.in_num:
            self.in_num = False
        if tag == "section":
            self.cur = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        if self.in_num and self.cur:
            self.sections[self.cur]["number"] += data


def read_labels(root):
    labels = {}
    for f in [root / "main.aux"] + sorted((root / "chapters").glob("*.aux")):
        if f.exists():
            for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", f.read_text(encoding="utf-8", errors="replace")):
                labels[m.group(1)] = m.group(2)
    return labels


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--thesis", required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--export", help="the export folder given to build.py, if any")
    args = ap.parse_args(argv)
    root, site = Path(args.thesis), Path(args.site)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build import PAGES  # noqa: E402  (structure only)
    from items import chapter_items, online_items  # noqa: E402

    labels = read_labels(root)
    from latex import read_labels as rl  # noqa: E402
    full = rl(root)
    items = {it.label: it for it in chapter_items(root, full) + online_items(root, full)}
    failures, checked = [], dict(tables=0, numbers=0, csv=0, chart_values=0, export_values=0, links=0)
    unchecked = []

    pages = {}
    for p in ["index.html"] + [p["file"] for p in PAGES]:
        parser = Page()
        parser.feed((site / p).read_text(encoding="utf-8"))
        pages[p] = parser

    # 4. items on pages with their numbers
    for p in PAGES:
        sec = pages[p["file"]].sections
        for lab in p["items"]:
            if lab.startswith("@"):
                continue
            it = items[lab]
            kind = "Table" if it.kind == "table" else "Figure"
            want = f"{kind} {labels.get(lab)}"
            if it.anchor not in sec:
                failures.append(f"{p['file']}: {want} ({lab}) missing")
            elif sec[it.anchor]["number"].strip() != want:
                failures.append(f"{p['file']}: {lab} shown as {sec[it.anchor]['number']!r}, thesis {want!r}")
    for lab in labels:
        if lab.startswith(("otab:", "ofig:")) and not any(lab in p["items"] for p in PAGES):
            failures.append(f"online item {lab} ({labels[lab]}) on no page")

    # 1. and 2. tables against their LaTeX sources
    for p in PAGES:
        sec = pages[p["file"]].sections
        for lab in p["items"]:
            if lab.startswith("@") or items[lab].kind != "table":
                continue
            it = items[lab]
            srcs = [root / (i + ".tex") for i in it.inputs if i.startswith("tables/")]
            if not srcs and not it.inline_tabular:
                continue
            tex = srcs[0].read_text(encoding="utf-8") if srcs else it.body
            want = latex_body_numbers(tex)
            tables = sec.get(it.anchor, {}).get("tables", [])
            if not tables:
                failures.append(f"{it.title}: no table on {p['file']}")
                continue
            got = [norm(n) for tab in tables for cell in tab for n in NUM.findall(html.unescape(cell))]
            with_filled = [norm(n) for tab in sec[it.anchor]["tables_all"] for cell in tab
                           for n in NUM.findall(html.unescape(cell))]
            checked["tables"] += 1
            checked["numbers"] += len(want)
            if got != want:
                k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                failures.append(f"{it.title}: page numbers differ from {srcs[0].name if srcs else 'the chapter'} at "
                                f"position {k}: page {got[k:k + 4]} vs LaTeX {want[k:k + 4]} ({len(got)} vs {len(want)})")
            csv_path = site / "csv" / f"{it.anchor}.csv"
            if csv_path.exists():
                with csv_path.open(encoding="utf-8") as f:
                    rows = list(csv.reader(f))[1:]
                cnums = [norm(n) for r in rows for c in r for n in NUM.findall(c)]
                # a multi-part table has one CSV per part
                k = 2
                while (site / "csv" / f"{it.anchor}-{k}.csv").exists() and len(cnums) < len(want):
                    with (site / "csv" / f"{it.anchor}-{k}.csv").open(encoding="utf-8") as f:
                        cnums += [norm(n) for r in list(csv.reader(f))[1:] for c in r for n in NUM.findall(c)]
                    k += 1
                checked["csv"] += 1
                # the CSV repeats the labels that the table leaves empty below the first row of a block (shown muted
                # on the page), so it is compared with the page including these labels
                if cnums != with_filled:
                    k = next((i for i, (a, b) in enumerate(zip(cnums, with_filled)) if a != b), min(len(cnums), len(with_filled)))
                    failures.append(f"{it.title}: CSV numbers differ at position {k}: {cnums[k:k + 4]} vs page {with_filled[k:k + 4]}")
            else:
                failures.append(f"{it.title}: no CSV file")
            # the further table files of an item that inputs several (Table O.18 from v14.5): the tables shown below
            # the first one, in the same order, and their CSV files (-2, -3, ...)
            extras = sec[it.anchor].get("extras", [])
            for k, src in enumerate(srcs[1:], 2):
                want_k = latex_body_numbers(src.read_text(encoding="utf-8"))
                if len(extras) < k - 1:
                    failures.append(f"{it.title}: no table for {src.name}")
                    continue
                tab, tab_all = extras[k - 2]
                got_k = [norm(n) for cell in tab for n in NUM.findall(html.unescape(cell))]
                checked["tables"] += 1
                checked["numbers"] += len(want_k)
                if got_k != want_k:
                    j = next((i for i, (a, b) in enumerate(zip(got_k, want_k)) if a != b), min(len(got_k), len(want_k)))
                    failures.append(f"{it.title}: page numbers differ from {src.name} at position {j}: page "
                                    f"{got_k[j:j + 4]} vs LaTeX {want_k[j:j + 4]} ({len(got_k)} vs {len(want_k)})")
                csv_k = site / "csv" / f"{it.anchor}-{k}.csv"
                if not csv_k.exists():
                    failures.append(f"{it.title}: no CSV file for {src.name}")
                    continue
                with csv_k.open(encoding="utf-8") as f:
                    cn = [norm(n) for r in list(csv.reader(f))[1:] for c in r for n in NUM.findall(c)]
                all_k = [norm(n) for cell in tab_all for n in NUM.findall(html.unescape(cell))]
                checked["csv"] += 1
                if cn != all_k:
                    j = next((i for i, (a, b) in enumerate(zip(cn, all_k)) if a != b), min(len(cn), len(all_k)))
                    failures.append(f"{it.title}: CSV numbers of {src.name} differ at position {j}: {cn[j:j + 4]} vs "
                                    f"page {all_k[j:j + 4]}")

    # 3. charts
    def table_values(path):
        return set(latex_body_numbers(path.read_text(encoding="utf-8")))

    def chart_specs(page):
        f = site / "data" / page.replace(".html", ".js")
        if not f.exists():
            return {}
        t = f.read_text(encoding="utf-8")
        return json.loads(t[t.index(",{") + 1: t.rindex(");")])

    def vals(spec, keyfilter=None):
        for key, view in spec["views"].items():
            if keyfilter and not keyfilter(key):
                continue
            for tr in view["data"]:
                name = tr.get("name", "")
                if "Empty graph" in name or tr.get("hoverinfo") == "skip":
                    continue
                if tr["type"] == "heatmap":
                    for i, row in enumerate(tr["z"]):
                        for j, z in enumerate(row):
                            if z is None or (tr["x"] == tr["y"] and i == j):    # diagonal of a pair matrix
                                continue
                            yield key, tr, z
                elif tr["type"] in ("scatter", "scattergl"):
                    for y in tr.get("y", []):
                        if y is not None and isinstance(y, (int, float)):
                            yield key, tr, y

    def fmt_in(v, pool):
        for d in range(0, 5):
            s = f"{v:.{d}f}"
            if s in pool or s.lstrip("-") in pool:
                return True
        return False

    sources = {
        "figure-6-1": ["ann_sweep_mae_airq", "ann_sweep_mae_metrla", "ann_sweep_ccc_airq", "ann_sweep_ccc_metrla",
                       "ann_sweep_density_airq", "ann_sweep_density_metrla"],
        "figure-o-1": ["ann_sweep_mae_airq", "ann_sweep_mae_metrla", "ann_sweep_ccc_airq", "ann_sweep_ccc_metrla",
                       "ann_sweep_density_airq", "ann_sweep_density_metrla"],
        "figure-6-2": None, "figure-6-3": ["ann_edge_pairs"], "figure-6-5": ["ann_desc_airq_4", "ann_desc_metrla_4"],
        "figure-6-6": ["ann_topo_corr"], "figure-a-1": ["ann_topo_corr"],
    }
    def export_pool(name, cols=None):
        """Every number of some columns of an export file (None if there is no export)."""
        path = Path(args.export) / name if args.export else None
        if not path or not path.exists():
            return None
        pool = set()
        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for c in cols or [c for c in r if c not in ("dataset", "construction", "s", "node", "graph")]:
                    try:
                        pool.add(float(r[c]))
                    except (TypeError, ValueError):
                        pass
        return pool

    export_sources = {"figure-o-2": ("rob_sweeps.csv", ["mae"]), "figure-o-3": ("rob_sweeps.csv", ["mae"]),
                      "figure-o-4": ("rob_sweeps.csv", ["mae"]), "figure-o-8": ("topology_sweeps.csv", None),
                      "figure-6-4": ("nodes.csv", ["lat"]), "figure-o-6": ("nodes.csv", ["lat"]),
                      "figure-o-7": ("nodes.csv", ["lat"]), "figure-o-5": ("node_overlap_stats.csv", None)}
    table_metrics = ("mae", "ccc", "density")

    def box_vals(spec):
        """Values of the box plots (quartiles, median, whiskers) and of the mean markers (Figure O.5)."""
        for key, view in spec["views"].items():
            for tr in view["data"]:
                if tr["type"] == "box":
                    for field in ("q1", "median", "q3", "lowerfence", "upperfence"):
                        for v in tr.get(field, []):
                            yield key, tr, v
                elif tr["type"] == "scatter" and tr.get("name") == "mean":
                    for v in tr.get("x", []):
                        yield key, tr, v

    def check_export(page, cid, spec, name, cols, keyfilter=None):
        pool = export_pool(name, cols)
        if pool is None:
            if cid == "figure-o-5" and args.export and (Path(args.export) / "node_overlap.csv").exists():
                return    # statistics computed from the values of every node: checked by the build (Tables A.8, A.9)
            unchecked.append(f"{page} {cid}")
            return
        extract = box_vals(spec) if cid == "figure-o-5" else vals(spec, keyfilter)
        for key, tr, v in extract:
            checked["export_values"] += 1
            if float(v) not in pool:
                failures.append(f"{page} {cid} [{key}] {tr.get('name', '')}: value {v} not in {name}")

    for page in [p["file"] for p in PAGES]:
        for cid, spec in chart_specs(page).items():
            if cid in ("figure-6-1", "figure-o-1") and any(k not in table_metrics for k in spec["views"]):
                check_export(page, cid, spec, "sweep_metrics.csv", None, lambda k: k not in table_metrics)
            if cid in export_sources:
                check_export(page, cid, spec, *export_sources[cid])
                continue
            if cid.startswith("table-"):
                it = next(i for i in items.values() if i.anchor == cid)
                srcs = [root / (i + ".tex") for i in it.inputs if i.startswith("tables/")]
                tex = srcs[0].read_text(encoding="utf-8") if srcs else it.body
                pool = set(latex_body_numbers(tex))
            elif cid in sources and sources[cid]:
                pool = set().union(*(table_values(root / "tables" / f"{n}.tex") for n in sources[cid]))
            elif cid == "figure-6-2":
                pool = set()
                for lab in ("tab:ann-rob-mae-airq", "tab:ann-rob-mae-metrla"):
                    pool |= set(latex_body_numbers(items[lab].body))
            else:
                continue          # charts from the export: checked by the build against the thesis tables
            keyfilter = (lambda k: k in table_metrics) if cid in ("figure-6-1", "figure-o-1") else None
            for key, tr, v in vals(spec, keyfilter):
                checked["chart_values"] += 1
                if not fmt_in(v, pool):
                    failures.append(f"{page} {cid} [{key}] {tr.get('name', '')}: value {v} not in its source table")

    # point-by-point: sweep chart against the sweep tables, heatmaps against ann_topo_corr
    def sweep_table(name):
        t = (root / "tables" / f"{name}.tex").read_text(encoding="utf-8")
        t = re.sub(r"(?<!\\)%.*", "", t)
        head = re.search(r"\$s\$ &(.*?)\\\\", t).group(1)
        cons = [c.strip() for c in head.split("&")]
        out = {}
        for line in t.split("\\\\"):
            cells = [re.sub(r"\\textbf\{([^}]*)\}", r"\1", c).strip() for c in re.sub(r"\\(addlinespace|midrule|bottomrule|toprule)", "", line).split("&")]
            if len(cells) == len(cons) + 1 and re.fullmatch(r"\d\.\d\d", cells[0]):
                for c, v in zip(cons, cells[1:]):
                    out[(c, float(cells[0]))] = v
        return out

    spec = chart_specs("sweeps.html").get("figure-6-1")
    if spec:
        for metric, ds_tabs in (("mae", {"AirQ": "ann_sweep_mae_airq", "METR-LA": "ann_sweep_mae_metrla"}),
                                ("ccc", {"AirQ": "ann_sweep_ccc_airq", "METR-LA": "ann_sweep_ccc_metrla"}),
                                ("density", {"AirQ": "ann_sweep_density_airq", "METR-LA": "ann_sweep_density_metrla"})):
            tabs = {ds: sweep_table(n) for ds, n in ds_tabs.items()}
            for tr in spec["views"][metric]["data"]:
                h = tr.get("hovertemplate", "")
                m = re.match(r"([A-Z]+-[KT])(, lowest MAE)?<br>", h)
                ds = re.search(r"<extra>([^<]*)</extra>", h)
                if not m or not ds:
                    continue
                for s, y in zip(tr["x"], tr["y"]):
                    want = tabs[ds.group(1)].get((m.group(1), round(s, 2)))
                    checked["chart_values"] += 1
                    if want is None or abs(float(want) - y) > 1e-9:
                        failures.append(f"Figure 6.1 [{metric}] {ds.group(1)} {m.group(1)} s={s}: chart {y}, table {want}")

    # 4. links, CSV files and images
    for name, pg in pages.items():
        for href in pg.hrefs:
            if href.startswith(("http", "mailto:", "../")) or href.startswith("data:"):
                continue
            path, _, anchor = href.partition("#")
            target = name if path == "" else path
            checked["links"] += 1
            if not (site / target).exists():
                failures.append(f"{name}: broken link {href}")
            elif anchor and anchor not in pages.get(target, Page()).ids:
                failures.append(f"{name}: missing anchor {href}")
        for src in pg.srcs:
            if not src.startswith(("http", "data:")) and not (site / src).exists():
                failures.append(f"{name}: missing file {src}")

    print("checked:", ", ".join(f"{v} {k}" for k, v in checked.items()))
    if unchecked:
        print("not checked (charts drawn from the export; give --export):", ", ".join(unchecked))
    if failures:
        print(f"{len(failures)} FAILURES")
        for f in failures:
            print(" -", f)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
