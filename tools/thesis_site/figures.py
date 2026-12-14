"""Interactive charts of the site, as plotly.js specifications (plain dicts, no plotly package needed).

Every builder returns a chart spec: {"controls": [...], "views": {key: {"data": [...], "layout": {...}}}, "height": px}.
A control is a selector (dataset, metric, condition...); the key of a view is the values of the controls joined by "|".
The charts read their values from the parsed thesis tables (so that they show exactly the printed values) or from the
CSV files of the analysis export (figures whose data no table holds).

Colors (dark surface #181818, checked with the palette validator of the dataviz method): relations in fixed order
GEO blue, PS orange, ED green, SED violet (pink in the PDF, changed because pink and orange, and pink and green under
deuteranopia, are too close on the dark surface); KNN solid and threshold dashed; markers by relation as second cue.
"""
import math
import re
import statistics

SURFACE = "#181818"
INK = "#e6e6e6"
MUTED = "#9a9a9a"
GRID = "#2b2b2b"
REL = {
    "GEO": dict(name="Geographic", color="#338ced", symbol="circle"),
    "PS": dict(name="Pearson", color="#e76624", symbol="square"),
    "ED": dict(name="Euclidean", color="#00a888", symbol="diamond"),
    "SED": dict(name="Sliding Euclidean", color="#9887ef", symbol="x"),
}
REL_ORDER = ["GEO", "PS", "ED", "SED"]
SPARS = {"K": dict(name="KNN sparsification", dash="solid"), "T": dict(name="ε-threshold sparsification", dash="dash")}
DATASETS = ["AirQ", "METR-LA"]
CORE = "#9887ef"
OTHER_EDGE = "#5c5c5c"
SEQ = [[0, "#1c2a3a"], [0.25, "#1d4b80"], [0.5, "#2370cd"], [0.75, "#519ced"], [1, "#b6d5f8"]]
DIV = [[0, "#84b9f3"], [0.25, "#2f6db5"], [0.5, "#383838"], [0.75, "#b5403f"], [1, "#f29b9b"]]
LEVEL_RAMP = {"MCAR blocks": ["#84b9f3", "#338ced", "#1b64be"],
              "Aligned blocks": ["#f8b48c", "#ee8a4f", "#d0601f", "#a94c14"]}


def rel_of(construction):
    return construction.split("-")[0]


def spars_of(construction):
    return construction.split("-")[-1]


def fmt(v, digits=3):
    return None if v is None else round(v, digits)


# --------------------------------------------------------------------------------------------------------------
# layout helpers
# --------------------------------------------------------------------------------------------------------------
def axis_name(prefix, k):
    return prefix if k == 1 else f"{prefix}{k}"


def grid(rows, cols, hgap=0.06, vgap=0.12, col_titles=None, row_titles=None, share_y_rows=True, share_x=False,
         top=1.0):
    """Layout of a grid of panels: axes with their domains, titles as annotations. Returns (layout, ref) where
    ref[(r, c)] = (xref, yref) for the traces."""
    layout, ref, ann = {}, {}, []
    w = (1 - hgap * (cols - 1)) / cols
    h = (top - vgap * (rows - 1)) / rows
    for r in range(rows):
        for c in range(cols):
            k = r * cols + c + 1
            xa, ya = axis_name("x", k), axis_name("y", k)
            x0 = c * (w + hgap)
            y1 = top - r * (h + vgap)
            xaxis = dict(domain=[x0, x0 + w], anchor=ya)
            yaxis = dict(domain=[y1 - h, y1], anchor=xa)
            if share_y_rows and c > 0:
                yaxis["matches"] = axis_name("y", r * cols + 1)
                yaxis["showticklabels"] = False
            if share_x and k > 1 and not share_y_rows:
                xaxis["matches"] = "x"          # plotly 3 loses the y autorange when x and y matches are combined
            layout["xaxis" + ("" if k == 1 else str(k))] = xaxis
            layout["yaxis" + ("" if k == 1 else str(k))] = yaxis
            ref[(r, c)] = (xa, ya)
            if r == 0 and col_titles:
                ann.append(dict(text=col_titles[c], x=x0 + w / 2, y=y1, xref="paper", yref="paper", xanchor="center",
                                yanchor="bottom", yshift=6, showarrow=False, font=dict(size=14)))
            if c == cols - 1 and row_titles:
                ann.append(dict(text=row_titles[r], x=1, y=y1 - h / 2, xref="paper", yref="paper", xanchor="left",
                                yanchor="middle", xshift=8, textangle=90, showarrow=False, font=dict(size=14)))
    layout["annotations"] = ann
    ref["bottom"] = {ref[(rows - 1, c)][0] for c in range(cols)}
    return layout, ref


def legend_above(height, margin_top, margin_bottom, px=30):
    """Legend above the panel titles: y in paper units for a legend px pixels above the top of the plot area."""
    plot_h = max(100, height - margin_top - margin_bottom)
    return dict(legend_top(), y=1 + px / plot_h)


def axis_titles(layout, x=None, y=None, bottom=None):
    """Sets the x title on the x axes (only those of the bottom row when bottom, a set of axis names, is given) and
    the y title on the y axes that show tick labels."""
    for key, ax in layout.items():
        if key.startswith("xaxis") and x and (bottom is None or key.replace("axis", "") in bottom):
            ax.setdefault("title", dict(text=x))
        if key.startswith("yaxis") and y and not ax.get("showticklabels") is False:
            ax.setdefault("title", dict(text=y))
    return layout


def legend_top():
    return dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom", font=dict(size=12),
                groupclick="togglegroup")


def heat_text_color(z, zmin, zmax, scale):
    """Dark or light text on a heatmap cell, from the luminance of its color."""
    if z is None:
        return MUTED
    t = 0 if zmax == zmin else (z - zmin) / (zmax - zmin)
    t = min(1, max(0, t))
    for (a, ca), (b, cb) in zip(scale, scale[1:]):
        if a <= t <= b:
            f = 0 if b == a else (t - a) / (b - a)
            rgb = [int(int(ca[i:i + 2], 16) * (1 - f) + int(cb[i:i + 2], 16) * f) for i in (1, 3, 5)]
            lum = sum(v * w for v, w in zip(rgb, (0.2126, 0.7152, 0.0722))) / 255
            return "#111111" if lum > 0.55 else "#f2f2f2"
    return INK


# --------------------------------------------------------------------------------------------------------------
# table access
# --------------------------------------------------------------------------------------------------------------
def col_index(part, text):
    """Index of the first column whose label equals text, ends with ' / ' + text, or starts with text."""
    for j, c in enumerate(part.columns):
        if c["text"] == text:
            return j
    for j, c in enumerate(part.columns):
        if c["text"].endswith(" / " + text):
            return j
    for j, c in enumerate(part.columns):
        if c["text"].startswith(text):
            return j
    raise KeyError(f"column {text!r} not in {[c['text'] for c in part.columns]}")


def sweep_values(table):
    """{construction: [(s, value), ...]} of a sweep table (first column s, one column per construction)."""
    part = table.parts[0]
    out = {}
    for j, c in enumerate(part.columns[1:], 1):
        pts = []
        for r in part.data_rows():
            s, v = r.cells[0].num, r.cells[j].num
            if s is not None:
                pts.append((s, v))
        out[c["text"]] = pts
    return out


def minima_s(pred_minima):
    """{(dataset, construction): s of the lowest MAE} from Table tab:pred-minima."""
    part = pred_minima.parts[0]
    res = {}
    for ds in DATASETS:
        j = col_index(part, f"{ds} / s")
        for r in part.data_rows():
            if r.cells[j].num is not None:
                res[(ds, r.cells[0].text)] = r.cells[j].num
    return res


# --------------------------------------------------------------------------------------------------------------
# Figure 6.1 / O.1 and the sweep tables O.1 to O.6: metric along the sparsification sweep
# --------------------------------------------------------------------------------------------------------------
METRIC_LABELS = {"mae": "MAE", "ccc": "CCC", "density": "Density", "mre": "MRE", "mape": "MAPE", "smape": "SMAPE",
                 "pearson": "Pearson correlation", "cosine": "Cosine similarity", "rmse": "RMSE",
                 "rmse_over_mae": "RMSE / MAE", "c_b": "C_b (CCC / Pearson)"}


def sweep_chart(sweeps, density, minima, datasets=DATASETS, default="mae", empty_note=True):
    """sweeps: {metric: {dataset: {construction: [(s, v)]}}}; density: {dataset: {construction: [(s, d)]}} (to find
    the constructions whose graph at s = 0 has no edges); minima: {(dataset, construction): s}."""
    metrics = [m for m in sweeps if any(sweeps[m].get(ds) for ds in datasets)]
    if default in metrics:
        metrics.remove(default)
        metrics.insert(0, default)
    views = {}
    for metric in metrics:
        label = METRIC_LABELS.get(metric, metric)
        rows = [ds for ds in datasets if sweeps[metric].get(ds)]
        layout, ref = grid(len(rows), 2, col_titles=[SPARS["K"]["name"], SPARS["T"]["name"]], row_titles=rows,
                           share_y_rows=True, share_x=False, hgap=0.05, vgap=0.11 if len(rows) > 1 else 0.1)
        data = []
        shown = set()
        for r, ds in enumerate(rows):
            series = sweeps[metric][ds]
            empty = None
            if metric != "density":
                zero = [pts[0][1] for cons, pts in series.items() if pts and pts[0][0] == 0 and pts[0][1] is not None
                        and _density_at_zero(density, ds, cons) == 0]
                empty = statistics.fmean(zero) if zero else None
            for c, sp in enumerate(["K", "T"]):
                xa, ya = ref[(r, c)]
                if empty is not None:
                    data.append(dict(type="scatter", mode="lines", x=[0, 1], y=[empty, empty], xaxis=xa, yaxis=ya,
                                     line=dict(color=MUTED, width=1.4, dash="dot"), name="Empty graph (s = 0)",
                                     legendgroup="empty", showlegend="empty" not in shown,
                                     hovertemplate=f"Empty graph<br>{label} {empty:.3f}<extra></extra>"))
                    shown.add("empty")
                for rel in REL_ORDER:
                    cons = f"{rel}-{sp}"
                    pts = [(s, v) for s, v in series.get(cons, []) if s > 0 and v is not None]
                    if not pts:
                        continue
                    data.append(dict(type="scatter", mode="lines", x=[p[0] for p in pts], y=[p[1] for p in pts],
                                     xaxis=xa, yaxis=ya, name=f"{REL[rel]['name']} ({rel})", legendgroup=rel,
                                     showlegend=rel not in shown, line=dict(color=REL[rel]["color"], width=2),
                                     hovertemplate=f"{cons}<br>s = %{{x:.2f}}<br>{label} %{{y:.4~g}}<extra>{ds}</extra>"))
                    shown.add(rel)
                    s_min = minima.get((ds, cons))
                    if s_min is not None:
                        v = next((v for s, v in pts if abs(s - s_min) < 1e-9), None)
                        if v is not None:
                            data.append(dict(type="scatter", mode="markers", x=[s_min], y=[v], xaxis=xa, yaxis=ya,
                                             legendgroup=rel, showlegend=False,
                                             marker=dict(size=10, color=REL[rel]["color"], symbol="circle",
                                                         line=dict(color=SURFACE, width=2)),
                                             hovertemplate=f"{cons}, lowest MAE<br>s = %{{x:.2f}}<br>{label} %{{y:.4~g}}<extra>{ds}</extra>"))
        data.append(dict(type="scatter", mode="markers", x=[None], y=[None], name="Lowest-MAE s", legendgroup="min",
                         marker=dict(size=9, color=MUTED, line=dict(color=SURFACE, width=2)), hoverinfo="skip"))
        for key, ax in layout.items():
            if key.startswith("xaxis"):
                ax.update(range=[0, 1.02], tickvals=[0, 0.25, 0.5, 0.75, 1])
        height = 330 * len(datasets) + 150
        axis_titles(layout, x="Sparsification parameter s", y=label, bottom=ref["bottom"])
        layout.update(legend=legend_above(height, 110, 56), margin=dict(l=64, r=40, t=110, b=56), hovermode="closest")
        views[metric] = dict(data=data, layout=layout)
    controls = [dict(id="metric", label="Metric", options=[[m, METRIC_LABELS.get(m, m)] for m in metrics],
                     value=metrics[0])] if len(metrics) > 1 else []
    return dict(controls=controls, views=views, height=330 * len(datasets) + 150)


def _density_at_zero(density, ds, cons):
    pts = density.get(ds, {}).get(cons, [])
    return pts[0][1] if pts and pts[0][0] == 0 else 0


# --------------------------------------------------------------------------------------------------------------
# Figure 6.2 and Tables A.13/A.14: MAE of the selected configurations in every missingness condition
# --------------------------------------------------------------------------------------------------------------
def condition_columns(part):
    """[(mechanism, level, column index, is_main)] of a condition table (columns 'MCAR blocks / 30%*')."""
    out = []
    for j, c in enumerate(part.columns):
        m = re.fullmatch(r"(MCAR blocks|Aligned blocks) / (\d+)%(\*?)", c["text"])
        if m:
            out.append((m.group(1), int(m.group(2)), j, bool(m.group(3))))
    return out


def rob_mae_chart(tables):
    """tables: {dataset: parsed Table A.13/A.14}."""
    mechs = ["MCAR blocks", "Aligned blocks"]
    rows = [ds for ds in DATASETS if ds in tables]
    layout, ref = grid(len(rows), 2, col_titles=None, share_y_rows=False, share_x=False, hgap=0.08, vgap=0.16)
    data, shown, ann = [], set(), []
    for r, ds in enumerate(rows):
        part = tables[ds].parts[0]
        cols = condition_columns(part)
        for c, mech in enumerate(mechs):
            xa, ya = ref[(r, c)]
            mc = [x for x in cols if x[0] == mech]
            ticks = [f"{lvl} (main)" if main else str(lvl) for _, lvl, _, main in mc]
            for row in part.data_rows():
                name = row.cells[0].text
                if re.fullmatch(r"(GEO|PS|ED|SED)-[KT]", name):
                    rel, sp = rel_of(name), spars_of(name)
                    ys = [row.cells[j].num for _, _, j, _ in mc]
                    ranks = [_bracket(row.cells[j].text) for _, _, j, _ in mc]
                    data.append(dict(type="scatter", mode="lines+markers", x=ticks, y=ys, xaxis=xa, yaxis=ya,
                                     name=name, legendgroup=name, showlegend=name not in shown,
                                     line=dict(color=REL[rel]["color"], width=2, dash=SPARS[sp]["dash"]),
                                     marker=dict(symbol=REL[rel]["symbol"], size=8, color=REL[rel]["color"],
                                                 line=dict(color=SURFACE, width=1)),
                                     customdata=ranks,
                                     hovertemplate=f"{name}<br>{mech} %{{x}}%<br>MAE %{{y:.3f}} (rank %{{customdata}})<extra>{ds}</extra>"))
                    shown.add(name)
                elif name == "Empty graph":
                    ys = [row.cells[j].num for _, _, j, _ in mc]
                    data.append(dict(type="scatter", mode="markers", x=ticks, y=ys, xaxis=xa, yaxis=ya,
                                     name="Empty graph", legendgroup="empty", showlegend="empty" not in shown,
                                     marker=dict(symbol="line-ew", size=22, line=dict(color=MUTED, width=3)),
                                     hovertemplate=f"Empty graph<br>{mech} %{{x}}%<br>MAE %{{y:.3f}}<extra>{ds}</extra>"))
                    shown.add("empty")
            layout["xaxis" + ("" if (r * 2 + c) == 0 else str(r * 2 + c + 1))].update(type="category")
            x0 = layout["xaxis" + ("" if (r * 2 + c) == 0 else str(r * 2 + c + 1))]["domain"]
            y0 = layout["yaxis" + ("" if (r * 2 + c) == 0 else str(r * 2 + c + 1))]["domain"]
            ann.append(dict(text=f"{ds}, {mech}", x=(x0[0] + x0[1]) / 2, y=y0[1], xref="paper", yref="paper",
                            xanchor="center", yanchor="bottom", yshift=6, showarrow=False, font=dict(size=14)))
    layout["annotations"] = ann
    axis_titles(layout, x="Missingness level (%)", y="MAE")
    height = 330 * len(rows) + 170
    layout.update(legend=legend_above(height, 110, 56), margin=dict(l=64, r=24, t=110, b=56), hovermode="closest")
    return dict(controls=[], views={"": dict(data=data, layout=layout)}, height=height)


def _bracket(text):
    m = re.search(r"\(([^()]*)\)\s*$", text)
    return m.group(1) if m else ""


def condition_heatmap(table, dataset):
    """Heatmap of a condition table (constructions x conditions), cells written as in the table."""
    part = table.parts[0]
    cols = condition_columns(part)
    rows = [r for r in part.data_rows() if re.fullmatch(r"(GEO|PS|ED|SED)-[KT]", r.cells[0].text)]
    xs = [f"{'MCAR' if m.startswith('MCAR') else 'Aligned'} {lvl}%{' (main)' if main else ''}" for m, lvl, _, main in cols]
    ys = [r.cells[0].text for r in rows]
    z = [[r.cells[j].num for _, _, j, _ in cols] for r in rows]
    text = [[r.cells[j].text for _, _, j, _ in cols] for r in rows]
    flat = [v for line in z for v in line if v is not None]
    zmin, zmax = min(flat), max(flat)
    ann = [dict(x=xs[j], y=ys[i], text=text[i][j], showarrow=False, font=dict(size=11, color=heat_text_color(z[i][j], zmin, zmax, SEQ)))
           for i in range(len(ys)) for j in range(len(xs))]
    data = [dict(type="heatmap", x=xs, y=ys, z=z, colorscale=SEQ, zmin=zmin, zmax=zmax, xgap=2, ygap=2,
                 colorbar=dict(title=dict(text="MAE"), thickness=12),
                 hovertemplate="%{y}<br>%{x}<br>MAE %{z:.3f}<extra>" + dataset + "</extra>")]
    layout = dict(xaxis=dict(side="top", showgrid=False), yaxis=dict(autorange="reversed", showgrid=False),
                  annotations=ann, margin=dict(l=70, r=20, t=60, b=20))
    return dict(controls=[], views={"": dict(data=data, layout=layout)}, height=60 + 34 * len(ys))


# --------------------------------------------------------------------------------------------------------------
# Figure 6.3 and the pair tables: matrices of the pairs of graphs
# --------------------------------------------------------------------------------------------------------------
def pair_values(part, measure_col, pair_col=0, dataset=None):
    """{(a, b): value} of the pairs 'A/B' of a pair table (optionally the rows of one dataset group)."""
    out = {}
    j = col_index(part, measure_col) if isinstance(measure_col, str) else measure_col
    for r in part.data_rows():
        if dataset and dataset not in r.groups and (len(r.cells) < 1 or r.cells[0].text != dataset):
            continue
        pair = r.cells[pair_col].text
        if "/" not in pair:
            continue
        a, b = [x.strip() for x in pair.split("/")]
        out[(a, b)] = (r.cells[j].num, r.cells[j].text)
    return out


def edge_counts(part, dataset):
    """Number of edges of each graph of a dataset from Table A.7 (|A| and |B|)."""
    ja, jb = col_index(part, "|A|"), col_index(part, "|B|")
    n = {}
    for r in part.data_rows():
        if dataset not in r.groups:
            continue
        a, b = [x.strip() for x in r.cells[0].text.split("/")]
        n[a], n[b] = r.cells[ja].num, r.cells[jb].num
    return n


def matrix_trace(order, values, xa="x", ya="y", diag=1.0, zmin=0, zmax=1, scale=SEQ, measure="", fmtd=".3f",
                 showscale=True, labels=None):
    labels = labels or order
    z, text, ann = [], [], []
    for i, a in enumerate(order):
        zr, tr = [], []
        for j, b in enumerate(order):
            if a == b:
                v, t = diag, (f"{diag:{fmtd}}" if diag is not None else "")
            else:
                v, t = values.get((a, b)) or values.get((b, a)) or (None, "")
            zr.append(v)
            tr.append(t)
            ann.append(dict(x=labels[j], y=labels[i], xref=xa, yref=ya, text=t, showarrow=False,
                            font=dict(size=11, color=heat_text_color(v, zmin, zmax, scale))))
        z.append(zr)
        text.append(tr)
    trace = dict(type="heatmap", x=labels, y=labels, z=z, xaxis=xa, yaxis=ya, colorscale=scale, zmin=zmin, zmax=zmax,
                 xgap=2, ygap=2, showscale=showscale, customdata=text,
                 colorbar=dict(title=dict(text=measure), thickness=12, len=0.8),
                 hovertemplate="%{y} vs %{x}<br>" + measure + " %{customdata}<extra></extra>")
    return trace, ann


def edge_overlap_chart(pairs_table):
    """Figure 6.3: Jaccard index (left) and overlap coefficient (right) of every pair of graphs, per dataset."""
    part = pairs_table.parts[0]
    rows = DATASETS
    layout, ref = grid(2, 2, hgap=0.16, vgap=0.2, share_y_rows=False, share_x=False)
    data, ann = [], []
    for r, ds in enumerate(rows):
        n = edge_counts(part, ds)
        order = sorted(n, key=lambda g: n[g])
        labels = [f"{g} (n={int(n[g]):,})" for g in order]
        for c, (col, name) in enumerate([("J", "Jaccard index"), ("O", "Overlap coefficient")]):
            xa, ya = ref[(r, c)]
            vals = pair_values(part, col, dataset=ds)
            tr, an = matrix_trace(order, vals, xa, ya, measure=name, showscale=(r == 0 and c == 1), labels=labels)
            tr["colorbar"] = dict(title=dict(text="Similarity"), thickness=12, len=0.9, y=0.5)
            data.append(tr)
            ann.extend(an)
            k = r * 2 + c + 1
            xd = layout["xaxis" + ("" if k == 1 else str(k))]
            yd = layout["yaxis" + ("" if k == 1 else str(k))]
            xd.update(showgrid=False, tickangle=-35, tickfont=dict(size=11))
            yd.update(showgrid=False, autorange="reversed", tickfont=dict(size=11))
            ann.append(dict(text=f"{name} ({ds})", x=(xd["domain"][0] + xd["domain"][1]) / 2, y=yd["domain"][1],
                            xref="paper", yref="paper", xanchor="center", yanchor="bottom", yshift=6, showarrow=False,
                            font=dict(size=14)))
    layout["annotations"] = ann
    layout.update(margin=dict(l=120, r=40, t=40, b=100))
    return dict(controls=[], views={"": dict(data=data, layout=layout)}, height=900)


def pair_matrix_chart(part, measures, datasets=None, order_by=None, dataset_of_row=None, zrange=None, pair_col=0):
    """Generic chart of a pair table: one matrix, with a choice of measure (and of dataset)."""
    controls, views = [], {}
    ds_list = datasets or [None]
    for ds in ds_list:
        for m in measures:
            vals = {}
            j = col_index(part, m)
            for r in part.data_rows():
                if ds and dataset_of_row and dataset_of_row(r) != ds:
                    continue
                pair = r.cells[pair_col].text
                if "/" not in pair:
                    continue
                a, b = [x.strip() for x in pair.split("/")]
                vals[(a, b)] = (r.cells[j].num, r.cells[j].text)
            graphs = []
            for a, b in vals:
                for g in (a, b):
                    if g not in graphs:
                        graphs.append(g)
            if order_by:
                graphs = order_by(ds, graphs)
            nums = [v for v, _ in vals.values() if v is not None]
            if not nums:
                continue
            zmin, zmax = zrange if zrange else (min(nums), max(nums))
            tr, ann = matrix_trace(graphs, vals, diag=None, zmin=zmin, zmax=zmax, measure=m)
            layout = dict(xaxis=dict(showgrid=False, tickangle=-30), yaxis=dict(showgrid=False, autorange="reversed"),
                          annotations=ann, margin=dict(l=90, r=30, t=20, b=80))
            views[f"{ds}|{m}" if ds else m] = dict(data=[tr], layout=layout)
    if datasets:
        controls.append(dict(id="dataset", label="Dataset", options=[[d, d] for d in datasets], value=datasets[0]))
    controls.append(dict(id="measure", label="Measure", options=[[m, m] for m in measures], value=measures[0]))
    return dict(controls=controls, views=views, height=420)


# --------------------------------------------------------------------------------------------------------------
# Figure 6.5: descriptors of the edges by the number of graphs that contain them
# --------------------------------------------------------------------------------------------------------------
DESCRIPTOR_REL = [("Geodesic distance", "GEO"), ("Geographic distance", "GEO"), ("Pearson dissimilarity", "PS"),
                  ("Sliding Euclidean distance", "SED"), ("Euclidean distance", "ED")]
DESCRIPTOR_NAMES = {"GEO": "Geographic distance", "PS": "Pearson dissimilarity", "ED": "Euclidean distance",
                    "SED": "Sliding Euclidean distance"}


def descriptor_chart(tables, open_markers=("METR-LA", "GEO")):
    """tables: {dataset: Table A.10 / A.11}; y = the percentile in brackets."""
    rows = [ds for ds in DATASETS if ds in tables]
    layout, ref = grid(1, len(rows), col_titles=rows, share_y_rows=True, share_x=False, hgap=0.06)
    data, shown = [], set()
    for c, ds in enumerate(rows):
        part = tables[ds].parts[0]
        xa, ya = ref[(0, c)]
        xs = [col["text"].split()[0] for col in part.columns[1:]]          # 'Four', 'Three', ...
        nums = {"Five": 5, "Four": 4, "Three": 3, "Two": 2, "One": 1}
        xv = [nums.get(x, x) for x in xs]
        for r in part.data_rows():
            label = r.cells[0].text
            rel = next((rr for name, rr in DESCRIPTOR_REL if label.startswith(name) and "available" not in label), None)
            if rel is None or "(%)" in label or label.startswith("Ratio"):
                continue
            pct = [_float(_bracket(cell.text)) for cell in r.cells[1:]]
            med = [cell.text.split(" (")[0] for cell in r.cells[1:]]
            is_open = (ds, rel) == tuple(open_markers)
            data.append(dict(type="scatter", mode="lines+markers", x=xv, y=pct, xaxis=xa, yaxis=ya,
                             name=DESCRIPTOR_NAMES[rel], legendgroup=rel, showlegend=rel not in shown,
                             line=dict(color=REL[rel]["color"], width=2),
                             marker=dict(symbol=REL[rel]["symbol"] + ("-open" if is_open else ""), size=10,
                                         color=REL[rel]["color"], line=dict(color=REL[rel]["color"] if is_open else SURFACE, width=1.5)),
                             customdata=med,
                             hovertemplate=f"{label}<br>in %{{x}} graphs<br>median %{{customdata}}<br>percentile %{{y}}<extra>{ds}</extra>"))
            shown.add(rel)
        data.append(dict(type="scatter", mode="lines", x=[max(xv) + 0.3, min(xv) - 0.3], y=[50, 50], xaxis=xa, yaxis=ya,
                         line=dict(color=MUTED, width=1, dash="dash"), hoverinfo="skip", showlegend=False))
        k = c + 1
        layout["xaxis" + ("" if k == 1 else str(k))].update(autorange="reversed", tickvals=xv, dtick=1)
    layout["yaxis"].update(range=[0, 60])
    axis_titles(layout, x="Number of graphs containing the edge", y="Median all-pairs percentile")
    layout.update(legend=legend_above(470, 100, 56), margin=dict(l=64, r=20, t=100, b=56), hovermode="closest")
    return dict(controls=[], views={"": dict(data=data, layout=layout)}, height=470)


def _float(s):
    try:
        return float(s.replace(",", ""))
    except (ValueError, AttributeError):
        return None


# --------------------------------------------------------------------------------------------------------------
# Figures 6.6 and A.1: Spearman coefficients between the topology measures and the MAE
# --------------------------------------------------------------------------------------------------------------
MEASURES = [("Dens.", "Density"), ("Deg.", "Degree std"), ("Conn.", "Conn. ratio"), ("Clust.", "Clustering"),
            ("Alg.", "Alg. conn."), ("Path", "Path length"), ("Comp.", "Components")]


def spearman_chart(corr_table, section_prefix, title):
    part = corr_table.parts[0]
    rows = [r for r in part.data_rows() if r.groups and r.groups[0].startswith(section_prefix)]
    layout, ref = grid(2, 1, share_y_rows=False, share_x=False, vgap=0.07)
    data, ann = [], []
    xs = [name for _, name in MEASURES]
    for k, ds in enumerate(DATASETS):
        xa, ya = ref[(k, 0)]
        rr = [r for r in rows if r.groups[-1] == ds]
        ys = [f"{r.cells[0].text} ({r.cells[1].text})" for r in rr]
        z, txt = [], []
        for r in rr:
            zr, tr = [], []
            for short, _ in MEASURES:
                cell = r.cells[col_index(part, short)]
                zr.append(cell.num)
                t = cell.text.strip()
                tr.append("–" if t in ("–", "--", "") else t)
            z.append(zr)
            txt.append(tr)
        hover = [[(f"{v:.3f}".replace("-", "−") if v is not None else ("undefined (constant measure)" if t == "–" else "not available"))
                  for v, t in zip(zr, tr)] for zr, tr in zip(z, txt)]
        data.append(dict(type="heatmap", x=xs, y=ys, z=z, xaxis=xa, yaxis=ya, colorscale=DIV, zmin=-1, zmax=1, xgap=3,
                         ygap=3, showscale=(k == 0), customdata=hover,
                         colorbar=dict(title=dict(text="Spearman ρ"), thickness=12, len=0.6, y=0.5),
                         hovertemplate="%{y}<br>%{x}<br>ρ = %{customdata}<extra>" + ds + "</extra>"))
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                ann.append(dict(x=x, y=y, xref=xa, yref=ya, text=txt[i][j], showarrow=False,
                                font=dict(size=11, color=heat_text_color(z[i][j], -1, 1, DIV) if z[i][j] is not None else MUTED)))
        n = "" if k == 0 else str(k + 1)
        layout["xaxis" + n].update(side="top" if k == 0 else "bottom", showgrid=False, showticklabels=(k == 0))
        layout["yaxis" + n].update(autorange="reversed", showgrid=False, title=dict(text=ds))
    layout["annotations"] = ann
    layout.update(margin=dict(l=150, r=40, t=50, b=20), plot_bgcolor="#202020")
    return dict(controls=[], views={"": dict(data=data, layout=layout)}, height=820)


# --------------------------------------------------------------------------------------------------------------
# line charts of tables with one x column (Tables O.21 to O.23)
# --------------------------------------------------------------------------------------------------------------
def variant_sweep_chart(part, title_y="MAE"):
    """Table O.21 / O.22: columns 'AirQ / ED-K / Comp.' or 'GEO-K / Dir.'; one line per column, dataset selector
    when the columns name datasets; color by construction, solid for the first variant and dashed for the second."""
    series = {}
    for j, c in enumerate(part.columns[1:], 1):
        bits = c["text"].split(" / ")
        ds = bits[0] if bits[0] in DATASETS else None
        rest = bits[1:] if ds else bits
        cons, variant = rest[0], rest[-1]
        series.setdefault(ds, []).append((cons, variant, j))
    views, keys = {}, []
    for ds, cols in series.items():
        variants = []
        for _, v, _ in cols:
            if v not in variants:
                variants.append(v)
        data = []
        for cons, variant, j in cols:
            rel = rel_of(cons)
            pts = [(r.cells[0].num, r.cells[j].num) for r in part.data_rows() if r.cells[0].num is not None]
            pts = [(s, v) for s, v in pts if s > 0]
            color = REL[rel]["color"] if spars_of(cons) == "K" else _lighten(REL[rel]["color"])
            data.append(dict(type="scatter", mode="lines+markers", x=[p[0] for p in pts], y=[p[1] for p in pts],
                             name=f"{cons}, {variant}", line=dict(color=color, width=2,
                                                                  dash="solid" if variant == variants[0] else "dash"),
                             marker=dict(size=5, symbol=REL[rel]["symbol"], color=color), connectgaps=False,
                             hovertemplate=f"{cons}, {variant}<br>s = %{{x:.2f}}<br>{title_y} %{{y:.3f}}<extra>{ds or ''}</extra>"))
        layout = dict(xaxis=dict(title=dict(text="Sparsification parameter s"), range=[0, 1.02]),
                      yaxis=dict(title=dict(text=title_y)), legend=legend_top(), margin=dict(l=64, r=20, t=70, b=56))
        views[ds or ""] = dict(data=data, layout=layout)
        keys.append(ds)
    controls = []
    if len(keys) > 1 or keys[0]:
        controls.append(dict(id="dataset", label="Dataset", options=[[k, k] for k in keys], value=keys[0]))
    return dict(controls=controls, views=views, height=460)


def _lighten(hex_color, f=0.35):
    rgb = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    rgb = [int(v + (255 - v) * f) for v in rgb]
    return "#" + "".join(f"{v:02x}" for v in rgb)


def depth_chart(part):
    """Table O.23: MAE against the number of neighbors k, one line per number of layers, per dataset."""
    views, keys = {}, []
    groups = []
    for r in part.data_rows():
        g = r.groups[-1] if r.groups else ""
        if g not in groups:
            groups.append(g)
    layer_cols = [(j, c["text"].split(" / ")[-1]) for j, c in enumerate(part.columns) if c["text"].startswith("Layers")]
    for g in groups:
        rows = [r for r in part.data_rows() if (r.groups[-1] if r.groups else "") == g]
        cons = rows[0].cells[0].text if rows else ""
        data = []
        for (j, nl), dash in zip(layer_cols, ["solid", "dash"]):
            pts = [(r.cells[1].num, r.cells[j].num) for r in rows]
            data.append(dict(type="scatter", mode="lines+markers", x=[p[0] for p in pts], y=[p[1] for p in pts],
                             name=f"{nl} layer{'s' if nl != '1' else ''}", connectgaps=False,
                             line=dict(color=REL.get(rel_of(cons), REL["GEO"])["color"], width=2, dash=dash),
                             marker=dict(size=8, symbol="circle" if dash == "solid" else "square"),
                             hovertemplate=f"{cons}, {nl} layer(s)<br>k = %{{x}}<br>MAE %{{y:.3f}}<extra>{g}</extra>"))
        layout = dict(xaxis=dict(title=dict(text="Number of neighbors k")), yaxis=dict(title=dict(text="MAE")),
                      legend=legend_top(), margin=dict(l=64, r=20, t=60, b=56))
        views[g] = dict(data=data, layout=layout)
        keys.append(g)
    controls = [dict(id="dataset", label="Dataset", options=[[k, k] for k in keys], value=keys[0])] if len(keys) > 1 else []
    return dict(controls=controls, views=views, height=420)


# --------------------------------------------------------------------------------------------------------------
# charts from the analysis export
# --------------------------------------------------------------------------------------------------------------
def rob_sweeps_chart(rows, cases=None, datasets=DATASETS):
    """Figures O.2 to O.4. rows: dicts with dataset, construction, mechanism, level, s, mae. With cases (Figure O.2:
    [(dataset, construction, mechanism), ...]) the selector offers these cases; otherwise construction and mechanism."""
    by = {}
    for r in rows:
        by.setdefault((r["dataset"], r["construction"], r["mechanism"]), []).append(r)
    views = {}

    def view(ds, cons, mech):
        lines = by.get((ds, cons, mech), [])
        levels = sorted({int(r["level"]) for r in lines})
        ramp = LEVEL_RAMP[mech]
        data = []
        for i, lvl in enumerate(levels):
            pts = sorted(((r["s"], r["mae"]) for r in lines if int(r["level"]) == lvl and r["s"] > 0), key=lambda p: p[0])
            if not pts:
                continue
            main = mech == "MCAR blocks" and lvl == 30
            color = ramp[min(i, len(ramp) - 1)]
            name = f"{lvl}%" + (" (main)" if main else "")
            data.append(dict(type="scatter", mode="lines", x=[p[0] for p in pts], y=[p[1] for p in pts], name=name,
                             legendgroup=name, line=dict(color=color, width=3.5 if main else 2),
                             hovertemplate=f"{cons}, {mech} {lvl}%<br>s = %{{x:.2f}}<br>MAE %{{y:.3f}}<extra>{ds}</extra>"))
            best = min(pts, key=lambda p: p[1])
            data.append(dict(type="scatter", mode="markers", x=[best[0]], y=[best[1]], legendgroup=name,
                             showlegend=False, marker=dict(size=10, color=color, line=dict(color=SURFACE, width=2)),
                             hovertemplate=f"{cons}, {mech} {lvl}%, lowest MAE<br>s = %{{x:.2f}}<br>MAE %{{y:.3f}}<extra>{ds}</extra>"))
        layout = dict(xaxis=dict(title=dict(text="Sparsification parameter s"), range=[0, 1.02]),
                      yaxis=dict(title=dict(text="MAE")), legend=dict(legend_top(), title=dict(text=mech + ":")),
                      margin=dict(l=64, r=20, t=70, b=56))
        return dict(data=data, layout=layout)

    if cases:
        labels = []
        for k, (ds, cons, mech) in enumerate(cases):
            key = f"{'abcdefgh'[k]}"
            views[key] = view(ds, cons, mech)
            labels.append([key, f"({'abcdefgh'[k]}) {cons} on {ds}, {mech}"])
        controls = [dict(id="case", label="Panel", options=labels, value=labels[0][0])]
    else:
        cons_list = [c for rel in REL_ORDER for c in (f"{rel}-K", f"{rel}-T")]
        mechs = ["MCAR blocks", "Aligned blocks"]
        for cons in cons_list:
            for mech in mechs:
                views[f"{cons}|{mech}"] = view(datasets[0], cons, mech)
        controls = [dict(id="construction", label="Construction", options=[[c, c] for c in cons_list], value=cons_list[0]),
                    dict(id="mechanism", label="Mechanism", options=[[m, m] for m in mechs], value=mechs[0])]
    return dict(controls=controls, views=views, height=460)


TOPO_MEASURES = [("density", "Density"), ("degree_std", "Degree standard deviation"),
                 ("conn_ratio", "Connectivity ratio"), ("clustering", "Clustering coefficient"),
                 ("alg_conn", "Normalized algebraic connectivity"), ("path_length", "Average shortest-path length"),
                 ("components", "Number of components")]


def topology_sweeps_chart(rows, minima):
    """Figure O.8. rows: dicts with dataset, construction, s and the seven measures; minima: {(dataset, cons): s}."""
    views = {}
    for ds in DATASETS:
        for key, label in TOPO_MEASURES:
            data = []
            for rel in REL_ORDER:
                for sp in ("K", "T"):
                    cons = f"{rel}-{sp}"
                    pts = sorted(((r["s"], r.get(key)) for r in rows if r["dataset"] == ds and r["construction"] == cons
                                  and 0 < r["s"] < 1), key=lambda p: p[0])
                    pts = [(s, v) for s, v in pts if v is not None and not (isinstance(v, float) and math.isnan(v))]
                    if not pts:
                        continue
                    data.append(dict(type="scatter", mode="lines", x=[p[0] for p in pts], y=[p[1] for p in pts],
                                     name=cons, legendgroup=cons,
                                     line=dict(color=REL[rel]["color"], width=2, dash=SPARS[sp]["dash"]),
                                     hovertemplate=f"{cons}<br>s = %{{x:.2f}}<br>{label} %{{y:.4~g}}<extra>{ds}</extra>"))
                    sm = minima.get((ds, cons))
                    v = next((v for s, v in pts if sm is not None and abs(s - sm) < 1e-9), None)
                    if v is not None:
                        data.append(dict(type="scatter", mode="markers", x=[sm], y=[v], legendgroup=cons, showlegend=False,
                                         marker=dict(size=9, symbol=REL[rel]["symbol"], color=REL[rel]["color"],
                                                     line=dict(color=SURFACE, width=1.5)),
                                         hovertemplate=f"{cons}, grid MAE minimum<br>s = %{{x:.2f}}<br>{label} %{{y:.4~g}}<extra>{ds}</extra>"))
            yaxis = dict(title=dict(text=label), type="linear")
            if key == "components":
                # log axis with the ticks 1, 2, 5, 10, ... only (the minor digits of plotly overlap at this height)
                top = max((y for tr in data for y in tr["y"]), default=1)
                ticks = [v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if v <= top * 1.2]
                yaxis.update(type="log", tickvals=ticks, ticktext=[f"{v:,}" for v in ticks],
                             range=[math.log10(0.8), math.log10(top * 1.25)])
            layout = dict(xaxis=dict(title=dict(text="Sparsification parameter s"), range=[0, 1]), yaxis=yaxis,
                          legend=legend_top(), margin=dict(l=70, r=20, t=80, b=56))
            views[f"{ds}|{key}"] = dict(data=data, layout=layout)
    controls = [dict(id="dataset", label="Dataset", options=[[d, d] for d in DATASETS], value=DATASETS[0]),
                dict(id="measure", label="Measure", options=[[k, l] for k, l in TOPO_MEASURES], value="density")]
    return dict(controls=controls, views=views, height=480)


def node_overlap_stats(rows):
    """Box statistics of Figure O.5 from the values of every node (node_overlap.csv): {(dataset, pair, measure):
    dict(n, mean, med, q1, q3, lo, hi)}, with the 10th and 90th percentiles as lo and hi."""
    groups = {}
    for r in rows:
        for key in ("jaccard", "overlap"):
            if isinstance(r.get(key), (int, float)):
                groups.setdefault((r["dataset"], str(r["pair"]), key), []).append(r[key])
    stats = {}
    for k, vals in groups.items():
        vals.sort()
        stats[k] = dict(n=len(vals), mean=statistics.fmean(vals), med=_quantile(vals, 0.5), q1=_quantile(vals, 0.25),
                        q3=_quantile(vals, 0.75), lo=_quantile(vals, 0.10), hi=_quantile(vals, 0.90))
    return stats


def node_overlap_chart(stats, pair_order, shaded=None):
    """Figure O.5. stats: {(dataset, pair, measure): dict(mean, med, q1, q3, lo, hi, n)} (n may be None), from
    node_overlap_stats() or from node_overlap_stats.csv; pair_order: {dataset: [pairs]}; shaded: {dataset: pairs that
    include the largest graph}. Boxes from the quartiles, whiskers at the 10th and 90th percentiles, markers at the mean
    (as in the PDF); the pairs with the largest graph come last, on a shaded band."""
    shaded = shaded or {}
    views = {}
    for ds in DATASETS:
        for key, label in (("jaccard", "Neighborhood Jaccard index"), ("overlap", "Neighborhood overlap coefficient")):
            pairs = pair_order.get(ds) or sorted({p for d, p, m in stats if d == ds and m == key})
            part_stats = []
            for p in pairs:
                st = stats.get((ds, p, key))
                if st:
                    part_stats.append(dict(st, pair=p, name=p.replace("/", " vs "), shaded=p in shaded.get(ds, ())))
            data = []
            for is_shaded, fill, line in ((False, "rgba(51,140,237,0.35)", "#6aabf1"),
                                          (True, "rgba(154,154,154,0.25)", "#9a9a9a")):
                part = [x for x in part_stats if x["shaded"] == is_shaded]
                if not part:
                    continue
                data.append(dict(type="box", orientation="h", y=[x["name"] for x in part], q1=[x["q1"] for x in part],
                                 median=[x["med"] for x in part], q3=[x["q3"] for x in part],
                                 lowerfence=[x["lo"] for x in part], upperfence=[x["hi"] for x in part],
                                 boxpoints=False, fillcolor=fill, line=dict(color=line, width=1.5), showlegend=False,
                                 hoverinfo="skip", name="with the largest graph" if is_shaded else "smaller graphs"))
            with_n = all(isinstance(x.get("n"), (int, float)) for x in part_stats)
            data.append(dict(type="scatter", mode="markers", x=[x["mean"] for x in part_stats],
                             y=[x["name"] for x in part_stats],
                             name="mean", marker=dict(size=8, color=INK, line=dict(color=SURFACE, width=1.5)),
                             showlegend=False,
                             customdata=[[x.get("n"), x["med"], x["q1"], x["q3"], x["lo"], x["hi"]] for x in part_stats],
                             hovertemplate=("%{y}<br>mean %{x:.3f}, median %{customdata[1]:.3f}<br>quartiles "
                                            "%{customdata[2]:.3f} to %{customdata[3]:.3f}<br>10th to 90th percentile "
                                            "%{customdata[4]:.3f} to %{customdata[5]:.3f}"
                                            + ("<br>%{customdata[0]} nodes" if with_n else "") + "<extra></extra>")))
            shapes = []
            idx = [i for i, x in enumerate(part_stats) if x["shaded"]]
            if idx:
                shapes.append(dict(type="rect", xref="paper", x0=0, x1=1, yref="y", y0=min(idx) - 0.5,
                                   y1=max(idx) + 0.5, fillcolor="rgba(255,255,255,0.05)", line=dict(width=0),
                                   layer="below"))
            layout = dict(xaxis=dict(title=dict(text=label), range=[-0.02, 1.02]),
                          yaxis=dict(autorange="reversed", type="category", categoryorder="array",
                                     categoryarray=[x["name"] for x in part_stats]),
                          shapes=shapes, margin=dict(l=150, r=20, t=20, b=56), hovermode="closest")
            views[f"{ds}|{key}"] = dict(data=data, layout=layout)
    controls = [dict(id="dataset", label="Dataset", options=[[d, d] for d in DATASETS], value=DATASETS[0]),
                dict(id="measure", label="Measure", options=[["jaccard", "Jaccard index"], ["overlap", "Overlap coefficient"]],
                     value="jaccard")]
    return dict(controls=controls, views=views, height=520)


def _quantile(sorted_vals, q):
    """Linear interpolation between order statistics (numpy's default)."""
    if not sorted_vals:
        return None
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


MAP_NAMES = ("Other edges of the most accurate graph", "Common edges", "Node with a common edge", "Node without one")
CORE_NAMES = ("Other edges of the most accurate graph", "Core edges (in all four smaller graphs)", "Node with a core edge",
              "Node without one")


def map_chart(nodes, panels, names=MAP_NAMES):
    """Maps of Figures 6.4, O.6 and O.7. nodes: {node: (lon, lat, label)}; panels: [(key, title, highlight_edges,
    context_edges, node_subset)] with edges as lists of (a, b); names: legend entries (context edges, highlighted edges,
    nodes with and without a highlighted edge). One view per panel; the axes keep the aspect ratio of the mean latitude
    of the panel."""
    views, options = {}, []
    for key, title, hi_edges, ctx_edges, subset in panels:
        sub = {n: nodes[n] for n in subset if n in nodes}
        if not sub:
            continue
        lat0 = statistics.fmean(v[1] for v in sub.values())
        data = []
        for edges, color, width, name in ((ctx_edges, OTHER_EDGE, 1, names[0]), (hi_edges, CORE, 2, names[1])):
            xs, ys = [], []
            for a, b in sorted(edges):          # sorted: the same file at every build
                if a in sub and b in sub:
                    xs += [sub[a][0], sub[b][0], None]
                    ys += [sub[a][1], sub[b][1], None]
            data.append(dict(type="scattergl" if len(edges) > 3000 else "scatter", mode="lines", x=xs, y=ys,
                             name=f"{name} ({len([1 for a, b in edges if a in sub and b in sub]):,})",
                             line=dict(color=color, width=width), hoverinfo="skip"))
        deg = {}
        for a, b in hi_edges:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        for filled, name in ((True, names[2]), (False, names[3])):
            ns = [n for n in sub if (deg.get(n, 0) > 0) == filled]
            data.append(dict(type="scatter", mode="markers", x=[sub[n][0] for n in ns], y=[sub[n][1] for n in ns],
                             name=name, marker=dict(size=7, symbol="circle" if filled else "circle-open",
                                                    color=INK if filled else MUTED, line=dict(width=1)),
                             customdata=[[str(sub[n][2]), deg.get(n, 0)] for n in ns],
                             hovertemplate="Node %{customdata[0]}<br>" + names[1].split(" (")[0].lower()
                             + ": %{customdata[1]}<br>lon %{x:.3f}, lat %{y:.3f}<extra></extra>"))
        layout = dict(xaxis=dict(title=dict(text="Longitude"), showgrid=False, zeroline=False),
                      yaxis=dict(title=dict(text="Latitude"), showgrid=False, zeroline=False, scaleanchor="x",
                                 scaleratio=1 / max(0.2, math.cos(math.radians(lat0)))),
                      legend=legend_top(), margin=dict(l=70, r=20, t=70, b=56), dragmode="pan")
        views[key] = dict(data=data, layout=layout)
        options.append([key, title])
    controls = [dict(id="panel", label="Panel", options=options, value=options[0][0])] if len(options) > 1 else []
    return dict(controls=controls, views=views, height=620)
