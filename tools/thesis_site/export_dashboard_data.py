# %% [markdown]
# ## Export for the online appendix (dashboard, docs/thesis/v1)
#
# The online appendix shows every table and figure of the thesis that is computed from the results. Most of them are
# read directly from the thesis build (tables/*.tex), so they cannot differ from the PDF. This cell writes the values
# that no table of the thesis holds, for:
#
# | file                    | items                          | columns                                                    |
# |-------------------------|--------------------------------|------------------------------------------------------------|
# | sweep_metrics.csv       | Table O.7, metric selector of Figures 6.1 and O.1 | dataset, construction, s, mre, mape, smape, pearson, cosine (any other numeric column, such as rmse, rmse_over_mae or c_b, is kept as a further metric) |
# | rob_sweeps.csv          | Figures O.2 to O.4             | dataset, construction, mechanism, level, s, mae            |
# | topology_sweeps.csv     | Figure O.8                     | dataset, construction, s, density, degree_std, conn_ratio, clustering, alg_conn, path_length, components |
# | node_overlap.csv        | Figure O.5                     | dataset, pair, node, jaccard, overlap                      |
# | node_overlap_stats.csv  | Figure O.5, if node_overlap.csv is missing | dataset, pair, measure (jaccard or overlap), mean, median, q1, q3, p10, p90 |
# | nodes.csv               | Figures 6.4, O.6 and O.7       | dataset, node, lon, lat (optional: name)                   |
# | edges.csv               | Figures 6.4, O.6 and O.7       | dataset, graph, source, target                             |
# | graphs_conditions.csv   | Table O.8                      | free (written as given, one row per line of the table)     |
# | corr_stability.csv      | Table O.19                     | free (written as given)                                    |
#
# Conventions: dataset is "AirQ" or "METR-LA"; construction and graph are the abbreviations of the thesis ("GEO-K",
# "ED-T", ...); mechanism is "MCAR blocks" or "Aligned blocks"; level is the share in percent (30, not 0.3); s is the
# sparsification parameter; node is the index of the node in the adjacency matrices (0 to N-1), the same in nodes.csv,
# edges.csv and node_overlap.csv. edges.csv holds the edges of the five selected graphs of each dataset (Table 6.3) as
# unordered node pairs (a pair connected in both directions is one edge, as in the edge-level analysis).
#
# The build of the pages (tools/thesis_site/build.py --export dashboard_export) checks the counts computed from these
# files against the thesis: the core (Table O.12), the edges common to the first two to five graphs (Table O.14), and
# the node-level means and medians (Tables A.8 and A.9). A difference is printed as CHECK FAILED.
#
# Run this cell after the cells that create the data frames (pred_fig_cells.py, oq_all_results.py, topo_outputs.py and
# the robustness cells), adapt the calls of the last block to the names of your notebook, and set DASHBOARD_EXPORT to
# the folder tools/thesis_site/dashboard_export of the repository: the files that the cell does not write stay as they
# are. Polars and pandas data frames are both accepted. sweep_metrics.csv, rob_sweeps.csv and node_overlap_stats.csv can
# also be written without the notebook, from the folder of results, by export_from_results.py.

# %%
import datetime as _dt
import json as _json
from pathlib import Path as _Path

DASHBOARD_EXPORT = _Path("dashboard_export")

_DATASET_NAMES = {"airq": "AirQ", "air_quality": "AirQ", "airquality": "AirQ", "aqi": "AirQ",
                  "metrla": "METR-LA", "metr_la": "METR-LA", "metr-la": "METR-LA", "la": "METR-LA"}
_MECHANISM_NAMES = {"mcar": "MCAR blocks", "mcar_blocks": "MCAR blocks", "block": "MCAR blocks",
                    "blocks": "MCAR blocks", "aligned": "Aligned blocks", "aligned_blocks": "Aligned blocks",
                    "blackout": "Aligned blocks"}
_ALIASES = {
    "dataset": ["dataset", "dataset_name", "data"],
    "construction": ["construction", "technique", "graph", "method"],
    "graph": ["graph", "construction", "technique"],
    "mechanism": ["mechanism", "pattern", "missing_pattern", "missingness"],
    "level": ["level", "rate", "missing_rate", "p_missing"],
    "s": ["s", "sparsity", "sparsification"],
    "node": ["node", "node_id", "station", "sensor", "index"],
    "lon": ["lon", "longitude", "lng"],
    "lat": ["lat", "latitude"],
    "source": ["source", "src", "u", "i"],
    "target": ["target", "dst", "v", "j"],
    "pair": ["pair", "graphs"],
}


def _pandas(df):
    """polars -> pandas (without pyarrow if it is missing)."""
    if hasattr(df, "to_pandas"):
        try:
            return df.to_pandas()
        except Exception:                               # pyarrow missing
            import pandas as pd
            return pd.DataFrame(df.to_dicts())
    return df.copy()


def _dataset_name(v):
    try:
        names = dict(PRED_DATASETS)                     # noqa: F821  (notebook constant: code -> name)
    except (NameError, TypeError, ValueError):
        names = {}
    if v in names:
        return names[v]
    key = str(v).strip().lower()
    if key in _DATASET_NAMES:
        return _DATASET_NAMES[key]
    if "air" in key:
        return "AirQ"
    if "metr" in key:
        return "METR-LA"
    return str(v)


def _mechanism_name(v):
    key = str(v).strip().lower()
    if key in _MECHANISM_NAMES:
        return _MECHANISM_NAMES[key]
    if "align" in key or "black" in key:
        return "Aligned blocks"
    if "mcar" in key or "block" in key:
        return "MCAR blocks"
    return str(v)


def _columns(df, required, rename=None, optional=()):
    """Finds the required columns (by name or by a usual alias), renames them, and keeps the optional ones."""
    df = _pandas(df)
    rename = dict(rename or {})
    lower = {c.lower(): c for c in df.columns}
    out = {}
    for col in list(required) + list(optional):
        src = rename.get(col)
        if src is None:
            for alias in _ALIASES.get(col, [col]):
                if alias in df.columns:
                    src = alias
                    break
                if alias.lower() in lower:
                    src = lower[alias.lower()]
                    break
        if src is None:
            if col in required:
                raise KeyError(f"column {col!r} not found (columns: {list(df.columns)}); pass rename={{'{col}': '...'}}")
            continue
        out[col] = df[src]
    import pandas as pd
    res = pd.DataFrame(out)
    if "dataset" in res:
        res["dataset"] = res["dataset"].map(_dataset_name)
    if "mechanism" in res:
        res["mechanism"] = res["mechanism"].map(_mechanism_name)
    if "level" in res and res["level"].max() <= 1:
        res["level"] = (res["level"] * 100).round().astype(int)
    return res


def _write(df, name, note=""):
    DASHBOARD_EXPORT.mkdir(parents=True, exist_ok=True)
    path = DASHBOARD_EXPORT / name
    df.to_csv(path, index=False)
    manifest_path = DASHBOARD_EXPORT / "manifest.json"
    manifest = _json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[name] = dict(rows=int(len(df)), columns=list(df.columns), written=_dt.datetime.now().isoformat(timespec="seconds"),
                          note=note)
    manifest_path.write_text(_json.dumps(manifest, indent=1))
    print(f"{path}: {len(df)} rows, columns {list(df.columns)}")
    return path


# %% [markdown]
# ### Export functions

# %%
FURTHER_METRICS = ["mre", "mape", "smape", "pearson", "cosine"]


def export_sweep_metrics(df, rename=None, metrics=None):
    """Table O.7: the further metrics of every construction at every s under the main condition (one row per dataset,
    construction and s). metrics: the metric columns to keep (default: those of FURTHER_METRICS that exist, plus
    rmse)."""
    pdf = _pandas(df)
    avail = {c.lower(): c for c in pdf.columns}
    metrics = metrics or [m for m in FURTHER_METRICS + ["rmse"] if m in avail]
    if not metrics:
        raise KeyError(f"none of the metrics {FURTHER_METRICS} in {list(pdf.columns)}")
    res = _columns(pdf, ["dataset", "construction", "s"], rename)
    for m in metrics:
        res[m.lower()] = pdf[avail.get(m.lower(), m)].values
    res = res.sort_values(["dataset", "construction", "s"])
    return _write(res, "sweep_metrics.csv", "main condition; further metrics of Section 5.5.1")


def export_rob_sweeps(df, rename=None):
    """Figures O.2 to O.4: MAE along the sweep in every missingness condition (main condition included)."""
    res = _columns(df, ["dataset", "construction", "mechanism", "level", "s", "mae"], rename)
    return _write(res.sort_values(["dataset", "construction", "mechanism", "level", "s"]), "rob_sweeps.csv")


TOPOLOGY_COLUMNS = ["density", "degree_std", "conn_ratio", "clustering", "alg_conn", "path_length", "components"]


def export_topology_sweeps(df, rename=None):
    """Figure O.8: the seven topology measures of Section 5.5.2 along the sweep, main condition. rename maps these
    names to the columns of the data frame, e.g. rename={'alg_conn': 'algebraic_connectivity_norm'}."""
    res = _columns(df, ["dataset", "construction", "s"] + TOPOLOGY_COLUMNS, rename)
    return _write(res.sort_values(["dataset", "construction", "s"]), "topology_sweeps.csv")


def export_node_overlap(df, rename=None):
    """Figure O.5: Jaccard index and overlap coefficient of the neighborhoods of every node in every pair of the five
    graphs of a dataset ('GEO-K/PS-K' as in Table A.8)."""
    res = _columns(df, ["dataset", "pair", "node", "jaccard", "overlap"], rename)
    return _write(res, "node_overlap.csv")


def export_nodes(df, rename=None):
    """Coordinates of the nodes (longitude, latitude), by the index of the node in the adjacency matrices."""
    res = _columns(df, ["dataset", "node", "lon", "lat"], rename, optional=["name"])
    return _write(res, "nodes.csv")


def export_edges(df, rename=None):
    """Edges of the selected graphs: one row per unordered node pair and graph."""
    res = _columns(df, ["dataset", "graph", "source", "target"], rename)
    a = res[["source", "target"]].min(axis=1)
    b = res[["source", "target"]].max(axis=1)
    res["source"], res["target"] = a, b
    res = res[res["source"] != res["target"]].drop_duplicates(["dataset", "graph", "source", "target"])
    return _write(res.sort_values(["dataset", "graph", "source", "target"]), "edges.csv")


def export_table(df, name, note=""):
    """Tables O.8 (name='graphs_conditions.csv') and O.19 (name='corr_stability.csv'): written as given, with the column
    names of the data frame as table headers. Round the values as they should appear on the page before the call."""
    return _write(_pandas(df), name, note)


# %% [markdown]
# ### Helpers: from adjacency matrices and coordinates
#
# If the data frames of the edge analysis are not at hand, these helpers build edges.csv and node_overlap.csv from the
# binary adjacency matrices of the selected runs ({graph name: N x N array}, numpy, torch or scipy), with the
# conventions of the thesis: an edge is an unordered pair (a directed edge in either direction counts), a node without
# neighbors in only one of the two graphs has the value 0, and in both graphs the value 1.

# %%
def _dense(a):
    import numpy as np
    if hasattr(a, "toarray"):
        a = a.toarray()
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    a = np.asarray(a) != 0
    np.fill_diagonal(a, False)
    return a | a.T


def edges_from_adjacency(dataset, graphs):
    """graphs: {name: adjacency}. Returns a pandas data frame for export_edges."""
    import numpy as np
    import pandas as pd
    rows = []
    for name, adj in graphs.items():
        a = _dense(adj)
        i, j = np.nonzero(np.triu(a, 1))
        rows.append(pd.DataFrame(dict(dataset=dataset, graph=name, source=i, target=j)))
    return pd.concat(rows, ignore_index=True)


def node_overlap_from_adjacency(dataset, graphs):
    """graphs: {name: adjacency} of the five graphs of a dataset, in the order of Table A.8 (pairs 'A/B')."""
    import itertools
    import numpy as np
    import pandas as pd
    names = list(graphs)
    dense = {n: _dense(graphs[n]) for n in names}
    rows = []
    for a, b in itertools.combinations(names, 2):
        A, B = dense[a], dense[b]
        inter = (A & B).sum(1)
        union = (A | B).sum(1)
        da, db = A.sum(1), B.sum(1)
        smaller = np.minimum(da, db)
        jac = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
        ovl = np.where(smaller > 0, inter / np.maximum(smaller, 1), np.where((da == 0) & (db == 0), 1.0, 0.0))
        jac = np.where((da == 0) ^ (db == 0), 0.0, jac)
        for node in range(A.shape[0]):
            rows.append((dataset, f"{a}/{b}", node, float(jac[node]), float(ovl[node])))
    return pd.DataFrame(rows, columns=["dataset", "pair", "node", "jaccard", "overlap"])


def airq_nodes(h5_path):
    """Coordinates of the AirQ stations from the HDF5 file of the dataset (key 'stations', as in
    datasets/dataloaders/air_quality.py), indexed 0 to N-1 in the order of the stations."""
    import pandas as pd
    st = pd.DataFrame(pd.read_hdf(h5_path, key="stations")).reset_index()
    name = st.columns[0]
    return pd.DataFrame(dict(dataset="AirQ", node=range(len(st)), lon=st["longitude"].values,
                             lat=st["latitude"].values, name=st[name].astype(str).values))


def metrla_nodes(locations_csv, sensor_ids=None):
    """Coordinates of the METR-LA sensors from graph_sensor_locations.csv (columns sensor_id, latitude, longitude).
    sensor_ids: the sensor ids in the order of the nodes of the adjacency matrices (for example the columns of the
    METR-LA data frame); without it, the order of the file is taken as the order of the nodes."""
    import pandas as pd
    loc = pd.read_csv(locations_csv)
    if "sensor_id" not in loc:
        loc["sensor_id"] = range(len(loc))
    loc["sensor_id"] = loc["sensor_id"].astype(str)
    if sensor_ids is not None:
        ids = [str(i) for i in sensor_ids]
        missing = sorted(set(ids) - set(loc["sensor_id"]))
        if missing:
            raise KeyError(f"sensors without coordinates: {missing[:10]}")
        loc = loc.set_index("sensor_id").loc[ids].reset_index()
    return pd.DataFrame(dict(dataset="METR-LA", node=range(len(loc)), lon=loc["longitude"].values,
                             lat=loc["latitude"].values, name=loc["sensor_id"].values))


# %% [markdown]
# ### Run: adapt the names on the left to the variables of the notebook
#
# Leave a line commented out when its data are not at hand: the page then shows the figure of the PDF instead of the
# interactive chart (or, for Tables O.7, O.8 and O.19, a notice). The names below are those of the thesis cells where
# known (PRED_DF of pred_fig_cells.py); the others are placeholders.

# %%
export_sweep_metrics(PRED_DF, rename={"dataset": "dataset_name", "construction": "technique"})          # noqa: F821
# export_rob_sweeps(ROB_DF, rename={"dataset": "dataset_name", "construction": "technique",
#                                   "mechanism": "pattern", "level": "rate"})
# export_topology_sweeps(TOPO_SWEEP_DF, rename={"dataset": "dataset_name", "construction": "technique"})
# export_nodes(pd.concat([airq_nodes(AIRQ_H5), metrla_nodes(METRLA_LOCATIONS_CSV, sensor_ids=METRLA_DF.columns)]))
# export_edges(pd.concat([edges_from_adjacency("AirQ", AIRQ_SELECTED_ADJ),          # {"GEO-K": A, "PS-K": A, ...}
#                         edges_from_adjacency("METR-LA", METRLA_SELECTED_ADJ)]))
# export_node_overlap(pd.concat([node_overlap_from_adjacency("AirQ", AIRQ_SELECTED_ADJ),
#                                node_overlap_from_adjacency("METR-LA", METRLA_SELECTED_ADJ)]))
# export_table(ROB_GRAPHS_TABLE, "graphs_conditions.csv", "Table O.8")
# export_table(ROB_CORR_STABILITY_TABLE, "corr_stability.csv", "Table O.19")
