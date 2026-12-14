/* Online appendix of the thesis: view tabs, sortable tables and the interactive charts (plotly.js).
   The chart specifications are in data/<page>.js (window.THESIS_CHARTS), written by tools/thesis_site/build.py. */
(function () {
  "use strict";

  var TEMPLATE = {
    layout: {
      paper_bgcolor: "#181818",
      plot_bgcolor: "#181818",
      font: { family: "system-ui, sans-serif", color: "#e6e6e6", size: 13 },
      colorway: ["#338ced", "#e76624", "#00a888", "#9887ef"],
      xaxis: { gridcolor: "#2b2b2b", linecolor: "#4a4a4a", zerolinecolor: "#3a3a3a", ticks: "outside", tickcolor: "#4a4a4a", automargin: true },
      yaxis: { gridcolor: "#2b2b2b", linecolor: "#4a4a4a", zerolinecolor: "#3a3a3a", ticks: "outside", tickcolor: "#4a4a4a", automargin: true },
      hoverlabel: { bgcolor: "#222", bordercolor: "#555", font: { color: "#f0f0f0", size: 12 } },
      legend: { bgcolor: "rgba(0,0,0,0)" },
      colorscale: {}
    }
  };
  var CONFIG = {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
    toImageButtonOptions: { format: "png", scale: 2 }
  };

  // ---------------------------------------------------------------------------------------------------------
  // tabs
  function initTabs(section) {
    var buttons = section.querySelectorAll(".tabs button");
    buttons.forEach(function (b) {
      b.addEventListener("click", function () {
        buttons.forEach(function (o) { o.setAttribute("aria-selected", o === b ? "true" : "false"); });
        section.querySelectorAll(".view").forEach(function (v) {
          v.hidden = v.getAttribute("data-view") !== b.getAttribute("data-view");
        });
        var plot = section.querySelector('.view[data-view="' + b.getAttribute("data-view") + '"] .plot');
        if (plot) { render(plot); if (plot._done && window.Plotly) { window.Plotly.Plots.resize(plot); } }
      });
    });
  }

  // ---------------------------------------------------------------------------------------------------------
  // sorting: each tbody.rows is sorted on its own, so that rows stay within their group
  function cellValue(row, col) {
    var idx = 0;
    for (var i = 0; i < row.children.length; i++) {
      var c = row.children[i];
      if (idx === col) { return c; }
      idx += parseInt(c.getAttribute("colspan") || "1", 10);
      if (idx > col) { return null; }
    }
    return null;
  }
  function compare(a, b, col, dir) {
    var ca = cellValue(a, col), cb = cellValue(b, col);
    var va = ca && ca.hasAttribute("data-v") ? parseFloat(ca.getAttribute("data-v")) : null;
    var vb = cb && cb.hasAttribute("data-v") ? parseFloat(cb.getAttribute("data-v")) : null;
    if (va !== null && vb !== null) { return (va - vb) * dir; }
    if (va !== null) { return -1; }
    if (vb !== null) { return 1; }
    var ta = ca ? ca.textContent.trim() : "", tb = cb ? cb.textContent.trim() : "";
    if (!ta && tb) { return 1; }
    if (ta && !tb) { return -1; }
    return ta.localeCompare(tb, "en", { numeric: true }) * dir;
  }
  function initSort(table) {
    table.querySelectorAll("tbody.rows").forEach(function (tb) {
      Array.prototype.forEach.call(tb.rows, function (r, i) { r.setAttribute("data-i", i); });
    });
    var heads = table.querySelectorAll("th.sortable");
    heads.forEach(function (th) {
      var btn = th.querySelector("button");
      (btn || th).addEventListener("click", function () {
        var col = parseInt(th.getAttribute("data-col"), 10);
        var state = th.getAttribute("aria-sort");
        var next = state === "ascending" ? "descending" : state === "descending" ? "none" : "ascending";
        heads.forEach(function (o) { o.setAttribute("aria-sort", "none"); });
        th.setAttribute("aria-sort", next);
        table.querySelectorAll("tbody.rows").forEach(function (tb) {
          var rows = Array.prototype.slice.call(tb.rows);
          if (rows.some(function (r) { return r.querySelector("[colspan]"); })) { return; }
          rows.sort(function (a, b) {
            if (next === "none") { return a.getAttribute("data-i") - b.getAttribute("data-i"); }
            return compare(a, b, col, next === "ascending" ? 1 : -1) ||
              (a.getAttribute("data-i") - b.getAttribute("data-i"));
          });
          rows.forEach(function (r) { tb.appendChild(r); });
        });
      });
    });
  }

  // ---------------------------------------------------------------------------------------------------------
  // charts
  // filters of long tables (tables of the export): one selector per column listed in data-filters
  function initFilters(table) {
    var cols = (table.getAttribute("data-filters") || "").split(",").filter(Boolean).map(Number);
    if (!cols.length) { return; }
    var heads = table.querySelectorAll("thead th");
    var rows = Array.prototype.slice.call(table.querySelectorAll("tbody.rows tr"));
    var bar = document.createElement("div");
    bar.className = "controls";
    var section = table.closest("section.item");
    var base = (section && section.id ? section.id : "table") + "-filter-";
    var selects = cols.map(function (col) {
      var values = [];
      rows.forEach(function (r) {
        var c = r.children[col];
        var v = c ? c.textContent.trim() : "";
        if (values.indexOf(v) < 0) { values.push(v); }
      });
      var wrap = document.createElement("span");
      var label = document.createElement("label");
      var sel = document.createElement("select");
      sel.id = base + col;
      label.setAttribute("for", sel.id);
      label.textContent = heads[col].textContent.trim() + ":";
      [["", "All"]].concat(values.map(function (v) { return [v, v]; })).forEach(function (o) {
        var opt = document.createElement("option");
        opt.value = o[0];
        opt.textContent = o[1];
        sel.appendChild(opt);
      });
      sel.setAttribute("data-col", col);
      sel.addEventListener("change", apply);
      wrap.appendChild(label);
      wrap.appendChild(sel);
      bar.appendChild(wrap);
      return sel;
    });
    var count = document.createElement("span");
    count.className = "count";
    count.setAttribute("aria-live", "polite");
    bar.appendChild(count);
    function apply() {
      var shown = 0;
      rows.forEach(function (r) {
        var ok = selects.every(function (s) {
          var c = r.children[Number(s.getAttribute("data-col"))];
          return !s.value || (c && c.textContent.trim() === s.value);
        });
        r.hidden = !ok;
        if (ok) { shown++; }
      });
      count.textContent = shown + " of " + rows.length + " rows";
    }
    var wrapEl = table.closest(".table-wrap") || table;
    wrapEl.parentNode.insertBefore(bar, wrapEl);
    apply();
  }

  function deepMerge(target, src) {
    Object.keys(src).forEach(function (k) {
      var v = src[k];
      if (v && typeof v === "object" && !Array.isArray(v)) {
        if (!target[k] || typeof target[k] !== "object") { target[k] = {}; }
        deepMerge(target[k], v);
      } else { target[k] = v; }
    });
    return target;
  }
  function currentKey(spec, controls) {
    if (!spec.controls || !spec.controls.length) { return Object.keys(spec.views)[0]; }
    return spec.controls.map(function (c) {
      var sel = controls.querySelector('select[data-id="' + c.id + '"]');
      return sel ? sel.value : c.value;
    }).join("|");
  }
  // narrow screens (phones): the chart keeps the layout of the desktop at a width of 640 px and scrolls sideways; the
  // page scrolls over the chart (zoom and pan with the buttons of the toolbar)
  var MIN_WIDTH = 640;
  function adaptNarrow(plot, layout, spec, controls) {
    var height = spec.height || 480;
    plot.style.height = height + "px";
    var narrow = plot.clientWidth > 0 && plot.clientWidth < MIN_WIDTH;
    plot.classList.toggle("narrow", narrow);
    if (!narrow) { return layout; }
    layout.autosize = false;
    layout.width = MIN_WIDTH;
    layout.height = height;
    layout.dragmode = false;
    if (controls && !controls.querySelector(".hint")) {
      var hint = document.createElement("span");
      hint.className = "hint";
      hint.textContent = "Scroll sideways to see the whole chart.";
      controls.appendChild(hint);
    }
    return layout;
  }

  // several changes of the selectors in one task (a script setting two selectors) give one drawing: two calls of
  // Plotly.react in the same task, from 16 lines to 12 or from a linear to a log axis, closed the tab in Chrome
  function draw(plot, spec, controls) {
    if (plot._queued) { return; }
    plot._queued = true;
    window.setTimeout(function () { plot._queued = false; drawNow(plot, spec, controls); }, 0);
  }
  function drawNow(plot, spec, controls) {
    var key = currentKey(spec, controls);
    var view = spec.views[key];
    if (!view) {
      plot.innerHTML = '<p class="pending">No values for this selection.</p>';
      plot._done = false;
      return;
    }
    var layout = deepMerge({ template: TEMPLATE, autosize: true }, JSON.parse(JSON.stringify(view.layout)));
    var data = JSON.parse(JSON.stringify(view.data));
    layout = adaptNarrow(plot, layout, spec, controls);
    var cfg = Object.assign({}, CONFIG, { toImageButtonOptions: { format: "png", scale: 2, filename: plot.getAttribute("data-chart") + (key ? "-" + key.replace(/[^A-Za-z0-9]+/g, "-") : "") } });
    if (plot._done) { window.Plotly.react(plot, data, layout, cfg); }
    else { plot.innerHTML = ""; window.Plotly.newPlot(plot, data, layout, cfg); plot._done = true; }
  }
  function render(plot) {
    if (plot._started || plot.closest("[hidden]")) { return; }
    var id = plot.getAttribute("data-chart");
    var spec = (window.THESIS_CHARTS || {})[id];
    if (!spec || !window.Plotly) {
      plot.innerHTML = '<p class="pending">The chart could not be loaded.</p>';
      return;
    }
    plot._started = true;
    var controls = plot.parentNode.querySelector(".controls");
    (spec.controls || []).forEach(function (c) {
      var wrap = document.createElement("span");
      var label = document.createElement("label");
      var sel = document.createElement("select");
      var sid = id + "-" + c.id;
      label.textContent = c.label + ":";
      label.setAttribute("for", sid);
      sel.id = sid;
      sel.setAttribute("data-id", c.id);
      c.options.forEach(function (o) {
        var opt = document.createElement("option");
        opt.value = o[0];
        opt.textContent = o[1];
        if (o[0] === c.value) { opt.selected = true; }
        sel.appendChild(opt);
      });
      sel.addEventListener("change", function () { draw(plot, spec, controls); });
      wrap.appendChild(label);
      wrap.appendChild(sel);
      controls.appendChild(wrap);
    });
    draw(plot, spec, controls);
  }

  function init() {
    document.querySelectorAll("section.item").forEach(initTabs);
    document.querySelectorAll("table[data-sortable]").forEach(initSort);
    document.querySelectorAll("table[data-filters]").forEach(initFilters);
    var plots = document.querySelectorAll(".plot[data-chart]");
    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) { if (e.isIntersecting) { render(e.target); } });
      }, { rootMargin: "400px 0px" });
      plots.forEach(function (p) {
        p.innerHTML = '<p class="loading">Loading the chart…</p>';
        io.observe(p);
      });
    } else {
      plots.forEach(render);
    }
  }
  if (document.readyState === "loading") { document.addEventListener("DOMContentLoaded", init); } else { init(); }
})();
