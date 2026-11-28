(() => {
  "use strict";
  const root = document.documentElement;

  // ---------------------------------------------------------------- theme toggle
  const themeBtn = document.getElementById("theme");
  const isDark = () => root.dataset.theme ? root.dataset.theme === "dark"
    : window.matchMedia("(prefers-color-scheme: dark)").matches;
  themeBtn.addEventListener("click", () => {
    const next = isDark() ? "light" : "dark";
    root.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (e) { /* storage may be blocked */ }
  });

  // ---------------------------------------------------------------- mobile menu
  const menu = document.getElementById("menu");
  const nav = document.getElementById("nav");
  menu.addEventListener("click", () => {
    const open = nav.classList.toggle("open");
    menu.setAttribute("aria-expanded", String(open));
  });
  nav.addEventListener("click", (e) => {
    if (e.target.closest("a")) { nav.classList.remove("open"); menu.setAttribute("aria-expanded", "false"); }
  });

  // ---------------------------------------------------------------- data (Phase-I, test set)
  const MODELS = [
    ["Calibrated ensemble", 0.798, 0.089, 48.2, 88.0],
    ["LightGBM", 0.790, 0.075, 50.6, 86.5],
    ["XGBoost", 0.780, 0.086, 53.7, 84.1],
    ["Random Forest", 0.756, 0.055, 55.3, 79.4],
    ["LSTM", 0.752, 0.056, 50.8, 81.9],
    ["GRU", 0.743, 0.056, 49.1, 82.8],
    ["Temporal CNN", 0.726, 0.047, 56.6, 76.4],
    ["Logistic Regression", 0.711, 0.046, 50.1, 79.9],
    ["Linear SVM", 0.707, 0.047, 50.7, 79.8],
  ];
  const LEAD = [["1 hour", 78.7], ["2 hours", 77.5], ["4 hours", 75.0], ["6 hours", 71.1]];

  // tables (always available, so nothing depends on hovering)
  const fill = (id, rows) => {
    const tb = document.getElementById(id);
    rows.forEach((r) => {
      const tr = document.createElement("tr");
      r.forEach((v, i) => {
        const td = document.createElement("td");
        td.textContent = v;
        if (i > 0) td.className = "n";
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
  };
  fill("auroc-table", MODELS.map(([n, a, p, s, sp]) => [n, a.toFixed(3), p.toFixed(3), s.toFixed(1) + "%", sp.toFixed(1) + "%"]));
  fill("lead-table", LEAD.map(([h, v]) => [h, v.toFixed(1) + "%"]));

  // ---------------------------------------------------------------- svg helpers
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  };
  const text = (parent, x, y, str, cls, anchor) => {
    const t = el("text", { x, y, class: cls || "", "text-anchor": anchor || "start", "dominant-baseline": "middle" }, parent);
    t.textContent = str;
    return t;
  };

  function tooltip(card) {
    let tip = card.querySelector(".tooltip");
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "tooltip";
      tip.setAttribute("role", "status");
      const strong = document.createElement("strong");
      const span = document.createElement("span");
      tip.append(strong, span);
      card.appendChild(tip);
    }
    return {
      show(value, label, mark) {
        tip.firstChild.textContent = value;
        tip.lastChild.textContent = label;
        const c = card.getBoundingClientRect();
        const m = mark.getBoundingClientRect();
        tip.style.opacity = "1";
        const w = tip.offsetWidth;
        let left = m.left - c.left + m.width / 2 - w / 2;
        left = Math.max(8, Math.min(left, c.width - w - 8));
        tip.style.left = left + "px";
        tip.style.top = (m.top - c.top - tip.offsetHeight - 8) + "px";
      },
      hide() { tip.style.opacity = "0"; },
    };
  }

  function bindHover(hit, mark, tip, value, label) {
    const on = () => tip.show(value, label, mark);
    hit.addEventListener("pointerenter", on);
    hit.addEventListener("focus", on);
    hit.addEventListener("pointerleave", () => tip.hide());
    hit.addEventListener("blur", () => tip.hide());
  }

  // ---------------------------------------------------------------- AUROC dot plot
  function drawAuroc() {
    const box = document.getElementById("auroc-chart");
    box.textContent = "";
    const W = Math.max(300, box.clientWidth), rowH = 30, top = 8, bottom = 28;
    const left = W < 420 ? 124 : 150, right = 54;
    const H = top + MODELS.length * rowH + bottom;
    const lo = 0.65, hi = 0.82;
    const x = (v) => left + (v - lo) / (hi - lo) * (W - left - right);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
      "aria-label": "Test AUROC by model; the calibrated ensemble is highest at 0.798" }, box);
    [0.65, 0.70, 0.75, 0.80].forEach((t) => {
      el("line", { x1: x(t), x2: x(t), y1: top - 4, y2: H - bottom + 4, class: "gridline" }, svg);
      text(svg, x(t), H - 10, t.toFixed(2), "tick", "middle");
    });
    const tip = tooltip(box.parentElement);
    MODELS.forEach(([name, auc], i) => {
      const cy = top + i * rowH + rowH / 2;
      text(svg, left - 12, cy, name, i === 0 ? "val" : "", "end");
      const hit = el("rect", { x: 0, y: cy - rowH / 2, width: W, height: rowH, class: "hit", tabindex: 0,
        "aria-label": `${name}: AUROC ${auc.toFixed(3)}` }, svg);
      const dot = el("circle", { cx: x(auc), cy, r: i === 0 ? 7 : 5, class: "ring" }, svg);
      if (i === 0) text(svg, x(auc) + 14, cy, auc.toFixed(3), "val");
      bindHover(hit, dot, tip, auc.toFixed(3), name);
    });
  }

  // ---------------------------------------------------------------- lead-time columns
  function drawLead() {
    const box = document.getElementById("lead-chart");
    box.textContent = "";
    const W = Math.max(280, box.clientWidth), H = 250, top = 22, bottom = 30, left = 40, right = 8;
    const y = (v) => top + (1 - v / 100) * (H - top - bottom);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
      "aria-label": "Sepsis patients flagged at least 1, 2, 4 and 6 hours before onset: 78.7, 77.5, 75.0 and 71.1 percent" }, box);
    [0, 25, 50, 75, 100].forEach((t) => {
      el("line", { x1: left, x2: W - right, y1: y(t), y2: y(t), class: t === 0 ? "baseline" : "gridline" }, svg);
      text(svg, left - 8, y(t), t + "%", "tick", "end");
    });
    const band = (W - left - right) / LEAD.length, bw = Math.min(24, band * 0.5);
    const tip = tooltip(box.parentElement);
    LEAD.forEach(([label, v], i) => {
      const cx = left + band * i + band / 2, x0 = cx - bw / 2, y0 = y(v), y1 = y(0), r = 4;
      const hit = el("rect", { x: left + band * i, y: top, width: band, height: H - top - bottom, class: "hit", tabindex: 0,
        "aria-label": `At least ${label} early: ${v.toFixed(1)}%` }, svg);
      // 4px rounded data end, square at the baseline
      const bar = el("path", { class: "mark", d: `M${x0},${y1} V${y0 + r} Q${x0},${y0} ${x0 + r},${y0} H${x0 + bw - r} Q${x0 + bw},${y0} ${x0 + bw},${y0 + r} V${y1} Z` }, svg);
      text(svg, cx, y0 - 10, v.toFixed(1) + "%", "val", "middle");
      text(svg, cx, H - 12, "≥ " + label, "tick", "middle");
      bindHover(hit, bar, tip, v.toFixed(1) + "%", `flagged at least ${label} before onset`);
    });
  }

  const draw = () => { drawAuroc(); drawLead(); };
  draw();
  let t;
  window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(draw, 120); });
})();
