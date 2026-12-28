"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const all = (selector, root = document) => Array.from(root.querySelectorAll(selector));
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const fixed = value => Number(value).toFixed(2);
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const palette = { unguided: "#7858A4", inl: "#D85464", cfg: "#229A9A" };

function selectButton(group, active) {
  for (const button of all("[aria-pressed]", group)) {
    button.setAttribute("aria-pressed", String(button === active));
  }
}

function updateRange(input, value = input.valueAsNumber) {
  const fraction = (input.valueAsNumber - Number(input.min)) / (Number(input.max) - Number(input.min));
  input.style.setProperty("--progress", fraction * 100 + "%");
  const output = $('output[for="' + input.id + '"]');
  if (output) output.value = fixed(value);
}

function scale([min, max], [a, b], transform = v => v) {
  const offset = transform(min);
  const factor = (b - a) / (transform(max) - offset);
  return v => a + (transform(v) - offset) * factor;
}

function marker(shape, x, y, r, fill, stroke = "#fff", width = 1) {
  const style = `fill="${fill}" stroke="${stroke}" stroke-width="${width}"`;
  switch (shape) {
    case "square":
      return `<rect x="${x-r}" y="${y-r}" width="${2*r}" height="${2*r}" ${style}/>`;
    case "diamond":
      return `<path d="M${x} ${y-r}l${r} ${r} -${r} ${r} -${r} -${r}Z" ${style}/>`;
    case "triangle":
      return `<path d="M${x} ${y-r}l${r*1.16} ${r*1.86}h${-r*2.32}Z" ${style}/>`;
    default:
      return `<circle cx="${x}" cy="${y}" r="${r}" ${style}/>`;
  }
}

// One tooltip serves pointer, touch and keyboard inspection in all four plots.
const tooltip = document.createElement("div");
tooltip.className = "tooltip";
tooltip.hidden = true;
tooltip.setAttribute("role", "status");
document.body.append(tooltip);
let activePlot = null;

function hideTooltip() {
  if (!activePlot) return;
  activePlot.clear();
  activePlot = null;
  tooltip.hidden = true;
}

function inspectPlot(svg, samples, nearest, highlight) {
  let index = -1;
  const plot = {
    clear() {
      index = -1;
      highlight(-1);
    }
  };

  function inspect(i) {
    if (i < 0) return hideTooltip();
    if (i === index) return;
    hideTooltip();
    activePlot = plot;
    index = i;
    const sample = samples[index];
    highlight(index);
    tooltip.innerHTML = sample.html;
    tooltip.hidden = false;
    const anchor = new DOMPoint(sample.x, sample.y).matrixTransform(svg.getScreenCTM());
    const bounds = svg.getBoundingClientRect();
    const { width, height } = tooltip.getBoundingClientRect();
    const gap = 16;
    let left = anchor.x + gap;
    let top = anchor.y - height / 2;
    if (bounds.left > width + gap && innerWidth - bounds.right > width + gap) {
      left = anchor.x < bounds.left + bounds.width / 2 ? bounds.left - width - gap : bounds.right + gap;
    } else if (innerWidth < 600 && (bounds.top > height + gap || innerHeight - bounds.bottom > height + gap)) {
      left = (innerWidth - width) / 2;
      top = bounds.top > height + gap ? bounds.top - height - 8 : bounds.bottom + 8;
    } else if (left + width > innerWidth - 10) {
      left = anchor.x - width - gap;
    }
    if (left < 10) {
      left = (innerWidth - width) / 2;
      top = anchor.y > height + 24 ? anchor.y - height - gap : anchor.y + gap;
    }
    tooltip.style.left = clamp(left, 10, innerWidth - width - 10) + "px";
    tooltip.style.top = clamp(top, 10, innerHeight - height - 10) + "px";
  }

  function point(event) {
    const cursor = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    inspect(nearest(cursor, event.target));
  }
  svg.addEventListener("pointermove", event => {
    if (event.pointerType !== "touch") point(event);
  });
  svg.addEventListener("pointerdown", point);
  svg.addEventListener("pointerleave", event => {
    if (event.pointerType !== "touch") hideTooltip();
  });
  svg.addEventListener("focus", () => {
    if (svg.matches(":focus-visible") && index < 0) inspect(0);
  });
  // Touch sends pointerdown on the new chart before the previous one blurs.
  svg.addEventListener("blur", () => {
    if (activePlot === plot) hideTooltip();
  });
  svg.addEventListener("keydown", event => {
    const last = samples.length - 1;
    const next = { ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: last }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    inspect(clamp(next, 0, last));
  });
}

document.addEventListener("pointerdown", event => {
  if (!event.target.closest(".plot svg")) hideTooltip();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape") hideTooltip();
});
window.addEventListener("scroll", hideTooltip, { passive: true });
window.addEventListener("resize", hideTooltip);

// Table 1 supplies the measurements for both the markers and the tooltip.
function scalingFigure() {
  const svg = $("#teaser");
  const reference = $("#show-cfg");
  const x = scale([75, 840], [92, 634]);
  const y = scale([1.15, 36.25], [395.25, 4], Math.log);
  const rows = all("#imagenet tbody").map(group => {
    const name = $(".backbone th", group).textContent;
    function read(selector) {
      const cells = $(selector, group).cells;
      return {
        parameters: parseFloat(cells[3].textContent),
        nfe: cells[4].textContent,
        ms: cells[5].firstChild.textContent.trim(),
        fid: cells[6].textContent,
        fd: cells[11].textContent
      };
    }
    const base = read(".base"), inl = read(".inl"), cfg = read(".cfg");
    const repa = name.startsWith("REPA");
    const shape = repa ? "diamond" : name.startsWith("DiT") ? "square" : "circle";
    const speedup = $(".inl small", group).textContent.slice(1, -1);
    const methods = [["Unguided", base], ["InL", inl], [repa ? "Interval CFG" : "CFG", cfg]];
    const html = `<strong>${name}</strong> (${base.parameters}M to ${inl.parameters}M)
      <table><thead><tr><th>Method</th><th>FID</th>
      <th><math><msub><mtext>FD</mtext><mtext>DINOv2</mtext></msub></math></th><th>ms/img</th></tr></thead>
      <tbody>${methods.map(([label, row]) =>
        `<tr class="${row === inl ? "inl" : ""}"><th>${label}</th><td>${row.fid}</td><td>${row.fd}</td><td>${row.ms}</td></tr>`
      ).join("")}</tbody></table>
      <small>InL is ${speedup} faster than ${cfg.nfe}-NFE CFG on H100.</small>
      <small>Post-training takes ${group.dataset.minutes} min on four H100s.</small>`;
    return { name, base, inl, cfg, shape, html, x: x(base.parameters), y: y(base.fid) };
  });

  const grid = [1.5, 2, 3, 5, 10, 20, 30].map(v => `
    <path d="M92 ${y(v)}H634" stroke="#E8E4F4" stroke-width="1"/>
    <path d="M85 ${y(v)}H92" stroke="#1C1A24" stroke-width="1.5"/>
    <text x="74" y="${y(v)+7.4}" text-anchor="end">${v}</text>`).join("");
  const ticks = [200, 400, 600, 800].map(v => `
    <path d="M${x(v)} 395.25v7" stroke="#1C1A24" stroke-width="1.5"/>
    <text x="${x(v)}" y="428" text-anchor="middle" textLength="54" lengthAdjust="spacingAndGlyphs">${v}M</text>`).join("");

  // Only the drop arrows are shared. Every marker uses its own measured count.
  const drops = [0, 1, 4].map(i => {
    const row = rows[i];
    const cx = (x(row.base.parameters) + x(row.inl.parameters)) / 2;
    const start = row.y + (i === 4 ? 16 : 14);
    const end = y(i === 4 ? rows[3].inl.fid : row.inl.fid) - 14.5;
    const arrow = tip => `
      <path d="M0 ${start}V${tip-8}" stroke="#E48098" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M0 ${tip}l-5-12 5 2 5-2Z"/>`;
    return `<g transform="translate(${cx} 0)" fill="#E48098">
      ${i !== 4 ? arrow(end) : `<g class="below">${arrow(end)}</g><g class="beside">${arrow(y(rows[2].cfg.fid) - 14)}</g>`}
      <text x="15" y="${(start+end)/2+4.5}" fill="#AC3448" font-style="italic" font-size="20">+2 epochs</text>
    </g>`;
  }).join("");

  function dot(i, key) {
    const model = rows[i], row = model[key];
    const { shape } = model;
    const isReference = key === "cfg";
    const r = { circle: 7.65, square: 6.85, diamond: 9.6 }[shape] + (isReference ? 2.1 : 0);
    const color = key === "base" ? palette.unguided : palette.inl;
    return `<g data-model="${i}" data-series="${key}" class="${isReference ? "reference-point" : ""}">
      ${marker(shape, x(row.parameters), y(row.fid), r, isReference ? "none" : color,
        isReference ? palette.cfg : "#fff", isReference ? 1.7 : 1)}</g>`;
  }
  const labels = rows.map(({name, x: cx, y: cy, inl}, i) => {
    const below = `<text class="below" x="${x(inl.parameters)}" y="${y(inl.fid)+29.5}" text-anchor="middle">${inl.fid}</text>`;
    const beside = `<text class="${i === 4 ? "" : "beside"}" x="${x(inl.parameters)+16}" y="${y(inl.fid)+7.5}">${inl.fid}</text>`;
    return `<text data-model="${i}" x="${cx+16}" y="${cy+[7.5,7.5,-2.5,15.3,7.5][i]}" fill="#4B435F">${i === 4 ? "REPA" : name}</text>
      <g data-model="${i}" fill="#AC3448" font-size="23.5">${i < 2 ? below + beside : i === 4 ? beside : ""}</g>`;
  }).join("");
  svg.innerHTML = `
    <g font-size="22.5" fill="#58516A">${grid}${ticks}</g>
    <path d="M92 4V395.25H634" stroke="#191724" stroke-width="1.5" fill="none"/>
    <g font-size="25" fill="#1C1A24" text-anchor="middle">
      <text x="363" y="460">Parameters</text>
      <text transform="translate(30 200) rotate(-90)">FID-50K (without guidance) ↓</text>
    </g>
    ${drops}
    ${[0,1,3,2,4].map(i => dot(i, "base")).join("")}
    ${rows.map((_,i) => dot(i, "inl")).join("")}
    ${rows.map((_,i) => dot(i, "cfg")).join("")}
    <g font-size="22.5" paint-order="stroke" stroke="white" stroke-width="3">${labels}</g>
    <g font-size="20" fill="#1C1A24">
      <rect x="416" y="10.5" width="212.5" height="59.5" rx="3.5" fill="white" stroke="#D5CDE4" stroke-width="1.25"/>
      <circle cx="434" cy="28" r="5.9" fill="#7858A4"/>
      <text x="449.5" y="33" textLength="172" lengthAdjust="spacingAndGlyphs">Unguided (250 NFE)</text>
      <circle cx="434" cy="54" r="5.9" fill="#D85464"/>
      <text x="449.5" y="59" textLength="122" lengthAdjust="spacingAndGlyphs">InL (250 NFE)</text>
    </g>`;

  function nearest(p, target) {
    const label = target.closest("[data-model]:not([data-series])");
    if (label) return Number(label.dataset.model);
    let best = -1, distance = 25;
    rows.forEach((row, i) => {
      const methods = reference.checked ? [row.base, row.inl, row.cfg] : [row.base, row.inl];
      for (const data of methods) {
        const d = Math.hypot(x(data.parameters) - p.x, y(data.fid) - p.y);
        if (d < distance) { distance = d; best = i; }
      }
    });
    return best;
  }
  const names = all("text[data-model]", svg);
  inspectPlot(svg, rows, nearest, index => names.forEach((name,i) => name.classList.toggle("inspected", i === index)));
  const toggle = () => svg.classList.toggle("show-reference", reference.checked);
  reference.addEventListener("change", toggle);
  toggle();
}

// Figure 5. The outer padding keeps endpoint symbols inside the axes.
const sitScale = [[0.55, 2.35], [0.70, 2.01], [0.85, 1.90], [1.00, 1.94], [1.15, 2.09], [1.30, 2.32]];
const curves = [
  {
    id: "nfe",
    title: "AB2 sampling steps on SiT-XL/2",
    xTitle: "Function evaluations (NFE)", yTitle: "FID-50K ↓",
    x: scale([8, 128], [63, 303], Math.log2), ticksX: [8, 16, 32, 64, 128],
    y: scale([2, 15], [184, 22], Math.log), ticksY: [2, 3, 5, 10, 15],
    legendWidth: 176,
    series: [
      {
        name: "CFG", legend: 'CFG (<tspan font-style="italic">w</tspan>=1.5, 2<tspan font-style="italic">N</tspan> NFE)',
        color: palette.cfg, dash: "6 4", shape: "square",
        data: [[8, 15.22], [12, 6.00], [16, 4.04], [24, 2.73], [32, 2.36], [64, 2.04], [128, 1.99]]
      },
      {
        name: "InL", legend: 'InL (w/o CFG, <tspan font-style="italic">N</tspan> NFE)',
        color: palette.inl, shape: "circle",
        data: [[8, 4.00], [12, 2.62], [16, 2.29], [32, 1.99], [64, 1.94]]
      },
      {
        name: "500-NFE SDE CFG", legend: "500-NFE SDE CFG (1.96)",
        color: palette.cfg, dash: "1.4 2.6", strokeWidth: 1.8,
        data: []
      }
    ]
  },
  {
    id: "scale",
    title: 'Inference scale <tspan font-style="italic">α</tspan> (250 NFE)',
    xTitle: 'Inference scale <tspan font-style="italic">α</tspan>', yTitle: "FID-50K ↓",
    x: scale([0.50, 1.35], [54, 313]), ticksX: [0.6, 0.8, 1.0, 1.2],
    y: scale([1.20, 3.10], [193, 8]), ticksY: [1.2, 1.5, 2, 2.5, 3],
    legendWidth: 131,
    series: [
      { name: "SiT-XL/2", color: palette.inl, shape: "circle", data: sitScale },
      {
        name: "DiT-XL/2", color: palette.cfg, dash: "6 4", shape: "square",
        data: [[0.55, 1.97], [0.70, 1.80], [0.85, 1.76], [1.00, 1.78], [1.15, 1.85]]
      },
      {
        name: "REPA-SiT-XL/2", color: palette.unguided, dash: "6 3 1.8 3", shape: "triangle",
        data: [[0.60, 1.42], [0.75, 1.33], [0.90, 1.32], [1.05, 1.33], [1.20, 1.35]]
      }
    ]
  },
  {
    id: "alignment",
    title: "Alignment with CFG direction",
    xTitle: 'Denoising time <tspan font-style="italic">t</tspan>',
    yTitle: 'cos(Δ<tspan font-style="italic">v</tspan>, <tspan font-style="italic">v</tspan><tspan dy="4" font-size="11" font-style="italic">c</tspan><tspan dy="-4"> − </tspan><tspan font-style="italic">v</tspan><tspan dy="4" font-size="11">∅</tspan><tspan dy="-4">)</tspan>',
    x: scale([0.1, 0.9], [68, 299]), ticksX: [0.1, 0.3, 0.5, 0.7, 0.9],
    y: scale([-0.55, 0.60], [199, 6]), ticksY: [-0.4, -0.2, 0, 0.2, 0.4, 0.6],
    legendWidth: 144,
    series: [
      {
        name: "InL", legend: 'InL (<tspan font-style="italic">v</tspan>(0) − <tspan font-style="italic">v</tspan><tspan dy="3" font-size="9">θ₀</tspan><tspan dy="-3">)</tspan>',
        color: palette.inl, shape: "circle",
        data: [[0.1, 0.380], [0.2, 0.381], [0.3, 0.353], [0.4, 0.276], [0.5, 0.199], [0.6, 0.144], [0.7, 0.110], [0.8, 0.076], [0.9, 0.039]]
      },
      {
        name: "Combined", legend: 'Combined (<tspan font-style="italic">v</tspan>(1) − <tspan font-style="italic">v</tspan><tspan dy="3" font-size="9">θ₀</tspan><tspan dy="-3">)</tspan>',
        color: palette.unguided, dash: "6 4",
        data: [[0.1, 0.056], [0.2, 0.016], [0.3, 0.034], [0.4, 0.032], [0.5, 0.024], [0.6, 0.014], [0.7, 0.006], [0.8, -0.002], [0.9, -0.023]]
      },
      {
        name: "Shortcuts", legend: 'Shortcuts (<tspan font-style="italic">v</tspan>(1) − <tspan font-style="italic">v</tspan>(0))',
        color: palette.cfg, shape: "square",
        data: [[0.1, -0.413], [0.2, -0.469], [0.3, -0.463], [0.4, -0.402], [0.5, -0.321], [0.6, -0.254], [0.7, -0.200], [0.8, -0.143], [0.9, -0.112]]
      }
    ]
  }
];

function drawCurve(spec, panel) {
  const {id, x, y, ticksX, ticksY, series, legendWidth} = spec;
  const svg = $("#" + id);
  const tick = v => id === "nfe" ? v : v.toFixed(1).replace("-", "−");
  const grid = ticksX.map(v => `
    <path d="M${x(v)} 6V199" stroke="#E8E4F4" stroke-width=".7"/>
    <path d="M${x(v)} 199v-3.5" stroke="#58516A"/>
    <text x="${x(v)}" y="216" text-anchor="middle">${tick(v)}</text>`).join("") +
    ticksY.map(v => `
    <path d="M54 ${y(v)}H313" stroke="#E8E4F4" stroke-width=".7"/>
    <path d="M54 ${y(v)}h3.5" stroke="#58516A"/>
    <text x="49" y="${y(v)+4.7}" text-anchor="end"${v < 0 ? ' textLength="25.5" lengthAdjust="spacingAndGlyphs"' : ""}>${tick(v)}</text>`).join("");

  function symbol(series, cx, cy) {
    if (!series.shape) return "";
    return series.shape === "square" ? marker("square", cx, cy, 3.25, "white", series.color, 1.8)
      : marker(series.shape, cx, cy, 3.75, series.color, "#fff", 0.9);
  }
  function line(series, d) {
    return `<path d="${d}" fill="none" stroke="${series.color}" stroke-linejoin="round"
      stroke-width="${series.strokeWidth || 2.7}" stroke-dasharray="${series.dash || "none"}"/>`;
  }
  const plots = series.filter(s => s.data.length).map(s => {
    const d = s.data.map(([a, b]) => x(a) + " " + y(b)).join("L");
    return `<g data-series="${s.name}">${line(s, "M" + d)}
      ${s.data.map(([a,b]) => symbol(s, x(a), y(b))).join("")}</g>`;
  }).join("");
  const compact = id === "alignment" || id === "nfe";
  const spacing = compact ? 17.5 : 18;
  const key = series.map((s,i) => `
    <g transform="translate(5 ${spacing / 2 + (compact ? 0 : 2) + i*spacing})">
      ${line(s, "M0 0H19")}${symbol(s, 9.5, 0)}
      <text x="24" y="4.3">${s.legend || s.name}</text>
    </g>`).join("");
  svg.innerHTML = `
    <g font-size="${id === "alignment" ? 14 : 15}" fill="#58516A">${grid}</g>
    <rect x="54" y="6" width="259" height="193" stroke="#58516A" stroke-width="1.1" fill="none"/>
    ${id === "nfe" ? `<path d="M54 ${y(1.96)}H313" stroke="#229A9A" stroke-width="1.5" stroke-dasharray="1.4 2.6"/>` : ""}
    ${plots}
    <g font-size="16.6" fill="#282430" text-anchor="middle">
      <text x="183.5" y="237">${spec.xTitle}</text>
      <text transform="translate(${id === "alignment" ? 10.5 : 13.5} 102.5) rotate(-90)">${spec.yTitle}</text>
      <text x="160" y="262"><tspan font-weight="bold">(${"abc"[panel]})</tspan> ${spec.title}</text>
    </g>
    <g class="legend" font-size="${compact ? 12.4 : 13.4}" fill="#423B55" transform="translate(${(compact ? 310 : 306)-legendWidth} ${compact ? 9 : 11})">
      <rect width="${legendWidth}" height="${series.length*spacing+(compact ? 0 : 4)}" rx="2.5" fill="white" stroke="#D5CDE4" stroke-width=".8"/>
      ${key}
    </g>
    <g class="guide" pointer-events="none"></g>`;

  // Keep labels inside the key even on systems with wider fallback typefaces.
  for (const label of all(".legend text", svg)) {
    if (label.getComputedTextLength() > legendWidth - 34) {
      label.setAttribute("lengthAdjust", "spacingAndGlyphs");
      label.setAttribute("textLength", legendWidth - 34);
    }
  }

  const values = [...new Set(series.flatMap(s => s.data.map(([a]) => a)))].sort((a,b) => a-b);
  const samples = values.map(at => {
    const measured = series.filter(s => s.data.some(([a]) => a === at)).map(s => {
      const value = s.data.find(([a]) => a === at)[1];
      const label = id === "alignment" ? (value < 0 ? "−" : "+") + Math.abs(value).toFixed(3) : fixed(value);
      const steps = s.name === "CFG" ? at / 2 : at;
      const seriesLabel = id === "nfe" ? `${s.name} (AB2, ${steps} steps)` : s.name;
      return { y: y(value), row: `<div><span>${seriesLabel}</span><b>${label}</b></div>` };
    });
    const title = id === "nfe" ? `${at} NFE (AB2), FID-50K`
      : id === "scale" ? `<math><mi>α</mi><mo>=</mo><mn>${fixed(at)}</mn></math>, FID-50K`
      : `<math><mi>t</mi><mo>=</mo><mn>${at.toFixed(1)}</mn></math>, cosine similarity`;
    const ys = measured.map(m => m.y);
    return { x: x(at), y: Math.min(...ys), ys, html: `<strong>${title}</strong>` + measured.map(m => m.row).join("") };
  });
  const nearest = p => {
    if (p.x < 49 || p.x > 318 || p.y < 2 || p.y > 204) return -1;
    return samples.reduce((best,s,i) => Math.abs(s.x-p.x) < Math.abs(samples[best].x-p.x) ? i : best, 0);
  };
  inspectPlot(svg, samples, nearest, i => {
    const point = samples[i];
    $(".guide", svg).innerHTML = point ? `
      <path d="M${point.x} 6V199" stroke="#58516A" stroke-width=".7" stroke-dasharray="2 3"/>
      ${point.ys.map(cy => `<circle cx="${point.x}" cy="${cy}" r="5.5" fill="none" stroke="#58516A" stroke-width=".8"/>`).join("")}` : "";
  });
}

// The paths in Figure 2 follow the centre lines of the printed arrows.
function animateMethod() {
  const diagram = $("#architecture");
  const scaleInput = $("#inference-scale");
  const play = $("#play");
  const routes = {};
  for (const path of all(".signals path", diagram)) {
    routes[path.id.slice(6)] = {
      path, dot: path.nextElementSibling, length: path.getTotalLength()
    };
  }

  function pulse(route, progress, color, strength = 1) {
    const {dot, path, length} = route;
    if (progress <= 0 || progress >= 1) {
      dot.style.opacity = 0;
      return;
    }
    const point = path.getPointAtLength(length * progress);
    dot.setAttribute("cx", point.x);
    dot.setAttribute("cy", point.y);
    dot.setAttribute("fill", color);
    dot.style.opacity = strength * Math.min(1, progress * 28, (1-progress) * 15);
  }

  function render(t) {
    const teal = "#2CA8A4", rose = "#D85464", purple = "#8464B8";
    const direct = (t - 0.04) / 0.89;
    pulse(routes.direct, direct, teal, direct < 0.12 ? 0.95 : 0.42);

    // At the feature bars the three updates start together. They reach the
    // centre of the top block together, then share the last leg to MSE.
    pulse(routes.feature, t / 0.36, teal);
    for (const name of ["w", "d1", "d2"]) {
      const route = routes[name];
      const top = 1 - 83.4 / route.length;
      const progress = t < 0.835 ? top * (t - 0.36) / 0.475
        : top + (1 - top) * (t - 0.835) / 0.11;
      const strength = t < 0.835 ? 0.96 : Math.max(0, (0.945 - t) / 0.11);
      pulse(route, progress, name === "w" ? rose : purple, strength);
    }
    const inference = (t - 0.075) / 0.87;
    const cached = inference * routes.inference.length < 80.4;
    const hasUpdate = scaleInput.valueAsNumber > 0;
    pulse(routes.inference, inference, cached ? teal : rose, cached || hasUpdate ? 1 : 0);
  }

  let elapsed = 0, previous, frame;
  let paused = false;
  const visible = new Set();
  function tick(now) {
    if (previous !== undefined) elapsed = (elapsed + Math.min(now - previous, 100)) % 6800;
    previous = now;
    render(elapsed / 6800);
    frame = requestAnimationFrame(tick);
  }

  function sync() {
    const reduced = motion.matches;
    play.disabled = reduced;
    play.textContent = reduced ? "Paused" : paused ? "Play" : "Pause";
    play.setAttribute("aria-label", reduced ? "Animation paused for reduced motion" : play.textContent + " signal animation");
    if (paused || reduced || document.hidden || !visible.size) {
      cancelAnimationFrame(frame);
      frame = previous = undefined;
      if (reduced) render(0);
    } else if (frame === undefined) {
      frame = requestAnimationFrame(tick);
    }
  }

  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.isIntersecting) visible.add(entry.target);
      else visible.delete(entry.target);
    }
    sync();
  });
  observer.observe(diagram);
  observer.observe($("#panel-detail"));
  play.addEventListener("click", () => {
    paused = !paused;
    sync();
  });
  document.addEventListener("visibilitychange", sync);
  motion.addEventListener("change", sync);
  sync();
}

function methodFigure() {
  const controls = $("#panel-controls");
  const panels = all("[data-panel]");
  const detail = $("#panel-detail");
  const alpha = $("#inference-scale");
  const shortcuts = $("#shortcut-scale");
  const caption = $("#velocity-caption");
  const viewBoxes = {a: "4 0 248 267", b: "289 0 456 267", c: "781 0 295 267"};
  let view = "all";

  function spotlight(key) {
    view = key;
    selectButton(controls, $('[data-view="' + key + '"]', controls));
    for (const panel of panels) {
      panel.classList.toggle("dimmed", key !== "all" && panel.dataset.panel !== key);
    }
    detail.toggleAttribute("hidden", key === "all");
    if (key !== "all") {
      detail.setAttribute("viewBox", viewBoxes[key]);
      $("use", detail).setAttribute("href", "#panel-" + key);
    }
  }

  // Vector lengths are schematic. Numerical results appear only for
  // configurations evaluated in the paper, never by interpolating FID.
  function report(a, d) {
    const cosine = value => ` <span>(<math><mi mathvariant="normal">cos</mi><mo>=</mo><mo>+</mo><mn>${value}</mn></math>
      at <math><mi>t</mi><mo>=</mo><mn>0.20</mn></math>)</span>`;
    const setting = `<math><msub><mi>s</mi><mi>D</mi></msub><mo>=</mo><mn>${d}</mn></math>`;
    const weight = `<math><mi>α</mi><mo>=</mo><mn>${fixed(a)}</mn></math>`;
    if (view === "a") return `Direct MSE reaches 5.38 FID${cosine("0.05")}.`;
    if (!a && !d) return `Unguided sampling at ${weight} gives 8.54 FID.`;
    if (a === 0.85) {
      if (d === 1) return `Shortcuts on (${setting}) give 4.90 FID${cosine("0.02")}.`;
      if (d === 0.5) return `Half-strength shortcuts (${setting}) give 2.25 FID.`;
      if (d === 0) return `Shortcuts removed (${setting}, ${weight}) give 1.90 FID${cosine("0.38")}.`;
    }
    const measured = !d && sitScale.find(([x]) => x === a);
    if (measured) return `InL at ${weight} reaches ${fixed(measured[1])} FID without guidance.`;
    return `The arrows show the updates at ${setting} and ${weight}. This setting has no reported FID.`;
  }

  function vector(id, start, end, tip) {
    const path = $(id);
    path.setAttribute("d", `M${start.x} ${start.y}L${end.x} ${end.y}`);
    const length = Math.hypot(end.x - start.x, end.y - start.y);
    path.setAttribute("marker-end", length > 12 ? "url(#" + tip + ")" : "none");
    path.style.opacity = Math.min(1, length / 8);
  }

  function draw(interacted) {
    const a = alpha.valueAsNumber, d = shortcuts.valueAsNumber;
    updateRange(alpha);
    updateRange(shortcuts);
    if (interacted) $("#alpha-value").textContent = " (" + fixed(a) + ")";
    const base = {x: 177, y: 154};
    const input = view === "a" ? {x: 191, y: 179} : {x: base.x + 184*a, y: base.y - 77*a};
    const result = {x: input.x - 138*d, y: input.y + 95*d};
    vector("#vector-w", base, input, "rose-tip");
    vector("#vector-d", input, result, "purple-tip");
    $("#prediction").setAttribute("transform", `translate(${result.x} ${result.y})`);
    caption.innerHTML = "<strong>SiT-XL/2.</strong> " + report(a, d);
  }

  function show(key) {
    spotlight(key);
    alpha.value = 0.85;
    shortcuts.value = key === "a" || key === "c" ? 0 : 1;
    draw(true);
  }
  all("[data-view]", controls).forEach(button => {
    button.addEventListener("click", () => show(button.dataset.view));
  });
  for (const panel of panels) {
    panel.addEventListener("click", () => show(panel.dataset.panel === view ? "all" : panel.dataset.panel));
  }
  for (const slider of [alpha, shortcuts]) {
    slider.addEventListener("input", () => {
      if (slider === alpha && !alpha.valueAsNumber) shortcuts.value = 0;
      if (view === "a" || (view === "b" && shortcuts.valueAsNumber !== 1) ||
          (view === "c" && shortcuts.valueAsNumber !== 0)) spotlight("all");
      draw(true);
    });
  }
  draw(false);
  animateMethod();
}

// The comparison plates use only the original, shared-seed samples.
const tilePath = stem => "assets/tiles/" + stem + ".webp";
const methodNames = {
  unguided: "Unguided", kept: "Shortcuts kept", inl: "InL", cfg: "CFG", lora: "LoRA-r32"
};

function image(stem, alt, size = 256) {
  return `<img src="${tilePath(stem)}" alt="${alt}" width="${size}" height="${size}" decoding="async" fetchpriority="low">`;
}

function tile(stem, label, size, variable, value) {
  const setting = variable ? ` at ${variable} = ${value}` : "";
  const math = variable ? ` data-label="${label}" data-variable="${variable}" data-number="${value}"` : "";
  return `<button class="tile" aria-haspopup="dialog"${math}>${image(stem, label + setting, size)}</button>`;
}

function thumbViewer(id, thumbsId, examples, initialLeft, onSelect) {
  const root = $(id);
  const strip = $(thumbsId);
  const slider = $('input[type="range"]', root);
  const [rightImage, leftImage] = all("img", root);
  let left = initialLeft;
  let currentStem = examples[0][0];

  strip.innerHTML = examples.map(([stem, title], i) =>
    `<button data-stem="${stem}" aria-pressed="${i === 0}" aria-label="Select ${title}" title="${title}">
      <img src="${tilePath(stem + "_inl")}" alt="${title}" width="128" height="128" decoding="async">
    </button>`).join("");
  const buttons = all("button", strip);

  function split() {
    $(".curtain", root).style.setProperty("--split", slider.value + "%");
    slider.setAttribute("aria-valuetext", `${slider.value}% ${methodNames[left]}, ${100 - slider.valueAsNumber}% InL`);
  }
  function choose(stem) {
    currentStem = stem;
    const entry = examples.find(row => row[0] === stem) || examples[0];
    const title = entry[1];
    leftImage.src = tilePath(stem + "_" + left);
    rightImage.src = tilePath(stem + "_inl");
    leftImage.alt = title + ", " + methodNames[left];
    rightImage.alt = title + ", InL";
    selectButton(strip, buttons.find(b => b.dataset.stem === stem));
    split();
    if (onSelect) onSelect(entry, left);
  }
  function setLeft(method) {
    left = method;
    choose(currentStem);
  }
  buttons.forEach(button => button.addEventListener("click", () => choose(button.dataset.stem)));
  slider.addEventListener("input", split);
  choose(currentStem);
  return { choose, setLeft };
}

function removalComparison() {
  const classes = [
    ["sc_toucan", "Toucan"], ["sc_lighthouse", "Lighthouse"], ["sc_husky", "Siberian husky"],
    ["sc_flamingo", "Flamingo"], ["sc_lion", "Lion"], ["sc_balloon", "Hot-air balloon"],
    ["sc_castle", "Castle"], ["sc_liner", "Ocean liner"]
  ];
  const classCaption = $("#class-caption");
  thumbViewer("#class-curtain", "#class-thumbs", classes, "unguided", ([, title]) => {
    classCaption.textContent = `${title} (64 AB2 steps, identical noise seed).`;
  });

  const overview = $("#overview");
  const controls = $("#overview-switch");
  const methods = ["unguided", "kept", "inl", "cfg"];
  const methodDesc = { unguided: "Unguided, 64 NFE", kept: "Shortcuts on, 64 NFE", inl: "InL, 64 NFE", cfg: "CFG, 128 NFE" };
  overview.insertAdjacentHTML("beforeend", classes.map(([stem, title], i) =>
    `<div class="columns removal-cols removal-row" data-group="${i < 3 ? "main" : "extra"}"${i >= 3 ? " hidden" : ""}>
      <span class="class-label">${title}</span>
      ${methods.map(key => tile(stem + "_" + key, `${title}, ${methodDesc[key]}`, 256)).join("")}
    </div>`).join(""));
  const rows = all(".removal-row", overview);
  all("button", controls).forEach(button => button.addEventListener("click", () => {
    selectButton(controls, button);
    rows.forEach(row => { row.hidden = row.dataset.group !== button.dataset.group; });
  }));
}

function scaleComparison() {
  const classes = [
    ["maze", "Hedge maze"], ["viper", "Horned viper"], ["wilddog", "African wild dog"],
    ["scooter", "Motor scooter"], ["bluejay", "Blue jay"]
  ];
  const stops = [0, 0.55, 0.85, 1.15, 1.50];
  const slider = $("#sweep-slider");
  const matrix = $("#matrix");
  const grid = $("#sweep-grid");
  grid.innerHTML = `<div class="columns">
    <span class="row-label"><math><mi>α</mi></math></span>${classes.map(([,label]) => `<span>${label}</span>`).join("")}
    </div>` + stops.map(a => {
      const code = String(Math.round(a*100)).padStart(3, "0");
      return `<div class="columns sample-row"><span class="row-label">${fixed(a)}</span>
        ${classes.map(([key,label]) => tile(`alpha_a${code}_${key}`, label + ", SiT-XL/2", 256, "α", fixed(a))).join("")}
      </div>`;
    }).join("");
  const rows = all(".sample-row", grid);
  const nearest = () => stops.reduce((best, value, i) =>
    Math.abs(slider.valueAsNumber-value) < Math.abs(slider.valueAsNumber-stops[best]) ? i : best, 0);

  function update() {
    const index = nearest();
    grid.classList.toggle("expanded", matrix.checked);
    rows.forEach((row,i) => {
      row.hidden = !matrix.checked && index !== i;
      row.classList.toggle("selected", index === i);
    });
    slider.setAttribute("aria-valuetext", "α = " + fixed(stops[index]));
    updateRange(slider, stops[index]);
  }
  slider.addEventListener("input", update);
  slider.addEventListener("change", () => {
    slider.value = stops[nearest()];
    update();
  });
  slider.addEventListener("keydown", event => {
    const shift = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
    if (!shift) return;
    event.preventDefault();
    slider.value = stops[clamp(nearest() + shift, 0, stops.length-1)];
    update();
  });
  matrix.addEventListener("change", update);
  update();
}

function textComparisons() {
  const main = [
    ["t2i_bus", "Bus", "A big purple bus parked in a parking spot."],
    ["t2i_bowl", "Bowl", "A bowl with rice, broccoli and a purple relish."]
  ];
  const coco = [
    ["coco_0", "Cupcake", "A cupcake with pink frosting topped with a candy yellow star."],
    ["coco_1", "Cat", "A cat is on a table next to a remote."],
    ["coco_2", "Elephants", "Two gray elephants standing next to each other on a road."],
    ["coco_3", "Wine", "Glasses of wine, salad and french bread on a wooden table."],
    ["coco_4", "Donuts", "Three different donuts one is pink one is brown and one has white sprinkles."],
    ["coco_5", "Flower", "A purple flower is in a watering can on the window sill."]
  ];
  const geneval = [
    ["geneval_0", "Bench and ball", "A photo of a bench and a sports ball."],
    ["geneval_1", "Wine glasses", "A photo of three wine glasses."],
    ["geneval_2", "Motorcycle", "A photo of a green motorcycle."],
    ["geneval_3", "Ball and boat", "A photo of a yellow sports ball and a green boat."],
    ["geneval_4", "Cow and laptop", "A photo of a cow right of a laptop."]
  ];
  const dpg = [
    ["dpg_0", "Bell peppers", "A vibrant green bell pepper rests to the left of a glossy red bell pepper on a wooden cutting board. […]"],
    ["dpg_1", "Renaissance selfie", "Two elegantly dressed women, adorned in intricate Renaissance gowns with puffed sleeves and rich embroidery, hold up a sleek, modern smartphone to capture a selfie. […]"],
    ["dpg_2", "Calculator", "An illuminated calculator with a sleek, dark casing and round, raised buttons sits flat on a wooden office table. […]"],
    ["dpg_3", "Cocktail", "A close-up view of a chilled Long Island Iced Tea cocktail, served in a tall glass with a lemon wedge perched on the rim. […]"]
  ];

  function plate(target, prompts, methods, a) {
    const scales = {inl: ["α", a], kept: ["α", "0.50"], cfg: ["w", "4.0"]};
    const headings = methods.map(key => {
      const title = key === "kept" ? "Kept" : methodNames[key];
      return `<span>${title}<small>${key === "cfg" ? 64 : 32} NFE</small></span>`;
    });
    $(target).innerHTML = `<div class="columns">${headings.join("")}</div>` +
      prompts.map(([stem, subject, prompt]) => `
        <figure data-collection>
          <figcaption>“${prompt}”</figcaption>
          <div class="columns">${methods.map(key => {
            return tile(stem + "_" + key, subject + ", " + methodNames[key], 512, ...(scales[key] || []));
          }).join("")}</div>
        </figure>`).join("");
  }

  const heroPrompts = [coco[0], main[0], coco[1], coco[2], main[1], coco[3], coco[4], coco[5]];
  thumbViewer("#coco-curtain", "#coco-thumbs", heroPrompts, "unguided", ([, , prompt]) => {
    $("#prompt").textContent = "“" + prompt + "”";
  });
  plate("#coco-main", main, ["unguided", "inl", "cfg"], "0.65");
  plate("#coco-more", coco, ["unguided", "lora", "kept", "inl", "cfg"], "0.65");
  plate("#geneval", geneval, ["unguided", "lora", "inl", "cfg"], "0.50");
  plate("#dpg", dpg, ["unguided", "lora", "inl", "cfg"], "0.50");
  const controls = $("#benchmarks");
  const buttons = all("button", controls);
  buttons.forEach(button => button.addEventListener("click", () => {
    selectButton(controls, button);
    buttons.forEach(b => { document.getElementById(b.getAttribute("aria-controls")).hidden = b !== button; });
  }));
}

function gallery() {
  function fill(key, model, subjects) {
    $("#" + key).innerHTML = subjects.map((subject, i) =>
      tile(`gal_${key}_${String(i).padStart(2,"0")}`, subject + ", " + model)).join("");
  }
  fill("repa", "REPA-SiT-XL/2", [
    "Lawn maze", "Snake", "Red motor scooter", "Cauliflower", "White rotary telephone",
    "Salamander", "Small dog", "Crested bird", "Palace", "Terrier"
  ]);
  fill("dit", "DiT-XL/2", [
    "Snake", "Wolf in snow", "African wild dog", "Motor scooter", "Pink cauliflower",
    "Black rotary telephone", "Axolotl", "Small dog", "Blue jay", "Long-haired terrier"
  ]);
}

function imageViewer() {
  const dialog = $("#lightbox");
  const photo = $("img", dialog);
  const caption = $("#lightbox-caption");
  let images, index;
  function show(i) {
    index = (i + images.length) % images.length;
    photo.src = images[index].src;
    photo.alt = images[index].alt;
    const {label, variable, number} = images[index].parentElement.dataset;
    caption.textContent = variable ? label + " at " : photo.alt;
    if (variable) {
      caption.insertAdjacentHTML("beforeend", `<math><mi>${variable}</mi><mo>=</mo><mn>${number}</mn></math>`);
    }
  }
  $("#visuals").addEventListener("click", event => {
    const button = event.target.closest(".tile");
    if (!button) return;
    images = all(".tile img", button.closest("[data-collection]")).filter(img => !img.closest("[hidden]"));
    show(images.indexOf($("img", button)));
    dialog.showModal();
  });
  $(".previous", dialog).addEventListener("click", () => show(index-1));
  $(".next", dialog).addEventListener("click", () => show(index+1));
  $(".close", dialog).addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", event => {
    if (event.target === dialog) dialog.close();
  });
  dialog.addEventListener("keydown", event => {
    if (event.key === "ArrowLeft") show(index-1);
    if (event.key === "ArrowRight") show(index+1);
  });
}

function copyControl(button) {
  const source = document.getElementById(button.dataset.copy);
  let reset;
  button.addEventListener("click", async () => {
    clearTimeout(reset);
    try {
      await navigator.clipboard.writeText(source.textContent);
      button.textContent = "Copied";
    } catch {
      // Local files and non-secure origins may only support a selection copy.
      const selection = getSelection();
      selection.selectAllChildren(source);
      let copied = false;
      try { copied = document.execCommand("copy"); } catch { /* Leave the text selected. */ }
      if (copied) selection.removeAllRanges();
      button.textContent = copied ? "Copied" : "Selected";
    }
    reset = setTimeout(() => { button.textContent = "Copy"; }, 1700);
  });
}

scalingFigure();
curves.forEach(drawCurve);
methodFigure();
removalComparison();
scaleComparison();
textComparisons();
gallery();
imageViewer();
all("[data-copy]").forEach(copyControl);
