"""Build the report page from the experiment outputs.

    conda run -n aloha-act python scripts/report/extract.py <out>/curves.json   # training curves
    conda run -n aloha-act python scripts/report/stats.py   <out>/stats.json    # dataset numbers
    conda run -n aloha-act python scripts/report/build.py   <out>               # -> <out>/index.html + media/

Run from the project root. template.html holds the text; this script fills in charts, tables and videos.
"""
import json
import math
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1])
TEMPLATE = Path(__file__).with_name("template.html")
(OUT / "media").mkdir(parents=True, exist_ok=True)
curves = json.load(open(OUT / "curves.json"))
stats = json.load(open(OUT / "stats.json"))
DEMO = PROJ / "outputs/demo_libero"
TRAIN = PROJ / "outputs/train_libero"
DEPLOY = PROJ / "outputs/deploy/act_object_cream_cheese_alldemos_seed0_030000"

SUITE_CLS = {"libero_goal": "s1", "libero_spatial": "s2", "libero_object": "s3", "libero_10": "s4"}
SUITE_NAME = {"libero_goal": "goal", "libero_spatial": "spatial", "libero_object": "object", "libero_10": "long"}

# final specialist of every task: (task key, training run, evaluation folder, execution label)
FINAL = [
    ("goal_bowl_stove", "act_goal_bowl_stove_alldemos_chunk20_seed0",
     "goal_bowl_stove_act_goal_bowl_stove_alldemos_chunk20_seed0_030000_nas10_te0.01", "ensembling"),
    ("goal_bowl_plate", "act_goal_bowl_plate_alldemos_chunk20_seed0",
     "goal_bowl_plate_act_goal_bowl_plate_alldemos_chunk20_seed0_030000_nas10_te0.01", "ensembling"),
    ("spatial_between", "act_spatial_between_alldemos_chunk20_seed0",
     "spatial_between_act_spatial_between_alldemos_chunk20_seed0_030000_nas10_te0.01", "ensembling"),
    ("spatial_next_ramekin", "act_spatial_next_ramekin_alldemos_chunk20_seed0",
     "spatial_next_ramekin_act_spatial_next_ramekin_alldemos_chunk20_seed0_030000_nas10_te0.01", "ensembling"),
    ("object_cream_cheese", "act_object_cream_cheese_alldemos_seed0",
     "object_cream_cheese_act_object_cream_cheese_alldemos_seed0_030000_nas10", "re-plan every 10"),
    ("object_butter", "act_object_butter_alldemos_chunk20_seed0_run2",
     "object_butter_act_object_butter_alldemos_chunk20_seed0_run2_030000_nas10", "re-plan every 10"),
    ("long_stove_moka", "act_long_stove_moka_alldemos_chunk20_seed0",
     "long_stove_moka_act_long_stove_moka_alldemos_chunk20_seed0_030000_nas10_te0.01", "ensembling"),
    ("long_soup_cheese", "act_long_soup_cheese_alldemos_chunk20_seed0",
     "long_soup_cheese_act_long_soup_cheese_alldemos_chunk20_seed0_030000_nas10_te0.01", "ensembling"),
]
TASKS = {t["key"]: t for t in stats["tasks"]}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ema(v, a=0.9):
    out, s = [], v[0]
    for x in v:
        s = a * s + (1 - a) * x
        out.append(s)
    return out


def summary(folder):
    return json.load(open(DEMO / folder / "summary.json"))


def episodes(folder):
    return pd.read_csv(DEMO / folder / "episodes.csv").set_index("episode")


# ------------------------------------------------------------------ training curves (log y)
def curve_chart(runs, tag, title, ymin, ymax, ticks, xmax=30000, smooth=0.9):
    """runs: (run, css class, dashed)"""
    W, H, L, R, T, B = 640, 270, 52, 14, 14, 34
    pw, ph = W - L - R, H - T - B
    lx = lambda s: L + pw * s / xmax
    ly = lambda v: T + ph * (1 - (math.log10(max(v, ymin)) - math.log10(ymin)) / (math.log10(ymax) - math.log10(ymin)))
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{title}">']
    for t in ticks:
        y = ly(t)
        g.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<text class="tick" x="{L - 6}" y="{y + 3.5:.1f}" text-anchor="end">{t:g}</text>')
    for s in range(0, xmax + 1, xmax // 3 if xmax <= 30000 else 10000):
        g.append(f'<text class="tick" x="{lx(s):.1f}" y="{H - 14}" text-anchor="middle">{s // 1000}k</text>')
    g.append(f'<text class="tick" x="{L + pw / 2}" y="{H - 1}" text-anchor="middle">training step</text>')
    for run, cls, dashed in runs:
        pts = curves[run][tag]
        vals = ema([p[1] for p in pts], smooth)
        d = " ".join(f"{'M' if i == 0 else 'L'}{lx(p[0]):.1f},{ly(v):.1f}" for i, (p, v) in enumerate(zip(pts, vals)))
        g.append(f'<path class="line {cls}{" dash" if dashed else ""}" d="{d}"/>')
    g.append("</svg>")
    return f'<figure class="chart wide"><figcaption>{title}</figcaption>{"".join(g)}</figure>'


# ------------------------------------------------------------------ success rate (dot + 95% CI)
def rate_chart(rows, caption, label_w=250):
    """rows: (label, sub, k, n, cls)"""
    W, L, R, rowh, T = 640, label_w, 56, 34, 10
    H = T + rowh * len(rows) + 30
    pw = W - L - R
    x = lambda p: L + pw * p
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{caption}">']
    for p in [0, .25, .5, .75, 1]:
        g.append(f'<line class="grid" x1="{x(p):.1f}" x2="{x(p):.1f}" y1="{T}" y2="{T + rowh * len(rows)}"/>'
                 f'<text class="tick" x="{x(p):.1f}" y="{T + rowh * len(rows) + 16}" text-anchor="middle">{p:.0%}</text>')
    for i, (label, sub, k, n, cls) in enumerate(rows):
        y = T + rowh * i + rowh / 2
        lo, hi = wilson(k, n)
        g.append(f'<text class="rl" x="0" y="{y - 2:.1f}">{label}</text>'
                 f'<text class="rs" x="0" y="{y + 11:.1f}">{sub}</text>'
                 f'<line class="ci {cls}" x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<line class="ci {cls}" x1="{x(lo):.1f}" x2="{x(lo):.1f}" y1="{y - 5:.1f}" y2="{y + 5:.1f}"/>'
                 f'<line class="ci {cls}" x1="{x(hi):.1f}" x2="{x(hi):.1f}" y1="{y - 5:.1f}" y2="{y + 5:.1f}"/>'
                 f'<circle class="dot {cls}" cx="{x(k / n):.1f}" cy="{y:.1f}" r="5"/>'
                 f'<text class="val" x="{W}" y="{y + 4:.1f}" text-anchor="end">{k}/{n}</text>')
    g.append("</svg>")
    return f'<figure class="chart wide"><figcaption>{caption}</figcaption>{"".join(g)}</figure>'


# ------------------------------------------------------------------ which episodes failed (strip)
def failure_strip(rows, caption):
    """rows: (label, folder). One square per layout 0..49, filled where the episode failed."""
    W, L, T, rowh, n = 640, 150, 18, 22, 50
    cell = (W - L) / n
    H = T + rowh * len(rows) + 6
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{caption}">']
    for e in range(0, n, 10):
        g.append(f'<text class="tick" x="{L + cell * e + cell / 2:.1f}" y="11" text-anchor="middle">{e}</text>')
    for i, (label, folder) in enumerate(rows):
        y = T + rowh * i
        ok = episodes(folder).success
        g.append(f'<text class="rl" x="0" y="{y + 14:.1f}">{label}</text>')
        for e in range(n):
            cls = "cell ok" if ok.loc[e] else "cell bad"
            g.append(f'<rect class="{cls}" x="{L + cell * e + 1:.1f}" y="{y + 3}" width="{cell - 2:.1f}" height="{rowh - 6}" rx="1.5"/>')
    g.append("</svg>")
    return f'<figure class="chart wide"><figcaption>{caption}</figcaption>{"".join(g)}</figure>'


# ------------------------------------------------------------------ videos
def videos(folder, items, prefix):
    """items: (episode, note or '')"""
    csv = episodes(folder)
    cards = []
    for e, note in items:
        r = csv.loc[e]
        ok = bool(r.success)
        src = DEMO / folder / "videos" / f"{'success' if ok else 'failure'}_ep{e}.mp4"
        name = f"{prefix}_{'success' if ok else 'failure'}_ep{e}.mp4"
        shutil.copy(src, OUT / "media" / name)
        stage = "success" if ok else "failure"
        detail = note or (f"{r.steps} steps" if ok else f"timed out at {r.steps} steps")
        cards.append(f'''<figure class="clip">
  <video src="media/{name}#t=0.1" controls muted loop playsinline preload="metadata"></video>
  <figcaption><span class="pill {'ok' if ok else 'bad'}">{stage}</span> layout {e} <span class="muted">{detail}</span></figcaption>
</figure>''')
    return '<div class="clips">' + "".join(cards) + "</div>"


def last_mean(run, tag, k=10):
    v = [p[1] for p in curves[run][tag][-k:]]
    return sum(v) / len(v)


def minutes(run, steps=30000):
    sps = [v for s, v in curves[run]["train/steps_per_s"] if s > 1000]
    return steps / (sum(sps) / len(sps)) / 60


def mcnemar_p(b, c):
    """Exact two-sided McNemar test: b, c = layouts won by only one side."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def stage_cells(s):
    f = s["failure_stages"]
    return "".join(f"<td class=n>{f[k] or '·'}</td>" for k in ("never_reached", "not_lifted", "not_placed"))


# ------------------------------------------------------------------ section: training
legend_items, curve_runs = [], []
for i, (key, run, _, _) in enumerate(FINAL):
    t = TASKS[key]
    cls, dashed = SUITE_CLS[t["suite"]], i % 2 == 1
    curve_runs.append((run, cls, dashed))
    legend_items.append(f'<span><i class="sw {cls}{" dash" if dashed else ""}"></i>{key}</span>')
fig_l1 = curve_chart(curve_runs, "train/l1", "L1 action loss of the eight final specialists (EMA-smoothed, log scale)",
                     0.05, 1.0, [0.05, 0.1, 0.2, 0.5, 1.0])
legend = '<div class="legend">' + "".join(legend_items) + "</div>"

train_rows = []
for key, run, folder, _ in FINAL:
    cfg = json.load(open(TRAIN / run / "config_used.json"))
    s = summary(folder)
    t = TASKS[key]
    train_rows.append(
        f"<tr><td><code>{key}</code></td><td class=n>{cfg['policy']['chunk_size']}</td><td class=n>{t['demos']}</td>"
        f"<td class=n>{t['demos'] * t['mean_len']:,}</td><td class=n>{last_mean(run, 'train/l1'):.3f}</td>"
        f"<td class=n>{minutes(run):.0f} min</td><td class=n>{s['success_rate']:.0%}</td></tr>")
train_rows.append(
    f"<tr class=dim><td><code>object_butter</code> run 1</td><td class=n>50</td><td class=n>45</td><td class=n>7,110</td>"
    f"<td class=n>{last_mean('act_object_butter_alldemos_seed0', 'train/l1'):.3f}</td>"
    f"<td class=n>{minutes('act_object_butter_alldemos_seed0'):.0f} min</td><td class=n>60%</td></tr>")

# ------------------------------------------------------------------ section: results overview
overview_rows, overview_chart_rows = [], []
for key, run, folder, exe in FINAL:
    s, t = summary(folder), TASKS[key]
    lo, hi = wilson(s["successes"], s["episodes"])
    cls = SUITE_CLS[t["suite"]]
    overview_chart_rows.append((key, f"{SUITE_NAME[t['suite']]} · {exe}", s["successes"], s["episodes"], cls))
    steps = s["mean_steps_success"]
    overview_rows.append(
        f"<tr><td><code>{key}</code></td><td>{SUITE_NAME[t['suite']]}</td><td>{exe}</td>"
        f"<td class=n>{s['successes']}/{s['episodes']}</td><td class=n>{lo:.0%}–{hi:.0%}</td>{stage_cells(s)}"
        f"<td class=n>{steps:.0f} / {t['mean_len']}</td></tr>")
fig_all = rate_chart(overview_chart_rows, "Final specialist per task: success over the 50 fixed layouts, 95% Wilson interval")

CC = FINAL[4][2]
B1 = "object_butter_act_object_butter_alldemos_seed0_030000_nas10"
B2 = FINAL[5][2]
fig_cc = rate_chart([("execute 50 of 50", "open loop, as trained", 1, 50, "s3"),
                     ("execute 10 of 50", "re-plan every 10 steps", 49, 50, "s3")],
                    "Cream cheese: success over the 50 fixed layouts, 95% Wilson interval")
fig_b = rate_chart([("run 1 · execute 10 of 50", "re-plan every 10 steps", 30, 50, "m"),
                    ("run 1 · execute 5 of 50", "re-plan every 5 steps", 26, 50, "m"),
                    ("run 1 · temporal ensembling", "coeff 0.01, predict every step", 7, 50, "m"),
                    ("run 2 · execute 10 of 20", "re-plan every 10 steps", 40, 50, "s3"),
                    ("run 2 · temporal ensembling", "coeff 0.01, predict every step", 26, 50, "s3")],
                   "Butter: success over the 50 fixed layouts, 95% Wilson interval")

V = {
    "VID_GOAL": videos(FINAL[0][2], [(25, ""), (31, "")], "goal_stove")
                + videos(FINAL[1][2], [(25, ""), (40, "")], "goal_plate"),
    "VID_SPATIAL": videos(FINAL[2][2], [(26, ""), (18, "bowl held over the plate, never released")], "spatial_between")
                   + videos(FINAL[3][2], [(26, ""), (12, "bowl ends on the plate rim; goal check not met"),
                                          (39, "hovers over the bowls at the back, never lifts one")], "spatial_ramekin"),
    "VID_CC": videos(CC, [(25, ""), (30, ""), (45, "12 grasp attempts, box never lifted")], "cream_cheese"),
    "VID_B1": videos(B1, [(24, ""), (1, "10 grasp attempts"), (2, "9 grasp attempts")], "butter_run1"),
    "VID_B2": videos(B2, [(26, ""), (31, ""), (2, "5 grasp attempts"), (36, "8 grasp attempts")], "butter_run2"),
    "VID_LONG": videos(FINAL[6][2], [(24, ""), (14, "stove on, then the arm stalls beside the pot"),
                                     (44, "stove on, pot never grasped")], "long_moka")
                + videos(FINAL[7][2], [(25, ""), (8, "soup in, basket knocked over reaching for the cheese"),
                                       (47, "soup dropped on the basket rim")], "long_soup"),
}

# ------------------------------------------------------------------ section: deployment
base = "object_cream_cheese_act_object_cream_cheese_alldemos_seed0_030000_nas10"
DEP = [  # label, sub, folder, cls
    ("PyTorch FP32", "reference", base, "m"),
    ("PyTorch FP32, rerun", "determinism check", base + "_pytorch_rerun", "m"),
    ("PyTorch + noise 0.0005", "about the size of the FP16 error", base + "_pytorch_noise0.0005", "m"),
    ("PyTorch + noise 0.01", "larger than the INT8 error", base + "_pytorch_noise0.01", "m"),
    ("TensorRT FP16", "", base + "_trt-fp16", "s4"),
    ("TensorRT INT8 planned", "5 of 10 groups INT8", base + "_trt-int8_planned", "s4"),
    ("TensorRT INT8 all", "every group INT8", base + "_trt-int8_all", "s4"),
]
fig_dep = rate_chart([(l, sub, summary(f)["successes"], 50, c) for l, sub, f, c in DEP],
                     "Cream cheese, re-plan every 10: closed-loop success by backend, 95% Wilson interval")
fig_strip = failure_strip([(l, f) for l, _, f, _ in DEP], "Which of the 50 layouts failed (red) under each backend")
ref = episodes(base)
q = json.load(open(DEPLOY / "quantise_results.json"))["results"]
dep_rows = []
for l, sub, f, _ in DEP:
    s, e = summary(f), episodes(f)
    changed = int((e.steps != ref.steps).sum())
    key = {"TensorRT FP16": "fp16", "TensorRT INT8 planned": "int8_planned", "TensorRT INT8 all": "int8_all"}.get(l)
    err = f"{q[key]['vs_fp32']['exec_mean_abs']:.4f}" if key else ("0" if "noise" not in l else "n/a")
    lo, hi = wilson(s["successes"], 50)
    dep_rows.append(f"<tr><td>{l}</td><td class=n>{err}</td><td class=n>{s['successes']}/50</td><td class=n>{lo:.0%}–{hi:.0%}</td>"
                    f"<td class=n>{s['mean_steps_success']:.0f}</td><td class=n>{changed}</td></tr>")
plan_rows = []
for key, label in [("fp16", "fp16"), ("int8_planned", "int8_planned"), ("int8_all", "int8_all")]:
    r = q[key]
    plan_rows.append(
        f"<tr><td><code>{label}</code></td><td>{', '.join(r['int8_groups']) or 'none'}</td><td class=n>{r['engine_mb']:.0f} MB</td>"
        f"<td class=n>{r['latency_ms']['median']:.2f} ms</td><td class=n>{r['vs_fp32']['exec_mean_abs']:.4f}</td>"
        f"<td class=n>{r['vs_fp32']['exec_p99_abs']:.3f}</td><td class=n>{r['vs_fp32']['gripper_flips_exec']}</td></tr>")
plan_rows.insert(0, f"<tr class=dim><td>PyTorch FP32</td><td>n/a</td><td class=n>139 MB (ONNX)</td>"
                    f"<td class=n>{q['pytorch_fp32']['latency_ms']['median']:.2f} ms</td><td class=n>0</td><td class=n>0</td><td class=n>0</td></tr>")
V["VID_DEP"] = videos(base + "_trt-fp16", [(32, "TensorRT FP16"), (8, "TensorRT FP16; succeeds in PyTorch")], "trt_fp16") \
    + videos(base + "_trt-int8_planned", [(40, "TensorRT INT8 planned"), (8, "TensorRT INT8 planned")], "trt_int8")

# ------------------------------------------------------------------ section: SmolVLA generalist
SV_RUN = "smolvla_8tasks_alldemos_chunk50_seed0_run5"
SV = {key: f"{key}_{SV_RUN}_060000" for key, *_ in FINAL}
SHORT = {"goal_bowl_stove": "goal stove", "goal_bowl_plate": "goal plate", "spatial_between": "spatial between",
         "spatial_next_ramekin": "spatial ramekin", "object_cream_cheese": "cream cheese", "object_butter": "butter",
         "long_stove_moka": "stove + moka", "long_soup_cheese": "soup + cheese"}
fig_sv_loss = curve_chart([(SV_RUN, "s4", False)], "train/loss",
                          "SmolVLA generalist: flow-matching loss on all 8 tasks (EMA-smoothed, log scale)",
                          0.01, 0.5, [0.01, 0.02, 0.05, 0.1, 0.2, 0.5], xmax=60000, smooth=0.97)
sv_chart_rows, sv_strip_rows, sv_rows = [], [], []
tot = dict(a=0, s=0, b=0, c=0, both=0, none=0)
for key, run, folder, exe in FINAL:
    a, s, t = summary(folder), summary(SV[key]), TASKS[key]
    ea, es = episodes(folder), episodes(SV[key])
    assert (ea.seed == es.seed).all()  # same layouts and seeds: a paired comparison
    both = int((ea.success & es.success).sum()); b = int((ea.success & ~es.success.astype(bool)).sum())
    c = int((~ea.success.astype(bool) & es.success).sum()); none = 50 - both - b - c
    p = mcnemar_p(b, c)
    for k, v in dict(a=a["successes"], s=s["successes"], b=b, c=c, both=both, none=none).items():
        tot[k] += v
    cls = SUITE_CLS[t["suite"]]
    sv_chart_rows += [(key, f"ACT specialist · {exe}", a["successes"], 50, "m"), ("", "SmolVLA generalist", s["successes"], 50, cls)]
    sv_strip_rows += [(f"{SHORT[key]} · ACT", folder), (f"{SHORT[key]} · VLA", SV[key])]
    d = (s["successes"] - a["successes"]) * 2
    pill = f'<span class="pill bad">p {p:.3f}</span>' if p < 0.05 else f'<span class="pill todo">p {p:.2f}</span>'
    sv_rows.append(
        f"<tr><td><code>{key}</code></td><td class=n>{a['successes']}/50</td><td class=n>{s['successes']}/50</td>"
        f"<td class=n>{'+' if d > 0 else ''}{d}</td><td class=n>{both} · {b} · {c} · {none}</td><td class=n>{pill}</td>"
        f"{stage_cells(s)}<td class=n>{s['mean_steps_success']:.0f} / {a['mean_steps_success']:.0f}</td></tr>")
p_all = mcnemar_p(tot["b"], tot["c"])
lo_a, hi_a = wilson(tot["a"], 400); lo_s, hi_s = wilson(tot["s"], 400)
sv_rows.append(
    f"<tr class=hl><td>all 8 tasks</td><td class=n>{tot['a']}/400</td><td class=n>{tot['s']}/400</td>"
    f"<td class=n>{(tot['s'] - tot['a']) / 4:+.2f}</td><td class=n>{tot['both']} · {tot['b']} · {tot['c']} · {tot['none']}</td>"
    f"<td class=n><span class=\"pill bad\">p {p_all:.4f}</span></td><td class=n></td><td class=n></td><td class=n></td><td class=n></td></tr>")
fig_sv = rate_chart(sv_chart_rows, "Per task: ACT specialist (grey) and the one SmolVLA generalist (colour), 50 fixed layouts, 95% Wilson interval")
fig_sv_strip = failure_strip(sv_strip_rows, "Which of the 50 layouts failed (red): ACT specialist vs SmolVLA generalist, same layout in each column")
act_minutes = sum(minutes(run) for _, run, _, _ in FINAL)
sv_hours = minutes(SV_RUN, 60000) / 60
SV_TOTALS = (f"{tot['s']}/400 = {tot['s'] / 4:.1f}% (95% CI {lo_s:.1%}–{hi_s:.1%}) for SmolVLA against "
             f"{tot['a']}/400 = {tot['a'] / 4:.1f}% ({lo_a:.1%}–{hi_a:.1%}) for the eight specialists")
V["VID_SV_GOAL"] = videos(SV["goal_bowl_stove"], [(26, "“put the bowl on the stove”")], "vla_goal_stove") \
    + videos(SV["goal_bowl_plate"], [(25, "“put the bowl on the plate”")], "vla_goal_plate")
V["VID_SV_FAIL"] = videos(SV["spatial_between"], [(41, "spatial between: 10 grasp attempts at the bowls by the plate"),
                                                  (47, "spatial between: 5 grasp attempts, bowl never lifted")], "vla_spatial_between") \
    + videos(SV["long_soup_cheese"], [(24, "soup + cheese"), (3, "soup + cheese: 19 grasp attempts, soup never lifted"),
                                      (49, "soup + cheese: 13 grasp attempts, soup never lifted")], "vla_long_soup")

# ------------------------------------------------------------------ dataset tables
SUITE_DESC = {"libero_spatial": "Same objects; the target bowl is identified by where it sits.",
              "libero_object": "Same kind of scene; a different grocery item to pick each task.",
              "libero_goal": "Same scene and objects; only the instruction changes the goal.",
              "libero_10": "Long-horizon tasks with two sub-goals."}
suite_rows = "".join(
    f"<tr><td><code>{k}</code></td><td>{SUITE_DESC[k]}</td><td class=n>{v['demos']}</td><td class=n>{v['frames']:,}</td>"
    f"<td class=n>{v['mean_len']}</td><td class=n>{v['min_len']}–{v['max_len']}</td></tr>" for k, v in stats["suites"].items())
result_of = {key: summary(folder)["success_rate"] for key, _, folder, _ in FINAL}
task_rows = "".join(
    f"<tr><td><code>{t['key']}</code></td><td>{SUITE_NAME[t['suite']]}</td><td class=n>{t['sim_id']} / {t['task_index']}</td>"
    f"<td>{t['instruction']}</td><td class=n>{t['demos']}</td><td class=n>{t['mean_len']}</td>"
    f"<td class=n>{result_of[t['key']]:.0%}</td></tr>" for t in stats["tasks"])

html = TEMPLATE.read_text()
fills = dict(FIG_L1=fig_l1, LEGEND=legend, TRAIN_ROWS="".join(train_rows), FIG_ALL=fig_all,
             OVERVIEW_ROWS="".join(overview_rows), FIG_CC=fig_cc, FIG_B=fig_b, FIG_DEP=fig_dep, FIG_STRIP=fig_strip,
             DEP_ROWS="".join(dep_rows), PLAN_ROWS="".join(plan_rows), SUITE_ROWS=suite_rows, TASK_ROWS=task_rows,
             FIG_SV_LOSS=fig_sv_loss, FIG_SV=fig_sv, FIG_SV_STRIP=fig_sv_strip, SV_ROWS="".join(sv_rows),
             SV_TOTALS=SV_TOTALS, SV_P=f"{p_all:.4f}", SV_B=str(tot["b"]), SV_C=str(tot["c"]),
             ACT_HOURS=f"{act_minutes / 60:.1f}", SV_HOURS=f"{sv_hours:.1f}", **V)
for k, v in fills.items():
    html = html.replace("{{" + k + "}}", v)
assert "{{" not in html, html[html.index("{{"):html.index("{{") + 40]
(OUT / "index.html").write_text(html)
print("ok", len(html), len(list((OUT / "media").iterdir())), "videos")
