import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from rram_sim.core import run_experiment

st.set_page_config(page_title="RRAM Adaptive Precision Simulator", layout="wide")
st.title("RRAM Crossbar Adaptive Precision Simulator")
st.caption("Behavioural simulator. Energy is assumption-based, not measured.")

with st.sidebar:
    st.header("Configuration")
    dataset = st.selectbox("Dataset", ["digits"], help="MNIST and CIFAR-10 are not in this version.")
    hidden1 = st.number_input("Hidden layer 1", 16, 512, 128, step=16)
    hidden2 = st.number_input("Hidden layer 2", 8, 256, 64, step=8)
    seeds_n = st.slider("Number of seeds", 1, 10, 5)
    epochs = st.slider("Epochs", 5, 100, 50, step=5)
    lr = st.select_slider("Learning rate", options=[0.01, 0.03, 0.1, 0.3], value=0.1)
    batch = st.selectbox("Batch size", [16, 32, 64, 128], index=1)
    sigmas_txt = st.text_input("Read-noise sigmas (comma separated)", "0.0, 0.05, 0.10")
    g_min = st.number_input("G_MIN (S)", value=1e-5, format="%.1e")
    g_max = st.number_input("G_MAX (S)", value=1e-3, format="%.1e")
    levels_txt = st.text_input("Conductance levels (ascending, comma separated)", "64, 128, 256",
                               help="The first level is the cheap first pass that supplies the confidence.")
    st.header("Energy model (assumed)")
    v_read = st.number_input("Read voltage (V)", value=0.1, format="%.2f")
    t_read = st.number_input("Read pulse tau (s)", value=1e-3, format="%.1e")
    e_adc = st.number_input("ADC energy unit (J)", value=1e-14, format="%.1e")


def parse_list(txt):
    return [float(x.strip()) for x in txt.split(",") if x.strip()]


try:
    levels = [int(x) for x in parse_list(levels_txt)]
    assert len(levels) >= 2 and levels == sorted(set(levels)) and levels[0] >= 2
except (ValueError, AssertionError):
    st.error("Levels must be at least two distinct integers >= 2, in ascending order.")
    st.stop()

st.subheader("Threshold search grids")
st.caption(f"{len(levels) - 1} thresholds for {len(levels)} levels. Thresholds must decrease: "
           "T1 > T2 > ... Confidence below T1 escalates beyond the first level.")
legacy = levels == [64, 128, 256]
grid_defaults = (["0.80, 0.85, 0.90, 0.95, 0.99", "0.40, 0.50, 0.60, 0.70, 0.80"] if legacy
                 else ["0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99"] * (len(levels) - 1))
cols = st.columns(len(levels) - 1)
grid_txts = [c.text_input(f"T{i + 1} values", grid_defaults[i], key=f"grid_{levels}_{i}")
             for i, c in enumerate(cols)]


run_btn = st.button("Run experiment", type="primary")

if run_btn:
    cfg = {
        "dataset": dataset,
        "sizes": [64, int(hidden1), int(hidden2), 10],
        "seeds": list(range(seeds_n)),
        "epochs": int(epochs),
        "lr": float(lr),
        "batch": int(batch),
        "g_min": float(g_min),
        "g_max": float(g_max),
        "noise_sigmas": parse_list(sigmas_txt),
        "levels": levels,
        "threshold_grids": [parse_list(t) for t in grid_txts],
        "energy": {"v_read": float(v_read), "t_read": float(t_read), "e_adc_unit": float(e_adc)},
    }
    with st.spinner("Training and evaluating... this can take a few minutes"):
        rows = run_experiment(cfg)
    st.session_state["df"] = pd.DataFrame(rows)

if "df" in st.session_state:
    df = st.session_state["df"]

    st.subheader("Results (mean ± std over seeds)")
    fixed_levels = sorted(int(c[5:-4]) for c in df.columns if c.startswith("fixed") and c.endswith("_acc"))
    summary = []
    for sigma, sub in df.groupby("sigma"):
        r = {"sigma": f"{sigma * 100:.0f}%"}
        for L in fixed_levels:
            v = sub[f"fixed{L}_acc"] * 100
            r[f"Fixed {L} (%)"] = f"{v.mean():.2f} ± {v.std(ddof=0):.2f}"
        v = sub["adaptive_acc"] * 100
        r["Adaptive (%)"] = f"{v.mean():.2f} ± {v.std(ddof=0):.2f}"
        lv = sub["adaptive_avg_levels"]
        r["Avg levels"] = f"{lv.mean():.1f} ± {lv.std(ddof=0):.1f}"
        e = sub[f"energy_adaptive_vs_fixed{fixed_levels[0]}_pct"]
        r[f"Energy vs fixed-{fixed_levels[0]} (%)"] = f"{e.mean():+.1f} ± {e.std(ddof=0):.1f}"
        summary.append(r)
    st.dataframe(pd.DataFrame(summary), use_container_width=True)

    st.subheader("Accuracy vs read noise")
    names = {f"fixed{L}_acc": f"Fixed {L}" for L in fixed_levels}
    names["adaptive_acc"] = "Adaptive"
    long = (df.groupby("sigma")[list(names.keys())].mean().reset_index()
              .melt("sigma", var_name="method", value_name="accuracy"))
    long["method"] = long["method"].map(names)
    long["accuracy"] = long["accuracy"] * 100
    chart = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("sigma:Q", title="Read noise sigma"),
        y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[float(np.floor(long["accuracy"].min())) - 1, 100]),
                title="Test accuracy (%)"),
        color="method:N",
        strokeDash="method:N",
    )
    st.altair_chart(chart, use_container_width=True)

    st.subheader("Per-seed results")
    st.dataframe(df, use_container_width=True)

    st.download_button("Download CSV", df.to_csv(index=False), "results.csv", "text/csv")

with st.expander("About this simulator"):
    st.markdown("""
- **Accuracy and precision:** numpy MLP, post-training symmetric quantization, differential conductance mapping.
- **Read noise:** multiplicative, G × (1 + σ·N(0,1)), clipped to [G_MIN, G_MAX].
- **Adaptive rule:** confidence (max softmax of the first-level model) selects one of the configured levels. Thresholds tuned on validation, test used once.
- **Not included:** circuit, area, latency, and measured energy.
- **Known result:** with 64/128/256 levels, adaptive matches fixed-256 accuracy with ~26% average levels, but shows no energy saving in the current model: each escalation costs another full array read.
""")