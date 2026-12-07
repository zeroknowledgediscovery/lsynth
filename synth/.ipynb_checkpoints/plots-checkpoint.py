import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_results(output_dir):
    # Compare held-out scores with the real reference and plot fidelity and area.
    methods = ["synthpop", "chow_liu_hybrid", "ctab_gan", "real_real_control"]
    labels = ["Synthpop", "Chow–Liu + CART", "CTAB-GAN", "Real reference"]
    colors = ["#0072B2", "#009E73", "#D55E00", "#374151"]
    axes = ["MAP alignment", "LZMA NCD", "Conditional agreement"]
    summary = pd.read_csv(output_dir / "heldout_summary.csv").set_index("metric")
    conditional = [name for name in summary.index
                   if name.startswith("Conditional TV Dcond: depth 8, equal disjoint fit n=")]
    if len(conditional) != 1:
        raise ValueError("Expected exactly one matched depth-8 conditional score.")
    raw = summary.loc[["MAP alignment: depth 8", "Real–candidate NCD: lzma", *conditional], methods].T
    raw.columns = axes
    raw[axes[-1]] = 1 - raw[axes[-1]]
    fidelity = 1 - raw.sub(raw.loc["real_real_control"], axis="columns").abs()
    if not np.isfinite(fidelity.to_numpy()).all() or (fidelity.to_numpy() < 0).any():
        raise ValueError("Fidelity coordinates must be finite and nonnegative.")
    a, b, c = fidelity.to_numpy().T
    area = np.sqrt(3) / 4 * (a*b + b*c + c*a)
    area_pct = 100 * area / area[-1]
    scores = raw.add_suffix(" (raw)").join(fidelity.add_suffix(" fidelity"))
    scores["Triangle area"] = area
    scores["Area (% of real reference)"] = area_pct
    scores.to_csv(output_dir / "fidelity_and_areas.csv", index_label="method")

    angles = np.pi/2 - np.arange(3)*2*np.pi/3
    closed_angles = np.r_[angles, angles[0]]
    fig, ax = plt.subplots(figsize=(7.6, 5.6), subplot_kw={"projection": "polar"},
                           layout="constrained")
    for i, (label, color) in enumerate(zip(labels, colors)):
        values = fidelity.iloc[i].to_numpy()
        ax.plot(closed_angles, np.r_[values, values[0]], color=color, label=label,
                linestyle=":" if methods[i] == "real_real_control" else "-", linewidth=2)
    ax.set_xticks(angles, ["MAP fidelity", "NCD fidelity", "Conditional fidelity"])
    ax.set_ylim(0, 1.04)
    ax.set_yticks([.2, .4, .6, .8, 1])
    ax.set_title("Held-out survey fidelity", pad=24)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncols=2, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(output_dir / f"fidelity_radar.{ext}", dpi=180, bbox_inches="tight")
    plt.show()

    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout="constrained")
    ax.barh(labels, area_pct, color=colors)
    ax.invert_yaxis()
    ax.axvline(100, color=colors[-1], linestyle=":", linewidth=1.5)
    ax.set_xlim(0, 117)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Triangle area (% of real reference)")
    ax.bar_label(ax.containers[0], labels=[f"{v:.1f}%" for v in area_pct], padding=4)
    ax.spines[["right", "top"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(output_dir / f"triangle_areas.{ext}", dpi=180, bbox_inches="tight")
    plt.show()
    return scores
