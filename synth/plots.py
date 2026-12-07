import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_results(output_dir):
    methods = ["synthpop", "chow_liu_hybrid", "ctab_gan", "real_real_control"]
    labels = ["Synthpop", "Chow–Liu + CART", "CTAB-GAN", "Real reference"]
    colors = ["#0072B2", "#009E73", "#D55E00", "#374151"]
    axes = ["MAP alignment", "LZMA NCD", "Conditional agreement"]

    summary = pd.read_csv(output_dir / "heldout_summary.csv").set_index("metric")
    conditional = [
        name for name in summary.index
        if name.startswith("Conditional TV Dcond: depth 8, equal disjoint fit n=")
    ]
    if len(conditional) != 1:
        raise ValueError("Expected exactly one matched depth-8 conditional score.")

    raw = summary.loc[
        ["MAP alignment: depth 8", "Real–candidate NCD: lzma", *conditional],
        methods
    ].T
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

        # --- RADAR PLOT ---
    n_axes = len(axes)
    angles = np.linspace(0, 2*np.pi, n_axes, endpoint=False)
    closed_angles = np.r_[angles, 2*np.pi]

    fig, ax = plt.subplots(
        figsize=(8, 8),
        subplot_kw={"projection": "polar"},
        layout="none"
    )

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Explicitly enforce a complete circle
    ax.set_thetamin(0)
    ax.set_thetamax(360)
    ax.set_aspect("equal")

    for i, (label, color) in enumerate(zip(labels, colors)):
        values = fidelity.iloc[i].to_numpy()
        closed_values = np.r_[values, values[0]]

        ax.plot(
            closed_angles,
            closed_values,
            color=color,
            label=label,
            linestyle=":" if methods[i] == "real_real_control" else "-",
            linewidth=2
        )

        ax.fill(
            closed_angles,
            closed_values,
            color=color,
            alpha=0.08
        )

    ax.set_xticks(
        angles,
        ["MAP fidelity", "NCD fidelity", "Conditional fidelity"]
    )

    ax.set_ylim(0, 1.04)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="x", pad=15)
    ax.set_title("Held-out survey fidelity", pad=30)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncols=2,
        frameon=False
    )

    fig.subplots_adjust(
        left=0.15,
        right=0.85,
        top=0.85,
        bottom=0.20
    )

    for ext in ("pdf", "png"):
        fig.savefig(
            output_dir / f"fidelity_radar.{ext}",
            dpi=300
        )

    plt.show()
    plt.close(fig)

    # --- BAR PLOT ---
    fig, ax = plt.subplots(figsize=(8, 4), layout="none")

    ax.barh(labels, area_pct, color=colors)
    ax.invert_yaxis()
    ax.axvline(100, color=colors[-1], linestyle=":", linewidth=1.5)
    ax.set_xlim(0, 117)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Triangle area (% of real reference)")

    ax.bar_label(
        ax.containers[0],
        labels=[f"{v:.1f}%" for v in area_pct],
        padding=4
    )

    ax.spines[["right", "top"]].set_visible(False)

    fig.subplots_adjust(
        left=0.27,
        right=0.95,
        top=0.95,
        bottom=0.17
    )

    for ext in ("pdf", "png"):
        fig.savefig(
            output_dir / f"triangle_areas.{ext}",
            dpi=300
        )

    plt.show()
    plt.close(fig)

    return scores