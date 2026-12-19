"""Validate the four refinement logs and replot the losses in Figure 4."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = {
    "None": ("none_01500_training_log.csv", "#687287"),
    "Gram": ("gram_01500_training_log.csv", "#295bd8"),
    "AGA": ("aga_01500_H0_b04_a8_training_log.csv", "#c86a00"),
    "AGA-H": ("aga_01500_H10_b04_a8_training_log.csv", "#00865a"),
}


def load_run(name):
    df = pd.read_csv(HERE / RUNS[name][0])
    np.testing.assert_array_equal(df.step, np.arange(1, 1501))
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"Non-finite entry in {name}")
    total = df.dino + df.ibot + 0.1 * df.koleo + df.relation
    np.testing.assert_allclose(df.total, total, atol=2e-6, rtol=0)
    if name == "None":
        np.testing.assert_equal(df.relation.to_numpy(), 0)
    if name in ("AGA", "AGA-H"):
        np.testing.assert_equal(df.higham_iters.to_numpy(), 0 if name == "AGA" else 10)
        np.testing.assert_allclose(df.retention, df.d_hat / df.d_amp, atol=1e-7, rtol=0)
    return df


def main():
    runs = {name: load_run(name) for name in RUNS}
    print("Mean loss over steps 1401–1500")
    for name, df in runs.items():
        tail = df.tail(100)
        print(f"{name:6}  DINO {tail.dino.mean():.5f}   iBOT {tail.ibot.mean():.5f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key, title in zip(axes, ("dino", "ibot"), ("DINO loss", "iBOT loss")):
        for name, df in runs.items():
            color = RUNS[name][1]
            mean = df[key].rolling(35, center=True, min_periods=1).mean()
            ax.plot(df.step, df[key], color=color, alpha=0.15, lw=0.55, zorder=1)
            ax.plot(df.step, mean, color=color, lw=2, label=name, zorder=2)
        ax.set_title(title, loc="left", weight="bold", pad=10, color="#16263a")
        ax.set(xlabel="Refinement step", xlim=(1, 1500))
        ax.set_xticks([1, 250, 500, 750, 1000, 1250, 1500])
        ax.grid(True, lw=0.65, color="#e1e6ed")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9aa8b9")
        ax.tick_params(colors="#39495b", length=3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               ncol=4, frameon=False, fontsize=11, handlelength=2.8)
    fig.text(0.5, 0.035, "Thin lines show individual steps. Bold lines show a centered 35-step mean.",
             ha="center", fontsize=10, color="#465970")
    fig.tight_layout(rect=(0.01, 0.065, 0.99, 0.90), w_pad=3)
    output = Path.cwd() / "AGA_refinement_losses.png"
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
