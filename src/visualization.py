import matplotlib.pyplot as plt


COLORS = {
    "cVAE": "#AACDDC",
    "Train": "#519A66",
    "line": "#252525",
}


def plot_pce_distribution(df, target_pce=None):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.hist(
        df["PCE_pred"],
        bins=min(30, max(5, len(df))),
        alpha=0.75,
        color=COLORS["cVAE"],
        edgecolor="none",
    )
    if target_pce is not None:
        ax.axvline(
            target_pce,
            color=COLORS["line"],
            linestyle="--",
            linewidth=1.2,
            label="Target PCE",
        )
        ax.legend(frameon=True)
    ax.set_title("Predicted PCE distribution")
    ax.set_xlabel("Predicted PCE (%)")
    ax.set_ylabel("Count")
    ax.grid(True, axis="y", alpha=0.25)
    return fig


def plot_jsc_distribution(df, target_jsc=None):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.hist(
        df["total_Jsc_pred"],
        bins=min(30, max(5, len(df))),
        alpha=0.75,
        color=COLORS["Train"],
        edgecolor="none",
    )
    if target_jsc is not None:
        ax.axvline(
            target_jsc,
            color=COLORS["line"],
            linestyle="--",
            linewidth=1.2,
            label="Target total Jsc",
        )
        ax.legend(frameon=True)
    ax.set_title(r"Predicted total $J_{\mathrm{sc}}$ distribution")
    ax.set_xlabel(r"Predicted total $J_{\mathrm{sc}}$ (mA/cm$^{2}$)")
    ax.set_ylabel("Count")
    ax.grid(True, axis="y", alpha=0.25)
    return fig
