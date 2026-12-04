"""One look for every chart: colours and matplotlib settings."""
import matplotlib
from matplotlib.colors import LinearSegmentedColormap

# One colour per action, in the order of common.CLASSES (checked for colour-blind readers).
COLOURS = ["#5b3cc4", "#1aa7c0", "#c2185b", "#e69500"]
INK, MUTED, PANEL = "#1f1b2e", "#6b6680", "#f4f2fa"
SHADES = LinearSegmentedColormap.from_list("violet", ["#f4f2fa", "#9b86e0", "#3a2391"])

matplotlib.rcParams.update({
    "axes.facecolor": PANEL,
    "axes.edgecolor": PANEL,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "white",
    "grid.linewidth": 1.4,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.labelcolor": MUTED,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "ytick.minor.size": 0,
    "legend.frameon": False,
    "figure.facecolor": "white",
})
