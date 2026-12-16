"""Generate vector Fig. 1 for Paper 7:
(a) Pressurized H2 transmission pipe & semi-elliptical axial surface flaw geometry + EMAT pig.
(b) Closed-loop Physics-Informed Residual Digital Twin & Frailty-Aware POMDP architecture.
"""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

mpl.rcParams.update({
    "font.size": 8.0,
    "pdf.fonttype": 42,
    "font.family": "sans-serif",
})

BLUE = "#156481"
DARK = "#172631"
TEAL = "#248263"
RED = "#b8431b"
AMBER = "#c4841d"
SLATE = "#5a6b78"
PIPE_FILL = "#dce6ec"
H2_FILL = "#e7f3f7"

ROOT = Path(r"C:\Users\chime\Desktop\Publication material\h2-digital-twin-pomdp")
FIG_DIR = ROOT / "figures"
MAN_FIG_DIR = ROOT / "manuscript" / "figures"


def draw_panel_a(ax):
    """(a) 24-inch API 5L X65 H2 pipe cross-section + magnified axial semi-elliptical surface flaw."""
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 6.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a)  Physical asset: pressurized H$_2$ pipe & axial flaw", loc="left", fontsize=9.0, fontweight="bold", color=DARK, pad=4)

    # --- Left sub-diagram: True circular pipe cross-section ---
    cx, cy = 2.25, 3.35
    r_out, r_in = 1.80, 1.34
    ax.add_patch(patches.Circle((cx, cy), r_out, facecolor=PIPE_FILL, edgecolor=DARK, lw=1.35))
    ax.add_patch(patches.Circle((cx, cy), r_in, facecolor=H2_FILL, edgecolor=BLUE, lw=1.05))

    # Internal H2 pressure radial arrows
    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        x0 = cx + 0.60 * np.cos(ang)
        y0 = cy + 0.60 * np.sin(ang)
        x1 = cx + 1.22 * np.cos(ang)
        y1 = cy + 1.22 * np.sin(ang)
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.85, mutation_scale=7))

    ax.text(cx, cy - 0.08, "Gaseous H$_2$\n$p_{\\max}=10$ MPa\n$R=0.5$", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=BLUE,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=BLUE, lw=0.6, alpha=0.94))

    # External axial flaw notch at top of pipe wall
    notch = patches.Polygon([[cx - 0.12, cy + r_out + 0.01], [cx + 0.12, cy + r_out + 0.01], [cx, cy + r_out - 0.30]],
                            closed=True, facecolor=RED, edgecolor=RED, lw=0.8, zorder=6)
    ax.add_patch(notch)

    # Hoop stress arrows on wall
    ax.annotate("", xy=(cx - 0.92, cy + r_out + 0.25), xytext=(cx - 0.26, cy + r_out + 0.25),
                arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.05, mutation_scale=8))
    ax.annotate("", xy=(cx + 0.92, cy + r_out + 0.25), xytext=(cx + 0.26, cy + r_out + 0.25),
                arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.05, mutation_scale=8))
    ax.text(cx, cy + r_out + 0.42, "Hoop stress $\\sigma_h = 191.8$ MPa", ha="center", va="bottom", fontsize=6.4, color=DARK, fontweight="bold")

    # EMAT sensor pill inside pipe
    ax.add_patch(FancyBboxPatch((cx - 0.60, cy + r_in - 0.36), 1.20, 0.30, boxstyle="round,pad=0.04",
                                facecolor=AMBER, edgecolor=DARK, lw=0.8, alpha=0.94, zorder=7))
    ax.text(cx, cy + r_in - 0.21, "EMAT ILI", ha="center", va="center", fontsize=5.8, fontweight="bold", color="white", zorder=8)

    # Pipe OD & wall callout
    ax.annotate("", xy=(cx - r_out, cy - r_out - 0.35), xytext=(cx + r_out, cy - r_out - 0.35),
                arrowprops=dict(arrowstyle="<->", color=SLATE, lw=0.9))
    ax.text(cx, cy - r_out - 0.52, "API 5L X65: $D=610$ mm, $t=15.9$ mm", ha="center", va="top", fontsize=6.1, color=DARK)

    # Zoom connector arrow
    ax.annotate("", xy=(5.15, 5.05), xytext=(cx + 0.20, cy + r_out - 0.05),
                arrowprops=dict(arrowstyle="-|>", color=RED, ls="--", lw=1.0, connectionstyle="arc3,rad=-0.14"))

    # --- Right sub-diagram: Magnified axial wall section ---
    wx0, wy0, ww, wh = 5.20, 1.35, 5.15, 3.80
    ax.add_patch(patches.Rectangle((wx0, wy0), ww, wh, facecolor=PIPE_FILL, edgecolor=DARK, lw=1.2))
    y_lim = wy0 + wh - 0.80 * wh
    ax.plot([wx0, wx0 + ww], [y_lim, y_lim], ls="-.", color=RED, lw=1.0)
    ax.text(wx0 + ww - 0.14, y_lim - 0.08, "Failure limit ($0.8t$ / BS 7910 FAD)", ha="right", va="top", fontsize=5.9, color=RED, fontweight="bold")

    # Semi-elliptical axial surface crack
    fcx, fcy = wx0 + ww / 2.0, wy0 + wh
    c_half, a_dep = 1.65, 1.50
    theta = np.linspace(np.pi, 2 * np.pi, 80)
    ex = fcx + c_half * np.cos(theta)
    ey = fcy + a_dep * np.sin(theta)
    ax.add_patch(patches.Polygon(np.column_stack([ex, ey]), closed=True, facecolor="#f5d5cb", edgecolor=RED, lw=1.45, zorder=4))

    # Depth dimension arrow inside crack (explicit zorder=10 above polygon)
    ax.annotate("", xy=(fcx, fcy), xytext=(fcx, fcy - a_dep),
                arrowprops=dict(arrowstyle="<->", color=RED, lw=1.1), zorder=10)
    ax.text(fcx + 0.16, fcy - 0.48 * a_dep, "Depth $a_t$", ha="left", va="center", fontsize=6.1, color=RED, fontweight="bold", zorder=11)

    # Crack-tip H2 plastic zone halo
    ax.add_patch(patches.Ellipse((fcx, fcy - a_dep), 0.95, 0.44, facecolor="#4aa3ba", edgecolor=BLUE, lw=0.85, ls=":", alpha=0.45, zorder=5))
    ax.text(fcx, fcy - a_dep - 0.34, "H$_2$ plastic zone $r_p$\nDamköhler $\\Pi = D_L/(f_{\\rm eff} r_p^2)$",
            ha="center", va="top", fontsize=5.8, color=BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=BLUE, lw=0.5, alpha=0.92))

    # Surface length 2c
    ax.annotate("", xy=(fcx - c_half, fcy + 0.24), xytext=(fcx + c_half, fcy + 0.24),
                arrowprops=dict(arrowstyle="<->", color=DARK, lw=0.9))
    ax.text(fcx, fcy + 0.36, "Surface length $2c_t$", ha="center", va="bottom", fontsize=6.4, color=DARK, fontweight="bold")

    ax.text(wx0 + ww / 2.0, wy0 - 0.20, "Inner wall (pressurized H$_2$, 1,460 cycles/yr)", ha="center", va="top", fontsize=6.0, color=SLATE)
    ax.text(wx0 + 0.14, wy0 + 0.14, "NDT frailty $\\eta_{\\rm pod}$, EMAT $\\sigma_e = 2.48$ mm", ha="left", va="bottom", fontsize=5.6, color=DARK, style="italic")


def draw_panel_b(ax):
    """(b) Closed-loop Physics-Informed Residual Digital Twin & Frailty-Aware POMDP architecture."""
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 6.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(b)  Closed-loop Digital Twin & POMDP workflow", loc="left", fontsize=9.0, fontweight="bold", color=DARK, pad=4)

    def box(x, y, w, h, title, body, fc, ec, title_col=DARK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.16",
                                    facecolor=fc, edgecolor=ec, lw=1.2, zorder=3))
        ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=6.3, fontweight="bold", color=title_col, zorder=4)
        ax.text(x + w / 2, y + h - 0.48, body, ha="center", va="top", fontsize=5.55, color=DARK, linespacing=1.28, zorder=4)

    # Row 1
    box(0.15, 4.65, 4.70, 1.38, "1. Offline Continuum + Lab Data",
        "2D Phase-Field Damköhler prior (Paper 6)\n+ 65 NIST API 5L X52/X70 measurements",
        "#edf4f7", BLUE, BLUE)
    box(5.65, 4.65, 4.80, 1.38, "2. Physics-Informed Residual GP",
        "$y = m_{\\rm phys}(\\mathbf{x}) + r(\\mathbf{x})$ (ARD Matérn-5/2)\nMean + epistemic $\\sigma_{\\rm epi}(\\mathbf{x})$ in $5.9\\,\\mu$s",
        "#e6f4ef", TEAL, TEAL)

    # Row 2
    box(0.15, 2.38, 4.70, 1.55, "4. Out-of-Sample POMDP Planner",
        "Unified Bayesian 1-yr risk $r_1(b_t)$:\nWAIT | INSPECT | DERATE | REPAIR\nFilters benign shallow EMAT false calls",
        "#fdf0ec", RED, RED)
    box(5.65, 2.38, 4.80, 1.55, "3. Frailty-Aware Bayesian Twin",
        "SMC (2,048, Liu–West) / Grid-Bayes HMM\nTracks $(a_t, c_t, \\ln X_C, \\eta_{\\rm pod}, z_{\\rm epi})$\nExact negative-evidence miss updates",
        "#fff7e8", AMBER, "#996008")

    # Row 3: Physical Pipeline (full width aligned with boxes 1-4)
    box(0.15, 0.35, 10.30, 1.18, "5. Physical Hydrogen Pipeline & EMAT In-Line Inspection",
        "Executes action $\\to$ returns noisy reading $\\hat{a}_k$ (with undercall / benign false calls) or missed scan",
        "#eef2f5", DARK, DARK)

    kw = dict(arrowstyle="-|>", color=DARK, lw=1.2, mutation_scale=9)
    # 1 -> 2
    ax.annotate("", xy=(5.55, 5.34), xytext=(4.95, 5.34), arrowprops=kw)
    # 2 -> 3
    ax.annotate("", xy=(8.05, 4.02), xytext=(8.05, 4.56), arrowprops=kw)
    ax.text(8.22, 4.29, "$\\mu_{\\rm PI-GP},\\sigma_{\\rm epi}$", fontsize=5.8, color=TEAL, va="center", fontweight="bold")
    # 3 -> 4
    ax.annotate("", xy=(4.95, 3.15), xytext=(5.55, 3.15), arrowprops=kw)
    ax.text(5.25, 3.32, "$r_1(b_t)$", ha="center", fontsize=6.0, color=RED, fontweight="bold")
    # 4 -> 5
    ax.annotate("", xy=(2.45, 1.62), xytext=(2.45, 2.29), arrowprops=kw)
    ax.text(2.30, 1.95, "Action $u_t$", ha="right", va="center", fontsize=5.9, color=RED, fontweight="bold")
    # 5 -> 3
    ax.annotate("", xy=(8.05, 2.29), xytext=(8.05, 1.62), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.3, mutation_scale=9))
    ax.text(8.22, 1.95, "ILI obs.\n$o_t$ / miss", ha="left", va="center", fontsize=5.9, color=BLUE, fontweight="bold")


def main():
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.35))
    draw_panel_a(axs[0])
    draw_panel_b(axs[1])
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.03, top=0.90, wspace=0.04)
    for d in (FIG_DIR, MAN_FIG_DIR):
        fig.savefig(d / "fig0_architecture_geometry.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / "fig0_architecture_geometry.png", dpi=600)
    plt.close(fig)
    print("Generated polished fig0_architecture_geometry.pdf & .png!")


if __name__ == "__main__":
    main()
