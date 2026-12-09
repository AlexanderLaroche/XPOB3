"""greenGOBLIN software logo, comic-book style: an (original) goblin in a BP-to-RP (blue + red = purple) flight suit
surfing the Gaia spacecraft like a glider (sunshield = wing, thermal tent = fin, thruster trail), holding up a hot
blue star.

    python docs/logo/src/make_logo.py        -> docs/logo/greengoblin_logo.png, docs/logo/greengoblin_icon.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Ellipse, Polygon, Wedge
from matplotlib.transforms import Affine2D

OUT = Path(__file__).resolve().parents[1]
INK = "#111111"
BP, RP, PURPLE, PURPLE_D = "#3d5afe", "#e53935", "#8e3fbf", "#5b2380"
SKIN, SKIN_L, SKIN_D = "#58b847", "#8fd67d", "#2f7a26"
GOLD, GOLD_D, PANEL = "#f2b632", "#b47d10", "#1f3fa0"
BPRP = LinearSegmentedColormap.from_list("bprp", [BP, PURPLE, RP])
OUTLINE = [pe.Stroke(linewidth=5, foreground=INK), pe.Normal()]


def inked(ax, patch, lw=2.6, z=5):
    patch.set_edgecolor(INK)
    patch.set_linewidth(lw)
    patch.set_zorder(z)
    patch.set_joinstyle("round")
    ax.add_patch(patch)
    return patch


def gradient(ax, patch, cmap, extent, angle, z, lw=2.6):
    """patch filled with a linear gradient of cmap along angle (deg), inked outline."""
    ax.add_patch(patch)
    patch.set_facecolor("none")
    patch.set_edgecolor("none")
    x0, x1, y0, y1 = extent
    xx, yy = np.meshgrid(np.linspace(0, 1, 200), np.linspace(0, 1, 200))
    a = np.deg2rad(angle)
    g = xx * np.cos(a) + yy * np.sin(a)
    g = (g - g.min()) / np.ptp(g)
    im = ax.imshow(g, cmap=cmap, extent=extent, origin="lower", zorder=z, interpolation="bicubic", aspect="auto")
    im.set_clip_path(patch)
    ax.add_patch(Polygon(patch.get_xy(), closed=True, fc="none", ec=INK, lw=lw, zorder=z + 0.01, joinstyle="round"))


def limb(ax, pts, w, colour, z):
    """A thick inked limb along pts."""
    x, y = np.array(pts).T
    ax.plot(x, y, color=INK, lw=w + 5, solid_capstyle="round", solid_joinstyle="round", zorder=z)
    ax.plot(x, y, color=colour, lw=w, solid_capstyle="round", solid_joinstyle="round", zorder=z + 0.01)


def draw(ax, with_text=True):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    cx, cy, R = 5.0, (5.55 if with_text else 5.0), (4.1 if with_text else 4.85)

    # --- comic panel: yellow burst background with halftone dots, ink border ----------------------------------
    panel = Circle((cx, cy), R, fc="#ffe066", ec=INK, lw=4, zorder=0)
    ax.add_patch(panel)
    for k in range(24):                                   # sunburst rays
        a0 = 2 * np.pi * k / 24
        w = Wedge((cx + 0.6, cy + 0.9), 2 * R, np.degrees(a0), np.degrees(a0) + 7.5, fc="#ffd43b", ec="none",
                  zorder=0.1)
        ax.add_patch(w)
        w.set_clip_path(panel)
    gx, gy = np.meshgrid(np.arange(cx - R, cx + R, 0.22), np.arange(cy - R, cy + R, 0.22))
    gx[1::2] += 0.11
    d = np.hypot(gx - (cx + 0.6), gy - (cy + 0.9)) / R
    dots = ax.scatter(gx.ravel(), gy.ravel(), s=(np.clip(d.ravel() - 0.25, 0, None) * 9) ** 2,
                      c="#f08c00", alpha=0.55, lw=0, zorder=0.2)
    dots.set_clip_path(panel)

    # --- thruster trail (Gaia's micro-propulsion, comic style): smoke puffs and a flame, lower right --------------
    puffs = [(7.9, cy - 2.35, 0.55), (8.55, cy - 2.85, 0.7), (9.1, cy - 3.45, 0.85), (7.4, cy - 2.75, 0.4)]
    for x, y, r in puffs:
        c = inked(ax, Circle((x, y), r, fc="#adb5bd"), lw=2.2, z=1)
        c.set_clip_path(panel)
        h = Circle((x - 0.15 * r, y + 0.15 * r), 0.55 * r, fc="#dee2e6", ec="none", zorder=1.01)
        ax.add_patch(h)
        h.set_clip_path(panel)
    flame = Polygon([(6.95, cy - 1.55), (7.85, cy - 2.25), (7.05, cy - 1.95)], closed=True)
    inked(ax, flame, lw=2.0, z=1.5).set_facecolor("#ff6b00")
    ax.add_patch(Polygon([(7.0, cy - 1.65), (7.5, cy - 2.05), (7.05, cy - 1.88)], closed=True, fc="#ffd43b",
                         ec="none", zorder=1.6))
    for x0, y0, x1, y1 in ((1.5, cy - 0.3, 2.6, cy - 0.65), (1.3, cy - 1.0, 2.5, cy - 1.35),
                           (1.8, cy + 0.4, 2.7, cy + 0.1)):                     # speed lines
        ax.plot([x0, x1], [y0, y1], color=INK, lw=2.4, solid_capstyle="round", zorder=1.2)

    # --- Gaia as the glider: tilted sunshield disc (gold top, blue solar panels below), thermal-tent fin --------
    tilt = Affine2D().rotate_deg_around(5.0, cy - 1.6, 18) + ax.transData
    under = Ellipse((5.0, cy - 1.78), 5.6, 1.25, fc=PANEL)
    inked(ax, under, lw=3, z=3).set_transform(tilt)
    for k in range(-2, 3):                               # solar-panel lines on the underside rim
        ax.plot([5.0 + 0.9 * k, 5.0 + 0.95 * k], [cy - 2.38, cy - 2.2], color="#5c7cfa", lw=1.4, zorder=3.05,
                transform=tilt)
    top = Ellipse((5.0, cy - 1.6), 5.6, 1.25, fc=GOLD)
    inked(ax, top, lw=3, z=3.1).set_transform(tilt)
    for k in range(10):                                  # panel seams
        a = 2 * np.pi * k / 10
        ax.plot([5.0, 5.0 + 2.8 * np.cos(a)], [cy - 1.6, cy - 1.6 + 0.625 * np.sin(a)], color=GOLD_D, lw=1.2,
                zorder=3.15, transform=tilt)
    tent = Polygon([(3.95, cy - 1.45), (5.05, cy - 1.35), (4.85, cy - 0.3), (4.25, cy - 0.35)], closed=True)
    gradient(ax, tent, LinearSegmentedColormap.from_list("tent", ["#868e96", "#e9ecef", "#adb5bd"]),
             (3.9, 5.1, cy - 1.5, cy - 0.25), 0, z=3.3, lw=2.6)
    for t in (Polygon(tent.get_xy(), closed=True),):
        t.set_transform(tilt)
    ax.add_patch(Ellipse((4.55, cy - 0.33), 0.62, 0.2, fc="#f1f3f5", ec=INK, lw=2.2, zorder=3.4, transform=tilt))

    # --- the goblin, crouched on the wing, leaning into the turn ------------------------------------------------
    # back leg (bent), front leg (bent), boots
    limb(ax, [(5.55, cy - 0.05), (6.35, cy - 0.55), (6.15, cy - 1.15)], 13, PURPLE_D, z=4)
    limb(ax, [(5.15, cy - 0.1), (4.9, cy - 0.85), (5.55, cy - 1.25)], 13, PURPLE, z=4.4)
    for (bx, by, ang) in ((6.3, cy - 1.2, 15), (5.75, cy - 1.3, 5)):
        b = Ellipse((bx, by), 0.75, 0.36, angle=ang, fc="#2b1840")
        inked(ax, b, lw=2.4, z=4.6)
    # torso: flight suit in BP -> RP
    torso = Polygon([(4.75, cy + 0.0), (5.95, cy - 0.15), (6.05, cy + 1.25), (5.65, cy + 1.75), (4.75, cy + 1.6),
                     (4.5, cy + 0.9)], closed=True)
    gradient(ax, torso, BPRP, (4.4, 6.1, cy - 0.2, cy + 1.8), 15, z=5)
    ax.plot([4.95, 5.95], [cy + 0.25, cy + 0.15], color=INK, lw=4, zorder=5.2)                      # belt
    ax.add_patch(Polygon([(5.3, cy + 0.3), (5.52, cy + 0.28), (5.5, cy + 0.08), (5.28, cy + 0.1)], closed=True,
                         fc=GOLD, ec=INK, lw=1.8, zorder=5.3))
    ax.scatter([5.35], [cy + 1.25], marker="*", s=260, c="#ffd43b", edgecolors=INK, linewidths=1.6, zorder=5.4)
    # arms: left hand grips the fin top, right fist up holding a hot blue star
    limb(ax, [(4.85, cy + 1.45), (4.35, cy + 0.75), (4.55, cy - 0.15)], 11, BP, z=4.8)
    ax.add_patch(inked(ax, Circle((4.55, cy - 0.2), 0.24, fc=PURPLE_D), lw=2.2, z=4.9))
    limb(ax, [(5.85, cy + 1.6), (6.65, cy + 2.2), (6.9, cy + 3.0)], 11, RP, z=5.6)
    inked(ax, Circle((6.92, cy + 3.12), 0.27, fc=PURPLE_D), lw=2.2, z=5.7)
    st = (7.05, cy + 3.55)
    for k in range(16):                                   # glow spikes
        a = 2 * np.pi * k / 16
        r = 0.75 if k % 2 == 0 else 0.45
        ax.plot([st[0], st[0] + r * np.cos(a)], [st[1], st[1] + r * np.sin(a)], color="#74c0fc", lw=2.2,
                zorder=5.75)
    ax.scatter([st[0]], [st[1]], marker="*", s=900, c="#e7f5ff", edgecolors=INK, linewidths=2.2, zorder=5.8)
    # head
    hx, hy = 5.35, cy + 2.35
    for sgn, (tx, ty) in ((-1, (3.95, cy + 3.05)), (1, (6.7, cy + 2.85))):        # long pointy ears
        e = Polygon([(hx + sgn * 0.42, hy + 0.25), (tx, ty), (hx + sgn * 0.5, hy - 0.15)], closed=True, fc=SKIN)
        inked(ax, e, lw=2.4, z=6)
        ax.add_patch(Polygon([(hx + sgn * 0.48, hy + 0.15), (tx - sgn * 0.25, ty - 0.08),
                              (hx + sgn * 0.52, hy - 0.05)], closed=True, fc=SKIN_L, ec="none", zorder=6.05))
    head = Ellipse((hx, hy), 1.2, 1.25, angle=-8, fc=SKIN)
    inked(ax, head, lw=2.8, z=6.2)
    ax.add_patch(Ellipse((hx - 0.25, hy + 0.3), 0.35, 0.2, angle=-20, fc=SKIN_L, ec="none", zorder=6.25))  # shine
    # flight goggles pushed up on the forehead
    ax.plot([hx - 0.6, hx + 0.6], [hy + 0.42, hy + 0.36], color=INK, lw=5, zorder=6.3)
    for dx in (-0.24, 0.24):
        inked(ax, Circle((hx + dx, hy + 0.42), 0.19, fc="#99e9f2"), lw=2.2, z=6.35)
    # eyes: narrowed, mischievous, looking at the star
    for dx in (-0.25, 0.22):
        inked(ax, Ellipse((hx + dx, hy + 0.05), 0.3, 0.2, angle=-10, fc="white"), lw=2.0, z=6.4)
        ax.add_patch(Circle((hx + dx + 0.07, hy + 0.08), 0.065, fc=INK, zorder=6.45))
        ax.plot([hx + dx - 0.18, hx + dx + 0.16], [hy + 0.22, hy + 0.15 + 0.08 * np.sign(dx)], color=INK, lw=3,
                solid_capstyle="round", zorder=6.5)      # brows
    ax.add_patch(Polygon([(hx - 0.02, hy + 0.02), (hx + 0.12, hy - 0.22), (hx - 0.12, hy - 0.2)], closed=True,
                         fc=SKIN_D, ec=INK, lw=1.6, zorder=6.45))                                  # nose
    # big grin with teeth
    t = np.linspace(np.pi * 1.08, np.pi * 1.92, 40)
    mx, my = hx + 0.42 * np.cos(t), hy - 0.25 + 0.27 * np.sin(t)
    ax.add_patch(Polygon(np.c_[mx, my], closed=True, fc="#5c1f1f", ec=INK, lw=2.2, zorder=6.45))
    for f in np.linspace(0.18, 0.82, 5):
        i = int(f * (len(t) - 1))
        ax.add_patch(Polygon([(mx[i] - 0.05, hy - 0.27), (mx[i] + 0.05, hy - 0.27), (mx[i], hy - 0.36)],
                             closed=True, fc="white", ec=INK, lw=0.8, zorder=6.5))
    # comic "WHOOSH" lines around the head
    for a in (150, 170, 190):
        r0, r1 = 1.0, 1.3
        ax.plot([hx + r0 * np.cos(np.radians(a)), hx + r1 * np.cos(np.radians(a))],
                [hy + r0 * np.sin(np.radians(a)), hy + r1 * np.sin(np.radians(a))], color=INK, lw=2.2, zorder=6.6)

    if with_text:
        kw = dict(va="center", fontsize=44, fontweight="black", family="DejaVu Sans", style="italic",
                  path_effects=[pe.Stroke(linewidth=7, foreground=INK), pe.Normal()])
        a = ax.text(0, 0.78, "green", ha="left", color="#51cf66", **kw)
        b = ax.text(0, 0.78, "GOBLIN", ha="left", color="#b45be0", **kw)
        r = ax.figure.canvas.get_renderer()
        inv = ax.transData.inverted()
        wa = np.diff(inv.transform(a.get_window_extent(r))[:, 0])[0]
        wb = np.diff(inv.transform(b.get_window_extent(r))[:, 0])[0]
        a.set_x(5 - (wa + wb) / 2)
        b.set_x(5 - (wa + wb) / 2 + wa)


for name, txt in (("greengoblin_logo.png", True), ("greengoblin_icon.png", False)):
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_axes([0, 0, 1, 1])
    draw(ax, txt)
    fig.savefig(OUT / name, dpi=200, transparent=True)
    plt.close(fig)
    print("wrote", OUT / name)
