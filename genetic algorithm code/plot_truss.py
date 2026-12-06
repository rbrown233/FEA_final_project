"""Small shared drawing functions for optimized 2D and 3D trusses."""

import numpy as np
from matplotlib.lines import Line2D


def line_widths(areas):
    """Retain every member and scale thickness with its optimized area."""
    return .6 + 3.4*np.asarray(areas)/np.max(areas)


def draw_members(ax, coordinates, connectivity, areas, colors="gray", style="-"):
    widths = line_widths(areas)
    for e, (i, j) in enumerate(connectivity):
        color = colors if isinstance(colors, str) else colors[e]
        ax.plot(*coordinates[[i, j]].T, color=color, linestyle=style, linewidth=widths[e])


def draw_nodes(ax, coordinates, prescribed):
    colors = ["#228447" if any(value is not None for value in bc) else "#2463c5" for bc in prescribed]
    if coordinates.shape[1] == 3:
        ax.scatter(*coordinates.T, c=colors, s=12, depthshade=False)
    else:
        ax.scatter(*coordinates.T, c=colors, s=12, zorder=4)


def set_axes(ax, points, title):
    padding = np.maximum(.1*np.ptp(points, axis=0), .04*max(np.ptp(points, axis=0).max(), 1))
    low, high = points.min(axis=0)-padding, points.max(axis=0)+padding
    ax.set(title=title, xlabel="x (in)", ylabel="y (in)", xlim=(low[0], high[0]), ylim=(low[1], high[1]))
    ax.grid(alpha=.2)
    if points.shape[1] == 3:
        ax.set(zlabel="z (in)", zlim=(low[2], high[2]))
        ax.set_box_aspect(high-low, zoom=.85)
        ax.view_init(elev=20, azim=-60)
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.set_pane_color((1, 1, 1, 1))
    else:
        ax.set_aspect("equal", adjustable="box")


def draw_deformation(ax, coordinates, connectivity, areas, prescribed, displacements):
    span = max(float(np.ptp(coordinates, axis=0).max()), 1)
    maximum = float(np.linalg.norm(displacements, axis=1).max())
    scale = .08*span/maximum if maximum else 1
    moved = coordinates+scale*displacements
    draw_members(ax, coordinates, connectivity, areas, "gray", "--")
    draw_members(ax, moved, connectivity, areas, "red")
    draw_nodes(ax, moved, prescribed)
    ax.legend(handles=[Line2D([], [], color="gray", ls="--", label="Undeformed"),
                       Line2D([], [], color="red", label="Deformed")], fontsize=8)
    return moved, scale
