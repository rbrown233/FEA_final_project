"""Save convergence and verified utilization figures; share basic drawing helpers."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import configure_truss
import genetic_algorithm


def line_widths(areas):
    return 1.2 + 4.8*np.asarray(areas)/np.max(areas)


def draw_members(ax, coordinates, connectivity, areas, colors="gray"):
    for e, ((i, j), width) in enumerate(zip(connectivity, line_widths(areas))):
        color = colors if isinstance(colors, str) else colors[e]
        ax.plot(*coordinates[[i, j]].T, color=color, linewidth=width)


def draw_nodes(ax, coordinates, prescribed):
    colors = ["#228447" if any(value is not None for value in bc) else "#2463c5" for bc in prescribed]
    if coordinates.shape[1] == 3:
        ax.scatter(*coordinates.T, c=colors, s=12, depthshade=False)
    else:
        ax.scatter(*coordinates.T, c=colors, s=12, zorder=4)


def label_nodes(ax, coordinates, prescribed, font_size=12, only_prescribed=False):
    """Show node numbers and the actual prescribed components; None stays free."""
    span = float(np.ptp(coordinates, axis=0).max())
    for number, (position, bc) in enumerate(zip(coordinates, prescribed), 1):
        components = [(f"u{axis}", value) for axis, value in zip("xyz", bc) if value is not None]
        if only_prescribed and not components:
            continue
        label = f"N{number}"
        if components:
            if all(value == components[0][1] for component, value in components):
                text = "=".join(component for component, value in components)+f"={components[0][1]:g}"
            else:
                text = ", ".join(f"{component}={value:g}" for component, value in components)
            label += f"\n{text} in"
        if coordinates.shape[1] == 2:
            ax.annotate(label, position, xytext=(5, 5), textcoords="offset points",
                        fontsize=font_size, color="#222222", zorder=8,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=.3))
        else:
            offset = np.array([.012, .012, .018])*span
            alignment = "right" if components and position[0] > coordinates[:, 0].mean() else "left"
            ax.text(*(position+offset), label, fontsize=font_size, color="#222222", zorder=20,
                    ha=alignment,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=.3))


def set_axes(ax, points):
    padding = np.maximum(.06*np.ptp(points, axis=0), .025*max(np.ptp(points, axis=0).max(), 1))
    low, high = points.min(axis=0)-padding, points.max(axis=0)+padding
    ax.set(xlabel="x (in)", ylabel="y (in)", xlim=(low[0], high[0]), ylim=(low[1], high[1]))
    ax.grid(alpha=.2)
    ax.tick_params(labelsize=11)
    if points.shape[1] == 3:
        ax.set(zlabel="z (in)", zlim=(low[2], high[2]))
        ax.set_box_aspect(high-low, zoom=1.0)
        ax.view_init(elev=20, azim=-60)
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.set_pane_color((1, 1, 1, 1))
    else:
        ax.set_aspect("equal", adjustable="box")


def plot_convergence(data, history, termination_reason=None):
    values = np.asarray(history, dtype=float)  # None becomes NaN; missing feasible weights stay empty.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained", facecolor="white")
    labels = ["Minimum scalar fitness (lb)", "Best feasible weight (lb)",
              "Mean total normalized violation", "Feasible population (%)"]
    colors = ["#2463c5", "#228447", "#e57220", "#77518a"]
    columns = [1, 2, 5, 4]
    for ax, label, color, column in zip(axes.ravel(), labels, colors, columns):
        ax.plot(values[:, 0], values[:, column], linewidth=2, color=color, alpha=.5)
        # Six-spoke asterisks stay opaque above the translucent connecting line.
        ax.plot(values[:, 0], values[:, column], linestyle="none", marker=(6, 2, 0),
                markersize=5, markeredgewidth=.8, color=color)
        ax.set(xlabel="Generation", ylabel=label)
        ax.tick_params(labelsize=11)
        ax.grid(alpha=.2)
    weight_ax = axes[0, 1]
    stop_label = "Stagnation (tolerance)" if termination_reason == "Stagnation" else termination_reason
    analytical = configure_truss.analytical_weight(data.get("truss"))
    if analytical is not None:
        weight_ax.axhline(analytical, color="#77518a", ls="--", lw=1.2,
                          label="Analytical optimum")
        weight_ax.legend(fontsize=9)
    feasible = np.flatnonzero(np.isfinite(values[:, 2]))
    if feasible.size:
        last = feasible[-1]
        generation, weight = values[last, 0], values[last, 2]
        weight_ax.plot(generation, weight, linestyle="none", marker=(6, 2, 0),
                       markersize=8, markeredgewidth=1.4, color="red", zorder=5)
        label = f"{weight:,.2f} lb\nGeneration {int(generation)}"
        if stop_label is not None:
            label += f"\nStopped: {stop_label}"
        weight_ax.annotate(label,
                           xy=(generation, weight), xytext=(-12, 18), textcoords="offset points",
                           ha="right", va="bottom", fontsize=10, color="red", zorder=6,
                           bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=2),
                           arrowprops=dict(arrowstyle="-", color="red", lw=.8))
    else:
        label = "No feasible design found"
        if stop_label is not None:
            label += f"\nStopped: {stop_label}"
        weight_ax.text(.5, .5, label, transform=weight_ax.transAxes,
                       ha="center", va="center")
    violation_ax = axes[1, 0]
    violation_ax.set_yscale("symlog", linthresh=1e-6)
    violation_ax.set_ylim(bottom=-.5e-6)
    axes[1, 1].set_ylim(0, 100)
    return fig


def stress_utilization(stresses, data):
    return np.where(stresses >= 0, stresses/data["tensile_allowable"], -stresses/data["compressive_allowable"])


def plot_structure(data, final):
    xy, connectivity, areas = data["coordinates"], data["connectivity"], final["areas"]
    stress = np.max([stress_utilization(response["stresses"], data) for response in final["responses"]], axis=0)
    displacement = genetic_algorithm.displacement_utilization(data, final)
    has_displacement = np.any(~np.isnan(displacement))
    size = (14, 7) if xy.shape[1] == 3 else (14, 5) if has_displacement else (8, 13)
    if data["truss"] in ["test_1", "test_2", "test_3", "test_4"]:
        size = (14, 5) if has_displacement else (10, 3) if len(connectivity) == 1 else (8, 7)
    fig = plt.figure(figsize=size, layout="constrained", facecolor="white")
    fig.get_layout_engine().set(wspace=.10, w_pad=.15, h_pad=.15)
    projection = "3d" if xy.shape[1] == 3 else None
    ax = fig.add_subplot(1, 2 if has_displacement else 1, 1, projection=projection)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_over("#ff2020")
    cmap.set_bad("#a6abb0")
    norm = Normalize(0, 1, clip=False)
    draw_members(ax, xy, connectivity, areas, cmap(norm(stress)))
    draw_nodes(ax, xy, data["prescribed"])
    set_axes(ax, xy)
    label_nodes(ax, xy, data["prescribed"], 8, only_prescribed=True)
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.65, pad=.05, extend="max")
    colorbar.set_label("Stress utilization")
    if has_displacement:
        node_ax = fig.add_subplot(1, 2, 2, projection=projection)
        for i, j in connectivity:
            node_ax.plot(*xy[[i, j]].T, color="#999999", linewidth=1.3, zorder=1)
        options = {"depthshade": False} if projection else {"zorder": 4}
        node_ax.scatter(*xy.T, c=cmap(norm(displacement)), s=48, **options)
        set_axes(node_ax, xy)
        label_nodes(node_ax, xy, data["prescribed"], 8, only_prescribed=True)
        colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=node_ax,
                               shrink=.65, pad=.05, extend="max")
        colorbar.set_label("Displacement utilization")
    handles = [Line2D([], [], marker="o", ls="none", color="#2463c5", label="Free nodes"),
               Line2D([], [], marker="o", ls="none", color="#228447", label="Constrained nodes")]
    for area in [areas.max()/4, areas.max()]:
        width = line_widths(np.array([area, areas.max()]))[0]
        handles.append(Line2D([], [], lw=width, color="gray", label=f"{area:.3g} in²"))
    if has_displacement and np.any(np.isnan(displacement)):
        handles.append(Line2D([], [], marker="o", ls="none", color="#a6abb0", label="No displacement limit"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    return fig


def plot_results(data, result, final, directory):
    figures = [(plot_convergence(data, result["history"], result["termination_reason"]), "optimization_convergence.png")]
    if final is not None and final["feasible"]:
        figures.append((plot_structure(data, final), "optimized_truss.png"))
    else:
        print("No feasible design: saved convergence only; no optimized structural plot.")
    try:
        for figure, filename in figures:
            figure.savefig(directory/f"{data['benchmark']}_{filename}", dpi=300, facecolor="white")
    finally:
        for figure, filename in figures:
            plt.close(figure)
