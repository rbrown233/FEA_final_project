"""Three optimization figures, called automatically by main.py."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import plot_truss


def published_reference(data):
    # Kim & Byun (2020), Tables 2 and 3, feasible CNNT-PSO reanalysis.
    # Other model variants have no verified reference configured here.
    if data["truss"] == "10-bar":
        return {1: 5060.8540, 2: 4676.9239}[data["selected_case"]]
    return None


def moving_average(values, window=10):
    averages = np.full(len(values), np.nan)
    for i in range(len(values)):
        sample = np.asarray(values[max(0, i-window+1):i+1], dtype=float)
        finite = sample[np.isfinite(sample)]
        if finite.size:
            averages[i] = np.mean(finite)
    return averages


def average_curves(ax, generations, values, color, label):
    ax.plot(generations, values, color=color, lw=.8, alpha=.3, label=label+" (raw)")
    ax.plot(generations, moving_average(values), color=color, lw=2, label=label+" (10-gen mean)")


def plot_convergence(data, history):
    values = np.asarray(history, dtype=float)
    generation = values[:, 0]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    fig.suptitle(f"{data['truss']} - optimization convergence")
    ax = axes[0, 0]
    ax.plot(generation, values[:, 1], color="#2463c5", label="Minimum fitness")
    average_curves(ax, generation, values[:, 2], "#e57220", "Average fitness")
    ax.set(title="Scalar fitness", ylabel="Fitness (lb)")
    ax = axes[0, 1]
    ax.plot(generation, values[:, 3], color="#228447", label="Best feasible weight")
    if not np.any(np.isfinite(values[:, 3])):
        ax.text(.5, .5, "No feasible design found", transform=ax.transAxes, ha="center", va="center")
    reference = published_reference(data)
    if reference is not None:
        ax.axhline(reference, color="#77518a", ls="--", label=f"Published feasible: {reference:.3f} lb")
    ax.set(title="Best feasible structural weight", ylabel="Weight (lb)")
    ax = axes[1, 0]
    average_curves(ax, generation, values[:, 4], "#e57220", "Average violation")
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set_ylim(bottom=-.5e-6)
    ax.set(title="Constraint violation", ylabel="Total normalized violation")
    ax = axes[1, 1]
    average_curves(ax, generation, values[:, 5], "#228447", "Feasible individuals")
    ax.set(title="Population feasibility", ylabel="Feasible population (%)", ylim=(0, 100))
    for ax in axes.ravel():
        ax.set_xlabel("Generation")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    return fig


def stress_utilization(stresses, data):
    return np.where(stresses >= 0, stresses/data["tensile_allowable"], -stresses/data["compressive_allowable"])


def plot_structure(data, final):
    xy, connectivity, areas = data["coordinates"], data["connectivity"], final["areas"]
    utilization = np.max([stress_utilization(response["stresses"], data) for response in final["responses"]], axis=0)
    selected = data["case_numbers"].index(data["selected_case"])
    displacement = final["responses"][selected]["displacements"]
    fig = plt.figure(figsize=(15, 8), layout="constrained")
    fig.get_layout_engine().set(wspace=.10, w_pad=.15, h_pad=.15)
    projection = "3d" if xy.shape[1] == 3 else None
    ax = fig.add_subplot(1, 2, 1, projection=projection)
    deformed_ax = fig.add_subplot(1, 2, 2, projection=projection)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_over("#ff2020")
    norm = Normalize(0, 1, clip=False)
    plot_truss.draw_members(ax, xy, connectivity, areas, cmap(norm(utilization)))
    plot_truss.draw_nodes(ax, xy, data["prescribed"])
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.65, pad=.05, extend="max")
    colorbar.set_label("Stress utilization (1 = allowable; red > 1)")
    moved, scale = plot_truss.draw_deformation(deformed_ax, xy, connectivity, areas, data["prescribed"], displacement)
    points = np.vstack((xy, moved))
    plot_truss.set_axes(ax, points, "Optimized stress utilization - envelope of all cases")
    plot_truss.set_axes(deformed_ax, points, f"Optimized deformation - case {data['selected_case']}, {scale:.4g}x")
    fig.suptitle(f"{data['truss']} - verified optimized design, {final['weight']:.3f} lb")
    handles = [Line2D([], [], marker="o", ls="none", color="#2463c5", label="Unconstrained node"),
               Line2D([], [], marker="o", ls="none", color="#228447", label="Prescribed displacement node")]
    for area in [areas.max()/4, areas.max()]:
        width = .6+3.4*area/areas.max()
        handles.append(Line2D([], [], lw=width, color="gray", label=f"Area {area:.3g} in²"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    return fig


def plot_areas(data, chromosome):
    groups = np.arange(1, len(chromosome)+1)
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    ax.bar(groups, chromosome, color="#e57220", label="Optimized independent areas")
    ax.scatter(groups, data["lower"], color="#77518a", marker="_", s=160, label="Minimum allowable area", zorder=4)
    ax.set(title=f"{data['truss']} - optimized cross-sectional areas", xlabel="Independent area variable / group",
           ylabel="Area (in²)", xticks=groups)
    ax.grid(axis="y", alpha=.2)
    ax.legend()
    return fig


def plot_results(data, result, final, directory, show):
    figures = [(plot_convergence(data, result["history"]), "optimization_convergence.png")]
    if final is not None and final["feasible"]:
        figures += [(plot_structure(data, final), "optimized_truss.png"),
                    (plot_areas(data, result["best"][0]), "optimized_areas.png")]
    else:
        print("No feasible design: saved convergence only; no optimized structural plots.")
    try:
        for figure, filename in figures:
            figure.savefig(directory/filename, dpi=220)
        if show and plt.get_backend().lower() != "agg":
            plt.show()
    finally:
        for figure, filename in figures:
            plt.close(figure)
