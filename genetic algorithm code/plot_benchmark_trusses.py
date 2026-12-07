"""Save benchmark report diagrams without running FEM or changing input/output files.

Run: python plot_benchmark_trusses.py
Numbering follows configure_truss.py; member numbers are at geometric midpoints.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import configure_truss
import configure_loads
from plot_optimization_results import draw_nodes, label_nodes, set_axes

OUTPUT_DIR = Path(__file__).resolve().parent / "benchmark_figures"
FORCE_COLORS = ["#ff2020", "#00a6e8", "#9400ff", "#ff8c00", "#ed0090", "#00a66a", "#3255ff"]


def benchmark_data(name):
    """Read existing definitions in memory; create_inputs does not write files."""
    inputs = configure_truss.create_inputs(configure_truss.select_truss(name))
    coordinates = np.asarray(inputs["nodal_coordinates.txt"], dtype=float)
    connectivity = np.asarray(inputs["connectivity_array.txt"], dtype=int)
    cases = configure_loads.optimization_load_cases(name, 1)
    if name == "10-bar":
        # Both separate optimization variants need loading diagrams in the report.
        cases += configure_loads.optimization_load_cases(name, 2)
    cases = [(case, np.asarray(forces, dtype=float)) for case, forces in cases]
    magnitudes = sorted({abs(float(value)) for case, forces in cases for value in forces.ravel() if value != 0})
    colors = {value: FORCE_COLORS[i] for i, value in enumerate(magnitudes)}
    span = float(np.ptp(coordinates, axis=0).max())
    shortest_member = min(np.linalg.norm(coordinates[j]-coordinates[i]) for i, j in connectivity)
    arrow_length = min(.20*span, .90*shortest_member)
    return {"name": name, "coordinates": coordinates, "connectivity": connectivity,
            "prescribed": inputs["displacement_BCs.txt"], "cases": cases,
            "force_colors": colors, "largest_force": max(magnitudes, default=1),
            "arrow_length": arrow_length}


def force_segments(data, forces):
    """One arrow per nonzero component, with one common scale for all cases."""
    segments = []
    for position, force in zip(data["coordinates"], forces):
        for direction, value in enumerate(force):
            if value == 0:
                continue
            magnitude = abs(float(value))
            length = data["arrow_length"]*max(.60, magnitude/data["largest_force"])
            vector = np.zeros(len(position))
            vector[direction] = np.sign(value)*length
            segments.append((position, vector, data["force_colors"][magnitude]))
    return segments


def label_elements(ax, coordinates, connectivity, font_size):
    midpoints = [tuple((coordinates[i]+coordinates[j])/2) for i, j in connectivity]
    for number, (i, j) in enumerate(connectivity, 1):
        direction = coordinates[j]-coordinates[i]
        position = midpoints[number-1]
        alignment = "center"
        if midpoints.count(position) > 1:
            # Crossing members share an anchor; let their labels extend in
            # opposite directions along their own members instead of hiding one.
            alignment = "right" if midpoints.index(position) == number-1 else "left"
        if coordinates.shape[1] == 3:
            options = {"zdir": direction}
        else:
            angle = np.degrees(np.arctan2(direction[1], direction[0]))
            options = {"rotation": (angle+90) % 180-90, "rotation_mode": "anchor"}
        ax.text(*position, f"E{number}", fontsize=font_size, color="#77518a",
                ha=alignment, va="center", zorder=7,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.95, pad=.4), **options)


def make_figure(data, case=None):
    coordinates, connectivity = data["coordinates"], data["connectivity"]
    ne = len(connectivity)
    size = (13, 20) if ne == 200 else (12, 10) if ne == 25 else (12, 7)
    if data["name"] in ["test_1", "test_2", "test_3", "test_4"]:
        size = (10, 3) if ne == 1 else (9, 7)
    fig = plt.figure(figsize=size, facecolor="white")
    ax = fig.add_subplot(111, projection="3d" if coordinates.shape[1] == 3 else None)
    ax.set_facecolor("white")
    if ne == 25:
        fig.subplots_adjust(left=.03, right=.98, bottom=.05, top=.995)
    else:
        fig.subplots_adjust(left=.07, right=.98, bottom=.05 if ne == 200 else .16, top=.995)
    for i, j in connectivity:
        ax.plot(*coordinates[[i, j]].T, color="#626b73", linewidth=1.8, zorder=1)
    draw_nodes(ax, coordinates, data["prescribed"])
    # All loading figures share limits that include every case's arrow tips.
    points = [coordinates]
    if case is not None:
        for number, forces in data["cases"]:
            points += [np.array([position+vector for position, vector, color in force_segments(data, forces)])]
    set_axes(ax, np.vstack(points))
    if ne == 25:
        ax.view_init(elev=20, azim=-50)  # Separate projected midpoint labels; identical for every case.
    ax.grid(False)
    label_nodes(ax, coordinates, data["prescribed"], 13 if ne >= 100 else 12)
    handles = [Line2D([], [], marker="o", ls="none", color="#2463c5", label="Free nodes"),
               Line2D([], [], marker="o", ls="none", color="#228447", label="Constrained nodes")]
    if case is None:
        label_elements(ax, coordinates, connectivity, 11 if ne >= 100 else 10)
    else:
        forces = dict(data["cases"])[case]
        for position, vector, color in force_segments(data, forces):
            if coordinates.shape[1] == 2:
                ax.annotate("", xy=position+vector, xytext=position, zorder=5,
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=2.8,
                                            mutation_scale=21, shrinkA=2, shrinkB=0))
            else:
                ax.quiver(*position, *vector, color=color, linewidth=2.8,
                          arrow_length_ratio=.35, pivot="tail", normalize=False)
        magnitudes = sorted({abs(float(value)) for value in forces.ravel() if value != 0})
        handles += [Line2D([], [], color=data["force_colors"][value], lw=2.8, marker=">",
                           label=f"{value:g} kip") for value in magnitudes]
    if ne == 25:
        ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(.91, .70),
                  ncol=1, fontsize=11, frameon=False)
    elif ne == 200:
        # The negative-y margin is empty: place the legend between the
        # support nodes at y=0 and the x-axis at the bottom of the axes.
        ax.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .027),
                  ncol=min(4, len(handles)), fontsize=11, frameon=False)
    else:
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .02),
                   ncol=min(4, len(handles)), fontsize=11, frameon=False)
    return fig


def main(directory=OUTPUT_DIR):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in ["10-bar", "25-bar", "200-bar", "test_1", "test_2", "test_3", "test_4"]:
        data = benchmark_data(name)
        for case in [None]+[number for number, forces in data["cases"]]:
            stem = name.replace("-", "_") + ("_geometry" if case is None else f"_load_case_{case}")
            figure = make_figure(data, case)
            try:
                figure.savefig(directory/f"{stem}.png", dpi=300, facecolor="white", bbox_inches="tight")
            finally:
                plt.close(figure)
            count += 1
            print(f"Saved {stem}.png")
    print(f"Generated {count} diagrams in {directory}.")


if __name__ == "__main__":
    main()
