"""Generate unloaded benchmark truss inputs for femsolver.py.

Selected by main.py. This module defines geometry and writes mechanical inputs.
Units: coordinates/lengths in inches, area in in^2, E in ksi, stiffness in
kip/in. Density is weight density in lb/in^3; it is retained for future weight
calculations and is not added as a self-weight load.

Source: ../Literature Review/1306.1454v1.pdf, Sections 3.1, 3.5, 3.6 and 3.6.1.
"""

import math
from pathlib import Path

def ten_bar():
    """Figure 1 (PDF page 6); material properties in Section 3.1."""
    coordinates = [
        [720.0, 360.0],  # Node 1
        [720.0,   0.0],  # Node 2
        [360.0, 360.0],  # Node 3
        [360.0,   0.0],  # Node 4
        [  0.0, 360.0],  # Node 5: fixed
        [  0.0,   0.0],  # Node 6: fixed
    ]
    # Paper node numbers; list order is paper member 1 through 10.
    connectivity = [
        [5, 3], [3, 1], [6, 4], [4, 2], [3, 4],
        [1, 2], [5, 4], [6, 3], [3, 2], [4, 1],
    ]
    youngs_modulus = 10000.0  # ksi
    density = 0.1             # lb/in^3
    fixed_nodes = [5, 6]       # Both translations fixed at each support.
    # Each of the ten members is an independent area (2020 Section 3.1).
    element_groups = [[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]]
    return {"coordinates": coordinates, "connectivity": connectivity,
            "youngs_modulus": youngs_modulus, "density": density,
            "fixed_nodes": fixed_nodes, "element_groups": element_groups}


def twenty_five_bar():
    """Figure 5 (PDF page 11); material properties in Section 3.5."""
    # Top nodes are 75 in apart. The middle square is 75 by 75 in; the
    # support square is 200 by 200 in. Each vertical interval is 100 in.
    coordinates = [
        [-37.5,   0.0, 200.0],  # Node 1
        [ 37.5,   0.0, 200.0],  # Node 2
        [-37.5,  37.5, 100.0],  # Node 3
        [ 37.5,  37.5, 100.0],  # Node 4
        [ 37.5, -37.5, 100.0],  # Node 5
        [-37.5, -37.5, 100.0],  # Node 6
        [-100.0, 100.0,  0.0],  # Node 7: fixed
        [ 100.0, 100.0,  0.0],  # Node 8: fixed
        [ 100.0,-100.0,  0.0],  # Node 9: fixed
        [-100.0,-100.0,  0.0],  # Node 10: fixed
    ]
    # Paper node numbers; list order is paper member 1 through 25.
    connectivity = [
        [1, 2], [1, 4], [2, 3], [1, 5], [2, 6],
        [2, 4], [2, 5], [1, 3], [1, 6], [3, 6],
        [4, 5], [3, 4], [5, 6], [3, 10], [6, 7],
        [4, 9], [5, 8], [4, 7], [3, 8], [5, 10],
        [6, 9], [6, 10], [3, 7], [4, 8], [5, 9],
    ]
    youngs_modulus = 10000.0
    density = 0.1
    fixed_nodes = [7, 8, 9, 10]  # All three translations fixed.
    # One-based paper member numbers, in Table 6 group order (2020).
    element_groups = [
        [1], [2, 3, 4, 5], [6, 7, 8, 9], [10, 11], [12, 13],
        [14, 15, 16, 17], [18, 19, 20, 21], [22, 23, 24, 25],
    ]
    return {"coordinates": coordinates, "connectivity": connectivity,
            "youngs_modulus": youngs_modulus, "density": density,
            "fixed_nodes": fixed_nodes, "element_groups": element_groups}


def seventy_two_bar():
    """Figure 7 (PDF page 12); material properties in Section 3.6."""
    # Five square levels, 120 by 120 in, spaced 60 in apart.
    # Node numbering follows Figure 7: base nodes 1-4, top nodes 17-20.
    square_corners = [[0.0, 0.0], [120.0, 0.0], [120.0, 120.0], [0.0, 120.0]]
    coordinates = []
    for height in [0.0, 60.0, 120.0, 180.0, 240.0]:
        for x, y in square_corners:
            coordinates.append([x, y, height])

    # Figure 7 numbers the 18 members of a typical story only.
    # These are its four columns, eight side diagonals, four upper-edge
    # members and two upper-plane diagonals, in the figure's local order.
    story_members = [
        [1, 5], [2, 6], [3, 7], [4, 8],
        [1, 6], [2, 5], [2, 7], [3, 6],
        [3, 8], [4, 7], [4, 5], [1, 8],
        [5, 6], [6, 7], [7, 8], [8, 5], [5, 7], [6, 8],
    ]
    # Extend that local order from the base upward, adding four to node
    # numbers per story. This is an explicit global numbering convention;
    # the paper does NOT supply a complete numbered 72-member map.
    # The groups below use the 2020 Section 3.3 ranges in this local order.
    connectivity = []
    for story in range(4):
        node_offset = 4 * story
        for first_node, second_node in story_members:
            connectivity.append([first_node + node_offset, second_node + node_offset])
    youngs_modulus = 10000.0
    density = 0.1
    fixed_nodes = [1, 2, 3, 4]  # All three translations fixed at the base.
    # Section 3.3 (2020): four groups per story, from the base upward.
    # Columns, side diagonals, upper edges, then upper-plane diagonals.
    element_groups = [
        [1, 2, 3, 4], [5, 6, 7, 8, 9, 10, 11, 12],
        [13, 14, 15, 16], [17, 18],
        [19, 20, 21, 22], [23, 24, 25, 26, 27, 28, 29, 30],
        [31, 32, 33, 34], [35, 36],
        [37, 38, 39, 40], [41, 42, 43, 44, 45, 46, 47, 48],
        [49, 50, 51, 52], [53, 54],
        [55, 56, 57, 58], [59, 60, 61, 62, 63, 64, 65, 66],
        [67, 68, 69, 70], [71, 72],
    ]
    return {"coordinates": coordinates, "connectivity": connectivity,
            "youngs_modulus": youngs_modulus, "density": density,
            "fixed_nodes": fixed_nodes, "element_groups": element_groups}


def two_hundred_bar():
    """Figure 8 (PDF page 12); material properties in Section 3.6.1."""
    # Eleven rows alternate between five nodes (240 in apart) and nine
    # nodes (120 in apart). Rows are 144 in apart. The last row is 360 in
    # above the supports. Number nodes left to right, from top to bottom.
    coordinates = []
    rows = []
    for row in range(11):
        if row % 2 == 0:
            number_of_nodes = 5
            spacing = 240.0
        else:
            number_of_nodes = 9
            spacing = 120.0
        row_nodes = []
        for column in range(number_of_nodes):
            coordinates.append([column * spacing, 1800.0 - 144.0 * row])
            row_nodes.append(len(coordinates))  # One-based paper node number.
        rows.append(row_nodes)
    coordinates.append([240.0, 0.0])  # Node 76: fixed
    coordinates.append([720.0, 0.0])  # Node 77: fixed

    # Figure 8 omits labels on many middle members. Repeat its labeled
    # top/bottom pattern: each two-row panel adds 38 members in order.
    connectivity = []
    for panel in range(5):
        top = rows[2 * panel]
        middle = rows[2 * panel + 1]
        bottom = rows[2 * panel + 2]

        # Four horizontal members along the top five-node row.
        for column in range(4):
            connectivity.append([top[column], top[column + 1]])

        # Thirteen members from the top row to the middle row:
        # one vertical per column and two diagonals per bay.
        for column in range(5):
            connectivity.append([top[column], middle[2 * column]])
            if column < 4:
                connectivity.append([top[column], middle[2 * column + 1]])
                connectivity.append([top[column + 1], middle[2 * column + 1]])

        # Eight horizontal members along the middle nine-node row.
        for column in range(8):
            connectivity.append([middle[column], middle[column + 1]])

        # Thirteen members from the middle row to the bottom row.
        for column in range(5):
            connectivity.append([middle[2 * column], bottom[column]])
            if column < 4:
                connectivity.append([middle[2 * column + 1], bottom[column]])
                connectivity.append([middle[2 * column + 1], bottom[column + 1]])

    # Members 191-194 are the last horizontal row; 195-200 reach supports.
    connectivity.extend([[71, 72], [72, 73], [73, 74], [74, 75]])
    connectivity.extend([[71, 76], [72, 76], [73, 76], [73, 77], [74, 77], [75, 77]])
    youngs_modulus = 30000.0
    density = 0.283
    fixed_nodes = [76, 77]  # Both translations fixed at each support.
    # Standard 29 groups: 2013 Table 12, corroborated by Awad (2021),
    # Table 16. The 2020 Table 11 line break ambiguously puts members
    # 112,113 beside group 17; the corroborating tables put them in group 16.
    element_groups = [
        [1, 2, 3, 4],
        [5, 8, 11, 14, 17],
        [19, 20, 21, 22, 23, 24],
        [18, 25, 56, 63, 94, 101, 132, 139, 170, 177],
        [26, 29, 32, 35, 38],
        [6, 7, 9, 10, 12, 13, 15, 16, 27, 28, 30, 31, 33, 34, 36, 37],
        [39, 40, 41, 42],
        [43, 46, 49, 52, 55],
        [57, 58, 59, 60, 61, 62],
        [64, 67, 70, 73, 76],
        [44, 45, 47, 48, 50, 51, 53, 54, 65, 66, 68, 69, 71, 72, 74, 75],
        [77, 78, 79, 80],
        [81, 84, 87, 90, 93],
        [95, 96, 97, 98, 99, 100],
        [102, 105, 108, 111, 114],
        [82, 83, 85, 86, 88, 89, 91, 92, 103, 104, 106, 107, 109, 110, 112, 113],
        [115, 116, 117, 118],
        [119, 122, 125, 128, 131],
        [133, 134, 135, 136, 137, 138],
        [140, 143, 146, 149, 152],
        [120, 121, 123, 124, 126, 127, 129, 130, 141, 142, 144, 145, 147, 148, 150, 151],
        [153, 154, 155, 156],
        [157, 160, 163, 166, 169],
        [171, 172, 173, 174, 175, 176],
        [178, 181, 184, 187, 190],
        [158, 159, 161, 162, 164, 165, 167, 168, 179, 180, 182, 183, 185, 186, 188, 189],
        [191, 192, 193, 194],
        [195, 197, 198, 200],
        [196, 199],
    ]
    return {"coordinates": coordinates, "connectivity": connectivity,
            "youngs_modulus": youngs_modulus, "density": density,
            "fixed_nodes": fixed_nodes, "element_groups": element_groups}


def select_truss(name):
    if name == "10-bar":
        return ten_bar()
    if name == "25-bar":
        return twenty_five_bar()
    if name == "72-bar":
        return seventy_two_bar()
    if name == "200-bar":
        return two_hundred_bar()
    raise ValueError('TRUSS must be "10-bar", "25-bar", "72-bar", or "200-bar".')


def validate_grouping_matrix(matrix, number_of_elements, number_of_groups):
    """Check the binary element-to-independent-area map A = G @ x."""
    expected_groups = {10: 10, 25: 8, 72: 16, 200: 29}
    if expected_groups.get(number_of_elements) != number_of_groups:
        raise ValueError("The benchmark has an incorrect number of independent area groups.")
    if len(matrix) != number_of_elements or any(len(row) != number_of_groups for row in matrix):
        raise ValueError("Grouping matrix dimensions must be elements x independent areas.")
    for row in matrix:
        if any(value not in [0, 1] for value in row) or sum(row) != 1:
            raise ValueError("Each grouping row must contain exactly one 1 and otherwise 0s.")
    for group in range(number_of_groups):
        if not any(row[group] == 1 for row in matrix):
            raise ValueError("Every independent area group must contain at least one element.")


def create_grouping_matrix(truss):
    """Convert explicit one-based member groups to zero-based matrix rows."""
    number_of_elements = len(truss["connectivity"])
    groups = truss["element_groups"]
    matrix = [[0] * len(groups) for element in range(number_of_elements)]
    assigned = [False] * number_of_elements
    for group_index, elements in enumerate(groups):
        if not elements:
            raise ValueError("An area group is empty.")
        for paper_element in elements:
            if type(paper_element) is not int or not 1 <= paper_element <= number_of_elements:
                raise ValueError("An area group references an invalid member number.")
            element = paper_element - 1
            if assigned[element]:
                raise ValueError("A member is assigned to more than one area group.")
            matrix[element][group_index] = 1
            assigned[element] = True
    if not all(assigned):
        raise ValueError("Some members are missing from the area groups.")
    validate_grouping_matrix(matrix, number_of_elements, len(groups))
    return matrix


def create_inputs(truss):
    """Geometry and grouping only; areas/stiffnesses are written after optimization."""
    coordinates = truss["coordinates"]
    dimensions = len(coordinates[0])
    connectivity = [[i-1, j-1] for i, j in truss["connectivity"]]
    for i, j in connectivity:
        if not (0 <= i < len(coordinates) and 0 <= j < len(coordinates)):
            raise ValueError("A member references an invalid node.")
        if math.dist(coordinates[i], coordinates[j]) == 0:
            raise ValueError("A member has zero length.")
    boundary_conditions = []
    for node in range(1, len(coordinates)+1):
        boundary_conditions.append([0.0]*dimensions if node in truss["fixed_nodes"] else [None]*dimensions)
    return {"nodal_coordinates.txt": coordinates, "connectivity_array.txt": connectivity,
            "displacement_BCs.txt": boundary_conditions,
            "grouping_matrix.txt": create_grouping_matrix(truss)}


def write_inputs(inputs, directory):
    """Write raw Python lists, matching femsolver.py's literal_eval reader."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in inputs:
        if (directory / name).is_dir():
            raise ValueError(f"Expected a file, found a directory: {name}")
    for name, values in inputs.items():
        (directory / name).write_text(repr(values) + "\n", encoding="utf-8")


