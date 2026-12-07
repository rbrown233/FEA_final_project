"""Benchmark load cases in kips; main.py selects the required cases.

The 10-bar cases are separate problems. Other benchmarks use all their cases.
Source: Kim and Byun (2020), Mathematics 8(7), 1087, Sections 3.1, 3.2 and 3.4.
https://www.mdpi.com/2227-7390/8/7/1087
"""

def ten_bar_loads(load_case):
    """Section 3.1 / Figure 2: P1 down at nodes 2,4; P2 up at nodes 1,3."""
    forces = [[0.0, 0.0] for node in range(6)]
    if load_case == 1:
        forces[1] = [0.0, -100.0]
        forces[3] = [0.0, -100.0]
    elif load_case == 2:
        forces[0] = [0.0, 50.0]
        forces[1] = [0.0, -150.0]
        forces[2] = [0.0, 50.0]
        forces[3] = [0.0, -150.0]
    else:
        raise ValueError("10-bar load case must be 1 or 2.")
    return forces


def twenty_five_bar_loads(load_case):
    """Section 3.2 / Figure 4: top nodes 1,2; middle nodes 3,6."""
    forces = [[0.0, 0.0, 0.0] for node in range(10)]
    if load_case == 1:
        forces[0] = [0.0, 20.0, -5.0]
        forces[1] = [0.0, -20.0, -5.0]
    elif load_case == 2:
        forces[0] = [1.0, 10.0, -5.0]
        forces[1] = [0.0, 10.0, -5.0]
        forces[2] = [0.5, 0.0, 0.0]
        forces[5] = [0.5, 0.0, 0.0]
    else:
        raise ValueError("25-bar load case must be 1 or 2.")
    return forces


def two_hundred_bar_loads(load_case):
    """Section 3.4 / Figure 8: horizontal, vertical, or their combination."""
    forces = [[0.0, 0.0] for node in range(77)]
    # Use the 2020 lists: they include Fx at node 34 and Fy at node 57,
    # which were omitted from the corresponding 2013 paper lists.
    horizontal_nodes = [1, 6, 15, 20, 29, 34, 43, 48, 57, 62, 71]
    vertical_nodes = [
        1, 2, 3, 4, 5,
        6, 8, 10, 12, 14,
        15, 16, 17, 18, 19,
        20, 22, 24, 26, 28,
        29, 30, 31, 32, 33,
        34, 36, 38, 40, 42,
        43, 44, 45, 46, 47,
        48, 50, 52, 54, 56,
        57, 58, 59, 60, 61,
        62, 64, 66, 68, 70,
        71, 72, 73, 74, 75,
    ]
    if load_case not in [1, 2, 3]:
        raise ValueError("200-bar load case must be 1, 2, or 3.")
    if load_case == 1 or load_case == 3:
        for paper_node in horizontal_nodes:
            forces[paper_node - 1][0] = 1.0
    if load_case == 2 or load_case == 3:
        for paper_node in vertical_nodes:
            forces[paper_node - 1][1] = -10.0
    return forces


def select_loads(truss_name, load_case):
    """Return lists directly, so future optimization can avoid file I/O."""
    if type(load_case) is not int:
        raise ValueError("LOAD_CASE must be an integer.")
    if truss_name in ["test_1", "test_2", "test_3", "test_4"]:
        if load_case != 1:
            raise ValueError("Verification cases have only load case 1.")
        forces = [[0.0, 0.0] for node in range(2 if truss_name in ["test_1", "test_2"] else 3)]
        if truss_name == "test_1":
            forces[1][0] = 10.0
        elif truss_name == "test_2":
            forces[1][0] = -10.0
        elif truss_name == "test_3":
            forces[2][1] = -16.0
        else:
            forces[2][0] = 10.0
        return forces
    if truss_name == "10-bar":
        return ten_bar_loads(load_case)
    if truss_name == "25-bar":
        return twenty_five_bar_loads(load_case)
    if truss_name == "200-bar":
        return two_hundred_bar_loads(load_case)
    raise ValueError("Unknown truss: choose test_1 through test_4, 10-bar, 25-bar, or 200-bar.")


def optimization_load_cases(truss_name, load_case):
    """Cases one area design must withstand; 10-bar variants stay separate."""
    select_loads(truss_name, load_case)  # Validate the selected case first.
    if truss_name == "10-bar" or truss_name in ["test_1", "test_2", "test_3", "test_4"]:
        cases = [load_case]
    elif truss_name == "25-bar":
        cases = [1, 2]
    else:  # 200-bar: horizontal, vertical and combined loading.
        cases = [1, 2, 3]
    return [(case, select_loads(truss_name, case)) for case in cases]


def create_inputs(truss_name, load_case):
    """Loading files for the selected optimization problem, in raw list form."""
    return {"load_cases.txt": [[case, forces] for case, forces in optimization_load_cases(truss_name, load_case)],
            "external_nodal_forces.txt": select_loads(truss_name, load_case)}


