"""Verified Figure 1 ten-bar truss, Case 1; no import-time analyses.

Units: in, kip, ksi for FEM; weight in lb. Areas are in paper-member order.
Shapes: A/L/N/sigma (10,), coordinates (6,2), connectivity (10,2),
F/u/reactions (12,), free (8,), K (12,12), g (36,), J (36,10).
Constraint order: sigma+, sigma-, displacement+, displacement-.
J[j,e] = dg_j/dA_e; all objective gradients have shape (10,).

Residual convention: R_f = (K u - F)[free] = 0. With fixed zero support
translations, R_f = K_ff u_f - F_f. Adjoint columns are determined by
K_ff.T lambda_j = (dg_j/du_f).T, not chosen as tuning parameters.

Requires the supplied main.py renamed femsolver.py on the Python path.
The solver supplies ALL stiffness assembly, state solutions, and force
recovery. This module supplies responses and optimization derivatives.
Retain this module and the original sources; reattach them in a new chat.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import femsolver


def _readonly(value, dtype=float):
    array = np.array(value, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class TrussProblem:
    coordinates: np.ndarray
    connectivity: np.ndarray
    lengths: np.ndarray
    F: np.ndarray
    prescribed: tuple
    free: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    E: float
    density: float
    stress_limit: float
    displacement_limit: float
    W_ref: float


@dataclass(frozen=True)
class Evaluation:
    problem: TrussProblem
    A: np.ndarray
    W: float
    f: float
    u: np.ndarray
    reactions: np.ndarray
    N: np.ndarray
    sigma: np.ndarray
    g: np.ndarray
    K: np.ndarray


@dataclass(frozen=True)
class VerificationReport:
    feasible: bool
    equilibrium_ok: bool
    bc_ok: bool
    force_recovery_ok: bool
    balance_ok: bool
    passed: bool
    max_normalized_violation: float
    relative_equilibrium_residual: float
    relative_force_error: float
    relative_balance_error: float
    state: Evaluation


@dataclass(frozen=True)
class SensitivityReport:
    passed: bool
    relative_error: float
    adjoint: np.ndarray
    finite_difference: np.ndarray


def _areas(A, problem):
    A = np.asarray(A, dtype=float)
    if A.shape != (10,) or not np.all(np.isfinite(A)):
        raise ValueError("A must be a finite array of shape (10,).")
    if np.any(A < problem.lower) or np.any(A > problem.upper):
        raise ValueError("Areas must satisfy 0.1 <= A_e < infinity.")
    return A.copy()


def build_problem(A0=None, *, W_ref: Optional[float] = None) -> TrussProblem:
    """Build data without solving FEM; supply exactly one of A0 or W_ref.

    A0 defines the fixed reference weight, not a guessed starting design.
    W_ref must remain unchanged throughout a subsequent optimizer run.
    """
    if (A0 is None) == (W_ref is None):
        raise ValueError("Supply exactly one of A0 or W_ref.")
    xy = np.array([[720, 360], [720, 0], [360, 360],
                   [360, 0], [0, 360], [0, 0]], dtype=float)
    conn = np.array([[4, 2], [2, 0], [5, 3], [3, 1], [2, 3],
                     [0, 1], [4, 3], [5, 2], [2, 1], [3, 0]])
    lengths = np.array([femsolver.element_geometry(xy[i], xy[j])[0]
                        for i, j in conn])
    if A0 is not None:
        A0 = np.asarray(A0, dtype=float)
        if (A0.shape != (10,) or not np.all(np.isfinite(A0))
                or np.any(A0 < 0.1)):
            raise ValueError("A0 must have shape (10,) and finite areas >= 0.1.")
        W_ref = float(0.1 * lengths @ A0)
    W_ref = float(W_ref)
    if not np.isfinite(W_ref) or W_ref <= 0:
        raise ValueError("W_ref must be finite and positive (lb).")
    return TrussProblem(
        coordinates=_readonly(xy), connectivity=_readonly(conn, int),
        lengths=_readonly(lengths),
        F=_readonly([0, 0, 0, -100, 0, 0, 0, -100, 0, 0, 0, 0]),
        prescribed=((None, None),) * 4 + ((0.0, 0.0),) * 2,
        free=_readonly(np.arange(8), int), lower=_readonly(np.full(10, 0.1)),
        upper=_readonly(np.full(10, np.inf)), E=10000.0, density=0.1,
        stress_limit=25.0, displacement_limit=2.0, W_ref=W_ref,
    )


def weight(A, problem) -> float:
    """Physical weight (lb); no self-weight load is added to F."""
    return float(problem.density * problem.lengths @ _areas(A, problem))


def objective_gradient(problem, *, normalized=True) -> np.ndarray:
    """Return df/dA (default) or dW/dA, shape (10,)."""
    gradient = problem.density * problem.lengths
    return gradient / problem.W_ref if normalized else gradient.copy()


def normalized_constraints(sigma, u, problem) -> np.ndarray:
    """Signed inequalities g <= 0; area bounds are handled separately."""
    sigma, u = np.asarray(sigma), np.asarray(u)
    if sigma.shape != (10,) or u.shape != (12,):
        raise ValueError("Expected sigma (10,) and u (12,).")
    stress = sigma / problem.stress_limit
    displacement = u[problem.free] / problem.displacement_limit
    return np.concatenate((stress - 1, -stress - 1,
                           displacement - 1, -displacement - 1))


def evaluate(A, problem) -> Evaluation:
    """Call the existing FEM solver; return a read-only state snapshot."""
    A = _areas(A, problem)
    stiffnesses = problem.E * A / problem.lengths  # EA/L, kip/in
    K = femsolver.assemble_global_stiffness(
        problem.coordinates, problem.connectivity, stiffnesses)
    u, reactions, free = femsolver.solve_system(K, problem.F, problem.prescribed)
    if not np.array_equal(free, problem.free):
        raise RuntimeError("Solver free-DOF convention differs from this model.")
    N = femsolver.recover_internal_forces(
        problem.coordinates, problem.connectivity, stiffnesses, u)
    if K.shape != (12, 12) or u.shape != (12,) or N.shape != (10,):
        raise RuntimeError("Unexpected FEM output shapes.")
    if not all(np.all(np.isfinite(x)) for x in (K, u, reactions, N)):
        raise FloatingPointError("Nonfinite FEM response.")
    sigma = N / A
    W = weight(A, problem)
    return Evaluation(problem, _readonly(A), W, W / problem.W_ref,
                      _readonly(u), _readonly(reactions), _readonly(N),
                      _readonly(sigma),
                      _readonly(normalized_constraints(sigma, u, problem)),
                      _readonly(K))


def _response_operators(problem):
    """S[e,:] = d sigma_e/du at fixed A; dK[e,:,:] = dK/dA_e."""
    S, dK = np.zeros((10, 12)), np.zeros((10, 12, 12))
    for e, nodes in enumerate(problem.connectivity):
        x1, x2 = problem.coordinates[nodes]
        L, c, s = femsolver.element_geometry(x1, x2)
        dofs = femsolver.element_dofs(nodes)
        S[e, dofs] = problem.E / L * np.array([-c, -s, c, s])
        # Differentiate the solver's linear EA/L argument; reuse its matrix.
        dK[e][np.ix_(dofs, dofs)] = femsolver.element_stiffness(
            x1, x2, problem.E / L)
    return S, dK


def adjoint_jacobian(A, state, problem) -> np.ndarray:
    """Return J (36,10), evaluated at exactly the supplied FEM state.

    Explicit force dependence is dN_e/dA_e|u = E/L_e * b_e u_e.
    For sigma=N/A, d sigma_e/dA_e|u = (dN_e/dA_e)/A_e-N_e/A_e**2.
    These terms cancel analytically, but both are retained below. Fixed
    geometry/material/loads give no other explicit response dependence.
    """
    A = _areas(A, problem)
    if state.problem is not problem or not np.array_equal(A, state.A):
        raise ValueError("State must come from evaluate(A, this problem).")
    free = problem.free
    S, dK = _response_operators(problem)
    Hs = S[:, free] / problem.stress_limit
    Hd = np.eye(len(free)) / problem.displacement_limit
    H = np.vstack((Hs, -Hs, Hd, -Hd))  # dg/du_f: (36,8)
    partial_N = S @ state.u
    partial_sigma = partial_N / A - state.N / A**2
    explicit = np.zeros((36, 10))
    explicit[:10] = np.diag(partial_sigma / problem.stress_limit)
    explicit[10:20] = -explicit[:10]
    # Residual derivative includes all DOFs; supports are fixed at zero.
    Ra = np.column_stack([(dK[e] @ state.u)[free] for e in range(10)])
    Kff = state.K[np.ix_(free, free)]
    adjoints = np.linalg.solve(Kff.T, H.T)  # (8,36), unique if Kff nonsingular
    J = explicit - adjoints.T @ Ra
    if not np.all(np.isfinite(J)):
        raise FloatingPointError("Nonfinite adjoint Jacobian.")
    return J


def verify_design(A, problem, *, feasibility_tol=1e-6,
                  equilibrium_tol=1e-9, bc_tol=1e-12,
                  recovery_tol=1e-9) -> VerificationReport:
    """Fresh FEM, direct dimensional checks; does not certify convergence."""
    if min(feasibility_tol, equilibrium_tol, bc_tol, recovery_tol) < 0:
        raise ValueError("Verification tolerances must be nonnegative.")
    state = evaluate(A, problem)
    free, constrained = problem.free, np.arange(8, 12)
    residual = state.K @ state.u - problem.F
    force_scale = max(1.0, np.linalg.norm(problem.F, np.inf))
    equilibrium_error = float(np.linalg.norm(residual[free], np.inf) / force_scale)
    S, _ = _response_operators(problem)
    independent_N = state.A * (S @ state.u)
    force_error = float(np.max(np.abs(independent_N - state.N)) /
                        max(1.0, np.max(np.abs(state.N))))
    total = (problem.F + state.reactions).reshape(6, 2)
    xy = problem.coordinates
    moment = np.sum(xy[:, 0] * total[:, 1] - xy[:, 1] * total[:, 0])
    balance_error = float(max(np.max(np.abs(total.sum(axis=0))) / force_scale,
                              abs(moment) / (force_scale * 720.0)))
    violations = np.concatenate((np.abs(state.sigma) / problem.stress_limit - 1,
                                 np.abs(state.u[free]) / problem.displacement_limit - 1,
                                 (problem.lower - state.A) / problem.lower))
    violation = float(max(0.0, np.max(violations)))
    feasible = bool(violation <= feasibility_tol)
    equilibrium_ok = equilibrium_error <= equilibrium_tol
    bc_ok = bool(np.max(np.abs(state.u[constrained])) <= bc_tol)
    recovery_ok = force_error <= recovery_tol
    balance_ok = balance_error <= equilibrium_tol
    return VerificationReport(feasible, equilibrium_ok, bc_ok, recovery_ok,
                              balance_ok, all((feasible, equilibrium_ok, bc_ok,
                                              recovery_ok, balance_ok)),
                              violation, equilibrium_error, force_error,
                              balance_error, state)


def check_sensitivities(A, problem, *, relative_step=1e-5,
                        relative_tol=1e-4) -> SensitivityReport:
    """Optional FEM-based check; never called automatically.

    Central differences in the interior, second-order forward differences
    near the lower bound. Repeat with several steps to assess truncation
    and roundoff. This is a diagnostic, not an optimization routine.
    """
    if relative_step <= 0 or relative_tol < 0:
        raise ValueError("Step must be positive and tolerance nonnegative.")
    A = _areas(A, problem)
    state = evaluate(A, problem)
    J = adjoint_jacobian(A, state, problem)
    fd = np.zeros_like(J)
    for e in range(10):
        h = relative_step * max(1.0, A[e])
        p = np.zeros(10)
        p[e] = h
        gp = evaluate(A + p, problem).g
        if A[e] - h >= problem.lower[e]:
            fd[:, e] = (gp - evaluate(A - p, problem).g) / (2 * h)
        else:
            fd[:, e] = (-3 * state.g + 4 * gp -
                        evaluate(A + 2 * p, problem).g) / (2 * h)
    error = float(np.max(np.abs(J - fd) / np.maximum(1.0, np.abs(fd))))
    return SensitivityReport(error <= relative_tol, error,
                             _readonly(J), _readonly(fd))
