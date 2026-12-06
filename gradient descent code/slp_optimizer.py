"""Elastic successive linear programming for the Stage 2 truss module.

No import-time analyses. SciPy linprog/HiGHS solves LPs, never SLSQP.
A/p (10,), g/slacks (36,), J (36,10), J[j,e]=dg_j/dA_e.
The scalar penalty mu is NOT a FEM adjoint or an LP multiplier.
Defaults are implementation choices, not universal penalty prescriptions.
SciPy inequality marginals are negated to obtain nonnegative multipliers.
Retain this file with truss_problem.py, femsolver.py, and original sources.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
import truss_problem as tp


@dataclass(frozen=True)
class Options:
    max_iterations: int = 500             # Includes rejected attempts.
    initial_move: float = 0.2
    min_move: float = 1e-8
    max_move: float = 0.5
    acceptance_ratio: float = 0.1
    expansion_ratio: float = 0.75
    penalty_initial: float = 1.0          # Dimensionless, configurable.
    penalty_max: float = 1e12
    steering_fraction: float = 0.8
    steering_updates: int = 40
    feasibility_tol: float = 1e-6
    kkt_tol: float = 1e-5
    weight_tol: float = 1e-6
    design_tol: float = 1e-5
    small_steps_required: int = 3
    prediction_tol: float = 1e-12
    lp_tol: float = 1e-9
    check_gradients: bool = True


@dataclass
class OptimizationResult:
    A: np.ndarray
    state: object
    status: str
    message: str
    success: bool
    iterations: int
    accepted_steps: int
    penalty: float
    history: list
    verification: object = None
    convergence: object = None


def merit(f, g, penalty):
    return float(f + penalty * np.maximum(g, 0.0).sum())


def _lp(c, matrix, rhs, bounds, options):
    result = linprog(c, A_ub=matrix, b_ub=rhs, bounds=bounds,
                     method="highs", options={
                         "primal_feasibility_tolerance": options.lp_tol,
                         "dual_feasibility_tolerance": options.lp_tol})
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"LP status {result.status}: {result.message}")
    return result


def linearized_step(A, evaluation, J, move, penalty, problem, options,
                    *, restoration=False):
    """min grad_f.p + mu*sum(s); g+Jp<=s, s>=0, bounds and moves.

    Solve in q=p/scale, scale=max(A,1 in²), to improve LP scaling.
    Restoration omits the objective gradient and minimizes sum(s).
    """
    n, m = len(A), len(evaluation.g)
    scale = np.maximum(A, 1.0)
    lo = np.maximum(-move, (problem.lower - A) / scale)
    hi = np.minimum(move, (problem.upper - A) / scale)
    bounds = list(zip(lo, hi)) + [(0.0, None)] * m
    matrix = np.hstack((J * scale, -np.eye(m)))
    grad = np.zeros(n) if restoration else tp.objective_gradient(problem)
    c = np.r_[grad * scale, np.full(m, 1.0 if restoration else penalty)]
    result = _lp(c, matrix, -evaluation.g, bounds, options)
    # Clip only possible LP roundoff, then recompute model responses.
    candidate = np.clip(A + scale * result.x[:n], problem.lower, problem.upper)
    p = candidate - A
    slacks = result.x[n:]
    if (np.max(evaluation.g + J @ p - slacks) > 10 * options.lp_tol
            or np.max(np.abs(p) / scale) > move + 10 * options.lp_tol):
        raise RuntimeError("LP solution failed explicit primal checks.")
    model_violation = float(np.maximum(evaluation.g + J @ p, 0).sum())
    predicted = float(-tp.objective_gradient(problem) @ p + penalty *
                      (np.maximum(evaluation.g, 0).sum() - model_violation))
    return dict(p=p, slacks=slacks, predicted=predicted,
                violation=model_violation,
                multipliers=np.maximum(0.0, -result.ineqlin.marginals))


def _steered_step(A, state, J, move, mu, problem, options):
    restoration = linearized_step(A, state, J, move, mu, problem, options,
                                 restoration=True)
    violation = float(np.maximum(state.g, 0).sum())
    best = max(0.0, violation - restoration['violation'])
    updates = 0
    while True:
        step = linearized_step(A, state, J, move, mu, problem, options)
        # Multiplier safeguard only for an essentially slack-free model.
        required = mu
        if np.max(step['slacks']) <= options.feasibility_tol:
            required = max(mu, 1.1 * float(np.max(step['multipliers'])))
        meaningful = best > options.prediction_tol
        steered = (not meaningful or
                   violation - step['violation'] >= options.steering_fraction * best
                   - options.prediction_tol)
        descent = step['predicted'] > options.prediction_tol
        if required <= mu * (1 + 1e-12) and steered and (descent or not meaningful):
            return step, mu, updates, best
        new_mu = max(required, 2 * mu) if not steered or not descent else required
        if updates >= options.steering_updates or new_mu > options.penalty_max:
            raise RuntimeError("Penalty steering exhausted its numerical safeguards.")
        mu = new_mu
        updates += 1


def assess_trial(current, trial, prediction, penalty, options):
    """Freeze penalty for actual and predicted reduction comparisons."""
    actual = merit(current.f, current.g, penalty) - merit(trial.f, trial.g, penalty)
    ratio = actual / prediction if prediction > options.prediction_tol else -np.inf
    return dict(accepted=bool(np.isfinite(ratio) and actual > 0 and
                              ratio >= options.acceptance_ratio),
                actual=float(actual), ratio=float(ratio))


def check_convergence(current, previous, J, problem, options):
    """Independent bound-inclusive KKT fit, not move-bound LP duals.

    Fit nonnegative multipliers minimizing the maximum scaled stationarity
    and complementarity residual. Physical bounds only; no elastic slacks
    or artificial move constraints enter this first-order diagnostic.
    This does not certify global optimality or second-order sufficiency.
    """
    A, scale = current.A, np.maximum(current.A, 1.0)
    finite = np.isfinite(problem.upper)
    h = np.r_[current.g, (problem.lower - A) / scale,
              (A[finite] - problem.upper[finite]) / scale[finite]]
    B = np.vstack((J * scale, -np.eye(len(A)), np.eye(len(A))[finite])).T
    grad = tp.objective_gradient(problem) * scale
    norm = max(1.0, float(np.max(np.abs(grad))))
    count = len(h)
    matrix = np.vstack((np.c_[B / norm, -np.ones(len(A))],
                        np.c_[-B / norm, -np.ones(len(A))],
                        np.c_[np.diag(np.abs(h)) / norm, -np.ones(count)]))
    rhs = np.r_[-grad / norm, grad / norm, np.zeros(count)]
    fit = _lp(np.r_[np.zeros(count), 1.0], matrix, rhs,
              [(0.0, None)] * (count + 1), options)
    multipliers = fit.x[:-1]
    stationarity = float(np.max(np.abs(grad + B @ multipliers)) / norm)
    complementarity = float(np.max(np.abs(h * multipliers)) / norm)
    violation = float(max(0.0, np.max(h)))
    dw = np.inf if previous is None else abs(current.W - previous.W) / max(1., previous.W)
    da = np.inf if previous is None else float(np.max(np.abs(A - previous.A) /
                                                       np.maximum(previous.A, 1.0)))
    return dict(feasible=violation <= options.feasibility_tol,
                kkt_ok=max(stationarity, complementarity) <= options.kkt_tol,
                small=dw <= options.weight_tol and da <= options.design_tol,
                stationarity=stationarity, complementarity=complementarity,
                violation=violation, relative_weight_change=float(dw),
                relative_design_change=float(da))


def _validate(options):
    values = vars(options)
    if any(not np.isfinite(v) for v in values.values()):
        raise ValueError("Options must be finite.")
    if (not 1e-10 <= options.lp_tol <= 1e-4 or
            not 0 < options.min_move <= options.initial_move <= options.max_move or
            not 0 < options.acceptance_ratio < options.expansion_ratio < 1 or
            not 0 < options.penalty_initial <= options.penalty_max or
            not 0 < options.steering_fraction < 1):
        raise ValueError("Invalid LP, move, acceptance, or penalty settings.")
    for key in ('max_iterations', 'steering_updates', 'small_steps_required'):
        if not isinstance(values[key], int) or values[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ('feasibility_tol', 'kkt_tol', 'weight_tol', 'design_tol', 'prediction_tol'):
        if values[key] <= 0:
            raise ValueError(f"{key} must be positive.")


def solve_slp(problem, A0, options=None):
    """Run only when explicitly called; infeasible responses use elastic LPs.

    A0 must respect physical area bounds. History records every attempt.
    'infeasibility' means failure to recover local feasibility, NOT proof
    that the nonlinear problem has no feasible solution. An iteration
    limit remains an iteration limit even if the final point is infeasible.
    """
    options = Options() if options is None else options
    _validate(options)
    A = np.array(A0, dtype=float, copy=True)
    if (A.shape != (10,) or not np.all(np.isfinite(A)) or
            np.any(A < problem.lower) or np.any(A > problem.upper)):
        raise ValueError("A0 must be finite, shape (10,), and within area bounds.")
    history, state, verification, convergence = [], None, None, None
    mu, move = options.penalty_initial, options.initial_move
    accepted, streak, iteration = 0, 0, 0
    status, message = 'iteration_limit', 'Maximum attempted iterations reached.'
    errors = (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError)
    try:
        state = tp.evaluate(A, problem)
        if options.check_gradients:
            diagnostic = tp.check_sensitivities(A, problem)
            if not diagnostic.passed:
                raise RuntimeError(f"Adjoint check failed: {diagnostic.relative_error:g}")
        J = tp.adjoint_jacobian(A, state, problem)
        for iteration in range(1, options.max_iterations + 1):
            record = dict(iteration=iteration, accepted=False, A=A.tolist(),
                          W=state.W, violation=float(max(0, np.max(state.g))), move=move)
            step, mu, updates, best = _steered_step(A, state, J, move, mu, problem, options)
            record.update(penalty=mu, penalty_updates=updates, best_linear_reduction=best,
                          predicted=step['predicted'], step=step['p'].tolist(),
                          slack_sum=float(step['slacks'].sum()))
            trial_error = False
            if step['predicted'] <= options.prediction_tol:
                record['reason'] = 'No positive predicted merit reduction.'
            else:
                try:
                    trial = tp.evaluate(A + step['p'], problem)
                    decision = assess_trial(state, trial, step['predicted'], mu, options)
                    record.update(decision, trial_W=trial.W,
                                  trial_violation=float(max(0, np.max(trial.g))))
                except errors as exc:
                    trial_error = True
                    record['reason'] = f"Trial FEM failure: {exc}"
            history.append(record)
            # A stationary point need not supply another accepted improvement.
            # The existing independent final verification still gates success.
            if step['predicted'] <= options.prediction_tol:
                convergence = check_convergence(state, None, J, problem, options)
                record['convergence'] = convergence.copy()
                if convergence['feasible'] and convergence['kkt_ok']:
                    status, message = ('converged',
                                       'Feasible KKT point with no meaningful predicted improvement.')
                    break
            if record['accepted']:
                previous, state = state, trial
                A = state.A.copy()
                accepted += 1
                J = tp.adjoint_jacobian(A, state, problem)
                convergence = check_convergence(state, previous, J, problem, options)
                record['convergence'] = convergence.copy()
                streak = streak + 1 if all(convergence[k] for k in ('feasible', 'kkt_ok', 'small')) else 0
                if streak >= options.small_steps_required:
                    status, message = 'converged', 'Feasible KKT point with stable accepted steps.'
                    break
                if decision['ratio'] > options.expansion_ratio and np.max(
                        np.abs(step['p']) / np.maximum(previous.A, 1.0)) >= 0.8 * move:
                    move = min(options.max_move, 2 * move)
            else:
                streak = 0
                record.setdefault('reason', 'Insufficient actual merit reduction.')
                move *= 0.5
                if move < options.min_move:
                    infeasible = np.max(state.g) > options.feasibility_tol
                    status = 'numerical_failure' if trial_error else ('infeasibility' if infeasible else 'stagnation')
                    message = 'Move safeguard reached; no convergence claimed.'
                    break
    except errors as exc:
        status, message = 'numerical_failure', str(exc)
        history.append(dict(iteration=iteration, accepted=False, reason=message, penalty=mu))
    if state is not None:
        try:
            verification = tp.verify_design(A, problem, feasibility_tol=options.feasibility_tol)
            state = verification.state
            J = tp.adjoint_jacobian(A, state, problem)
            final = check_convergence(state, None, J, problem, options)
            if status == 'converged' and not (verification.passed and final['kkt_ok']):
                status, message = 'numerical_failure', 'Independent final checks failed.'
            convergence = dict(final, stable_accepted_steps=streak)
        except errors as exc:
            status, message = 'numerical_failure', f"Final verification failed: {exc}"
    history.append(dict(event='termination', status=status, message=message))
    return OptimizationResult(A.copy(), state, status, message, status == 'converged',
                              iteration, accepted, mu, history, verification, convergence)
