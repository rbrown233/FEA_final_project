"""CLI for analysis, mixed-tolerance gradient checks, and elastic SLP.

Keep with truss_problem.py and femsolver.py; optimize also needs
slp_optimizer.py. No analyses run on import. Areas follow Figure 1 members.
Default start: ten areas of 20 in² (not asserted feasible or optimal).
"""
import argparse
import csv
import hashlib
import json
import platform
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import truss_problem as tp


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('analysis', 'gradcheck', 'optimize'))
    p.add_argument('--areas', type=float, nargs=10, default=[20.0] * 10)
    p.add_argument('--w-ref', type=float, help='Fixed objective reference weight, lb')
    p.add_argument('--output', default='truss_results', help='Output directory')
    p.add_argument('--fd-step', type=float, default=1e-5)
    p.add_argument('--grad-atol', type=float, default=1e-7,
                   help='Absolute tolerance for normalized derivatives, per in²')
    p.add_argument('--weight-atol', type=float, default=1e-5,
                   help='Absolute tolerance for physical weight derivatives, lb/in²')
    p.add_argument('--grad-rtol', type=float, default=1e-4)
    p.add_argument('--feasibility-tol', type=float, default=1e-6)
    p.add_argument('--equilibrium-tol', type=float, default=1e-9)
    p.add_argument('--bc-tol', type=float, default=1e-12)
    p.add_argument('--recovery-tol', type=float, default=1e-9)
    p.add_argument('--set', action='append', default=[], metavar='OPTION=VALUE',
                   help='Override a slp_optimizer.Options field; optimize only')
    args = p.parse_args(argv)
    for name in ('fd_step', 'grad_atol', 'weight_atol', 'grad_rtol',
                 'feasibility_tol', 'equilibrium_tol', 'bc_tol', 'recovery_tol'):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            p.error(f'{name} must be finite and positive')
    if args.set and args.mode != 'optimize':
        p.error('--set is only valid for optimize')
    return args


def verify_numbering(problem):
    """Guard against accidental reordering before paper comparisons."""
    xy = [[720, 360], [720, 0], [360, 360], [360, 0], [0, 360], [0, 0]]
    conn = [[4, 2], [2, 0], [5, 3], [3, 1], [2, 3],
            [0, 1], [4, 3], [5, 2], [2, 1], [3, 0]]
    force = [0, 0, 0, -100, 0, 0, 0, -100, 0, 0, 0, 0]
    if not (np.array_equal(problem.coordinates, xy) and
            np.array_equal(problem.connectivity, conn) and
            np.array_equal(problem.F, force) and
            np.array_equal(problem.free, np.arange(8)) and
            problem.prescribed == ((None, None),) * 4 + ((0.0, 0.0),) * 2):
        raise ValueError('Model does not match supplied Figure 1 / Case 1.')


def diagnostics(state, problem, args):
    """No additional FEM solve: check the actual supplied state directly."""
    residual = state.K @ state.u - problem.F
    scale = max(1.0, np.max(np.abs(problem.F)))
    free_error = float(np.max(np.abs(residual[problem.free])) / scale)
    total = (problem.F + state.reactions).reshape(6, 2)
    balance = total.sum(axis=0)
    xy = problem.coordinates
    moment = float(np.sum(xy[:, 0] * total[:, 1] - xy[:, 1] * total[:, 0]))
    recovered = []
    for e, (i, j) in enumerate(problem.connectivity):
        delta = xy[j] - xy[i]
        direction = delta / np.linalg.norm(delta)
        extension = direction @ (state.u[2*j:2*j+2] - state.u[2*i:2*i+2])
        recovered.append(problem.E * state.A[e] * extension / problem.lengths[e])
    force_error = float(np.max(np.abs(np.array(recovered) - state.N)) /
                        max(1.0, np.max(np.abs(state.N))))
    stress_error = float(np.max(np.abs(state.N / state.A - state.sigma)))
    constrained = np.setdiff1d(np.arange(12), problem.free)
    reaction_error = float(np.max(np.abs(state.reactions[constrained] -
                                         residual[constrained])) / scale)
    bc_error = float(np.max(np.abs(state.u[constrained])))
    feasible = bool(np.all(state.A >= problem.lower) and
                    np.all(state.A <= problem.upper) and
                    np.max(np.abs(state.sigma)) <= problem.stress_limit * (1 + args.feasibility_tol) and
                    np.max(np.abs(state.u[problem.free])) <= problem.displacement_limit * (1 + args.feasibility_tol))
    numerical_ok = bool(free_error <= args.equilibrium_tol and
                        np.max(np.abs(balance)) / scale <= args.equilibrium_tol and
                        abs(moment) / (scale * 720.0) <= args.equilibrium_tol and
                        reaction_error <= args.equilibrium_tol and bc_error <= args.bc_tol and
                        force_error <= args.recovery_tol and
                        stress_error <= args.recovery_tol * problem.stress_limit)
    return dict(feasible=feasible, numerical_ok=numerical_ok,
                relative_free_residual=free_error, free_residual_kip=residual[problem.free],
                resultant_kip=balance, moment_kip_in=moment,
                relative_reaction_error=reaction_error, bc_error_in=bc_error,
                relative_force_error=force_error, stress_error_ksi=stress_error,
                max_abs_stress_ksi=float(np.max(np.abs(state.sigma))),
                max_abs_free_displacement_in=float(np.max(np.abs(state.u[problem.free]))))


def gradient_check(A, problem, args, directory):
    """Report every dW/dA and dg/dA using abs <= atol+rtol*max magnitudes.

    Central differences in the interior; second-order one-sided stencils
    at bounds. Reduce step to fit bounds; never clip perturbed designs.
    Normalize weight derivatives by W_ref only for an additional f check.
    """
    state = tp.evaluate(A, problem)
    analytical = np.vstack((tp.objective_gradient(problem, normalized=False),
                            tp.adjoint_jacobian(A, state, problem)))
    fd = np.empty_like(analytical)
    base = np.r_[state.W, state.g]
    stencils = []
    for e in range(10):
        h = args.fd_step * max(1.0, abs(A[e]))
        left, right = A[e] - problem.lower[e], problem.upper[e] - A[e]
        if min(left, right) >= h:
            offsets, coefficients, kind = [-1, 1], [-0.5, 0.5], 'central'
        elif right >= left and right > 0:
            h = min(h, right / 2)
            offsets, coefficients, kind = [0, 1, 2], [-1.5, 2, -0.5], 'forward'
        elif left > 0:
            h = min(h, left / 2)
            offsets, coefficients, kind = [0, -1, -2], [1.5, -2, 0.5], 'backward'
        else:
            raise ValueError('Cannot perturb a fixed area.')
        if h <= 16 * np.finfo(float).eps * max(1.0, abs(A[e])):
            raise ValueError('FD step too small to resolve; change --fd-step.')
        derivative = np.zeros(37)
        for offset, coefficient in zip(offsets, coefficients):
            values = base
            if offset:
                perturbed = A.copy()
                perturbed[e] += offset * h
                trial = tp.evaluate(perturbed, problem)
                values = np.r_[trial.W, trial.g]
            derivative += coefficient * values
        fd[:, e] = derivative / h
        stencils.append(dict(member=e+1, method=kind, step=h))
    atol = np.r_[args.weight_atol, np.full(36, args.grad_atol)][:, None]
    error = np.abs(analytical - fd)
    allowed = atol + args.grad_rtol * np.maximum(np.abs(analytical), np.abs(fd))
    passed = error <= allowed
    with (directory / 'gradient_derivatives.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['response', 'member', 'analytical', 'finite_difference',
                         'absolute_error', 'allowed_error', 'error_over_allowed', 'passed'])
        for j in range(37):
            for e in range(10):
                writer.writerow(['W' if j == 0 else f'g{j-1}', e+1,
                                 analytical[j, e], fd[j, e], error[j, e],
                                 allowed[j, e], error[j, e]/allowed[j, e], bool(passed[j, e])])
    f_error = np.abs(analytical[0] - fd[0]) / problem.W_ref
    f_allowed = args.grad_atol + args.grad_rtol * np.maximum(
        np.abs(analytical[0]), np.abs(fd[0])) / problem.W_ref
    return dict(passed=bool(np.all(passed) and np.all(f_error <= f_allowed)),
                failures=int(np.sum(~passed)), worst_error_over_allowed=float(np.max(error/allowed)),
                normalized_weight_error=f_error, normalized_weight_allowed=f_allowed,
                stencils=stencils, csv='gradient_derivatives.csv')


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def main(argv=None):
    args = parse_args(argv)
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=True)
    A = np.array(args.areas)
    problem = tp.build_problem(A0=A) if args.w_ref is None else tp.build_problem(W_ref=args.w_ref)
    verify_numbering(problem)
    report = dict(configuration=vars(args), initial_areas=A, W_ref=problem.W_ref,
                  python=platform.python_version(), numpy=np.__version__, numbering_verified=True)
    root = Path(__file__).resolve().parent
    report['source_sha256'] = {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                             for name in ('run_truss.py', 'truss_problem.py', 'femsolver.py', 'slp_optimizer.py')
                             if (root/name).exists()}
    exit_code = 0
    if args.mode == 'gradcheck':
        report['gradient_check'] = gradient_check(A, problem, args, directory)
        exit_code = 0 if report['gradient_check']['passed'] else 2
    elif args.mode == 'analysis':
        state = tp.evaluate(A, problem)  # Exactly one state solution.
        report['checks'] = diagnostics(state, problem, args)
        report.update(A=state.A, W_lb=state.W, u_in=state.u.reshape(6, 2),
                      reactions_kip=state.reactions.reshape(6, 2), N_kip=state.N,
                      sigma_ksi=state.sigma, g=state.g)
        exit_code = 0 if report['checks']['numerical_ok'] else 2
    else:
        import scipy
        import slp_optimizer as slp
        overrides = dict(feasibility_tol=args.feasibility_tol, check_gradients=False)
        defaults = slp.Options()
        valid = {field.name for field in fields(defaults)} - {'check_gradients', 'feasibility_tol'}
        for item in args.set:
            name, value = item.split('=', 1)
            if name not in valid:
                raise ValueError(f'Unknown/protected optimizer option: {name}')
            overrides[name] = type(getattr(defaults, name))(value)
        options = slp.Options(**overrides)
        report.update(scipy=scipy.__version__, optimizer_options=asdict(options))
        report['gradient_check'] = gradient_check(A, problem, args, directory)
        if not report['gradient_check']['passed']:
            report['status'] = 'gradient_precheck_failed'
            exit_code = 2
        else:
            result = slp.solve_slp(problem, A, options)
            report.update(status=result.status, message=result.message, history=result.history,
                          convergence=result.convergence, A=result.A, iterations=result.iterations)
            if result.state is not None:
                final = tp.evaluate(result.A, problem)  # Fresh actual final FEM.
                report.update(W_lb=final.W, sigma_ksi=final.sigma, N_kip=final.N,
                              u_in=final.u.reshape(6, 2), g=final.g,
                              checks=diagnostics(final, problem, args))
            report['success'] = bool(result.success and report.get('checks', {}).get('feasible')
                                     and report.get('checks', {}).get('numerical_ok'))
            exit_code = 0 if report['success'] else 2
    text = json.dumps(clean(report), indent=2, allow_nan=False)
    (directory / 'report.json').write_text(text + '\n', encoding='utf-8')
    print(text)
    return exit_code


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise SystemExit(f'Runner failure: {exc}')
