"""Reporting helpers for acoustic-FWI benchmark runs."""


def stage_converged(
    result,
    *,
    minimum_iterations: int,
    convergence_relative_velocity: float | None,
) -> bool:
    """Whether an FWI stage met the prescribed stopping criterion.

    Reaching the maximum permitted iteration count does not itself determine
    convergence: the criterion may first be satisfied on that final iteration.
    """
    if not result.history:
        return False

    last = result.history[-1]

    # alpha == 0 means the robust line search could not reduce the objective.
    if last.alpha == 0.0:
        return False

    if convergence_relative_velocity is None:
        return False

    return (
        len(result.history) >= minimum_iterations
        and last.relative_velocity_change <= convergence_relative_velocity
    )
