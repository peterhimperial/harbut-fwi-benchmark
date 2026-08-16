from types import SimpleNamespace

from harbut_fwi_benchmark.fwi_reporting import stage_converged


def _result(n, relative_change=1e-5, alpha=1.0):
    history = [
        SimpleNamespace(alpha=1.0, relative_velocity_change=1e-3)
        for _ in range(n)
    ]
    if history:
        history[-1] = SimpleNamespace(
            alpha=alpha,
            relative_velocity_change=relative_change,
        )
    return SimpleNamespace(history=history)


def test_stage_converged_on_final_permitted_iteration():
    # Regression case: satisfying the criterion at iteration 30 is convergence,
    # even if 30 was also the maximum permitted iteration.
    result = _result(30, relative_change=2.878e-7)

    assert stage_converged(
        result,
        minimum_iterations=8,
        convergence_relative_velocity=1e-6,
    )


def test_stage_not_converged_above_threshold():
    result = _result(30, relative_change=2e-6)

    assert not stage_converged(
        result,
        minimum_iterations=8,
        convergence_relative_velocity=1e-6,
    )


def test_stage_not_converged_before_minimum_iterations():
    result = _result(7, relative_change=1e-8)

    assert not stage_converged(
        result,
        minimum_iterations=8,
        convergence_relative_velocity=1e-6,
    )


def test_stage_not_converged_after_failed_line_search():
    result = _result(20, relative_change=1e-8, alpha=0.0)

    assert not stage_converged(
        result,
        minimum_iterations=8,
        convergence_relative_velocity=1e-6,
    )


def test_empty_stage_not_converged():
    assert not stage_converged(
        _result(0),
        minimum_iterations=8,
        convergence_relative_velocity=1e-6,
    )
