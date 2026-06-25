from dsnet.routing import decision_index, route_from_similarities


def test_decision_is_inverse_noise_monotonic():
    stages = [decision_index(rho, 4, 1, 9.0) for rho in (0.0, 0.2, 0.5, 0.8, 1.0)]
    assert stages == sorted(stages)
    assert stages[0] == 1
    assert stages[-1] == 4


def test_route_is_strictly_increasing():
    route = route_from_similarities((0.0, 0.5, 0.9, 1.0), 4, 1, 9.0)
    assert route
    assert all(a < b for a, b in zip(route, route[1:]))
    assert route[-1] == 4

