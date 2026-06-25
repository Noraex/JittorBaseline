import math
from typing import Iterable, List


def decision_index(
    rho: float,
    num_stages: int,
    min_stage: int = 1,
    beta: float = 9.0,
) -> int:
    """Map normal similarity to a one-based denoising stage.

    The DSNet paper's Eq. (5) has a sign/order inconsistency: the printed
    formula maps rho=0 to the last stage, while the surrounding text and all
    routing diagrams require noisy patches (low rho) to enter early.  This
    implementation follows the stated behaviour.
    """
    if num_stages < 1:
        raise ValueError("num_stages must be positive")
    if not 1 <= min_stage <= num_stages:
        raise ValueError("min_stage must be in [1, num_stages]")
    if beta <= 0:
        raise ValueError("beta must be positive")
    rho = min(1.0, max(0.0, float(rho)))
    curved = math.log1p(beta * rho) / math.log1p(beta)
    stage = round(min_stage + (num_stages - min_stage) * curved)
    return min(num_stages, max(min_stage, int(stage)))


def route_from_similarities(
    similarities: Iterable[float],
    num_stages: int,
    min_stage: int = 1,
    beta: float = 9.0,
) -> List[int]:
    """Build the strictly increasing route used by path-selective inference."""
    route: List[int] = []
    previous = 0
    for rho in similarities:
        proposed = decision_index(rho, num_stages, min_stage, beta)
        stage = max(previous + 1, proposed)
        if stage > num_stages:
            break
        route.append(stage)
        previous = stage
        if stage == num_stages:
            break
    return route

