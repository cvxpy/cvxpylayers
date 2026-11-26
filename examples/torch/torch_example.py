import argparse

import cvxpy as cp
import torch

from cvxpylayers.torch import CvxpyLayer

parser = argparse.ArgumentParser()
parser.add_argument("--solver", type=str.upper, choices=("DIFFCP", "MOREAU", "CUCLARABEL"))
args = parser.parse_args()

n, m = 2, 3
x = cp.Variable(n)
A = cp.Parameter((m, n))
b = cp.Parameter(m)
constraints = [x >= 0]
objective = cp.Minimize(0.5 * cp.pnorm(A @ x - b, p=1))
problem = cp.Problem(objective, constraints)
assert problem.is_dpp()


def solve_and_differentiate(solver, device):
    layer = CvxpyLayer(problem, parameters=[A, b], variables=[x], solver=solver).to(device)
    A_tch = torch.randn(m, n, requires_grad=True, device=device)
    b_tch = torch.randn(m, requires_grad=True, device=device)

    (solution,) = layer(A_tch, b_tch)
    solution.sum().backward()
    print(solution)
    print(A_tch.grad)
    print(b_tch.grad)


solve_and_differentiate(args.solver, "cuda" if args.solver == cp.CUCLARABEL else "cpu")

# Also demonstrate the optional GPU backend when no solver was requested.
if args.solver is None and torch.cuda.is_available():
    try:
        solve_and_differentiate(cp.CUCLARABEL, "cuda")
    except Exception as e:
        print(f"GPU example skipped: {e}")
