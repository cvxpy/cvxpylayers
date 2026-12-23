import contextlib
import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import cvxpy as cp
import cvxpy.constraints
import numpy as np
import scipy.sparse
from cvxpy.reductions.dcp2cone.cone_matrix_stuffing import ParamConeProg
from cvxpy.utilities import scopes

import cvxpylayers.interfaces
from cvxpylayers.interfaces.base import SolverInterface

# Solvers whose cvxpylayers interface supports quadratic objectives directly.
# For these solvers, quad_form_dpp_scope is entered during canonicalization
# so that quad_form(x, P) with parametric P is accepted as DPP.
# DIFFCP decomposes quad_form to SOC and cannot handle parametric P.
SUPPORTS_QUAD_OBJ = frozenset({"MOREAU", "CUCLARABEL", "MPAX"})



if TYPE_CHECKING:
    import torch


class SolverData(Protocol):
    """Protocol for data objects returned by solver context."""

    def torch_solve(
        self, solver_args: dict[str, Any] | None = None
    ) -> tuple["torch.Tensor", "torch.Tensor", Any]:
        """Solve the problem using torch backend.

        Returns:
            tuple of (primal, dual, adj_batch) where primal and dual are torch tensors
            and adj_batch is a solver-specific adjoint/backward object.
        """
        ...

    def torch_derivative(
        self, primal: "torch.Tensor", dual: "torch.Tensor", adj_batch: Any
    ) -> tuple["torch.Tensor | None", "torch.Tensor", "torch.Tensor"]:
        """Compute derivatives using torch backend.

        Returns:
            tuple of (dP, dq, dA) gradients as torch tensors (dP can be None).
        """
        ...


class SolverContext(Protocol):
    """Protocol for solver context objects."""

    def torch_to_data(
        self,
        quad_obj_values: "torch.Tensor | None",
        lin_obj_values: "torch.Tensor",
        con_values: "torch.Tensor",
    ) -> SolverData:
        """Convert torch tensors to solver data format."""
        ...


@dataclass
class VariableRecovery:
    """Information for recovering a variable from primal/dual solutions."""

    primal: slice | None
    dual: slice | None
    shape: tuple[int, ...]
    is_symmetric: bool = False  # True if primal variable is symmetric (requires svec unpacking)
    is_psd_dual: bool = False  # True if this is a PSD constraint dual (requires svec unpacking)
    dual_indices: tuple[int, ...] | None = None
    dual_upper: bool = False
    # Pre-computed fields for JIT compatibility (eliminate conditionals in hot path)
    source: Literal["primal", "dual"] = "primal"  # Which solution to read from
    unpack_fn: Literal["reshape", "svec_primal", "svec_dual", "diag"] = "reshape"  # How to unpack


@dataclass
class LayersContext:
    """Context holding canonicalized problem data and solver information."""

    parameters: list[cp.Parameter]
    reduced_P: scipy.sparse.csr_array
    q: scipy.sparse.csr_array | None
    reduced_A: scipy.sparse.csr_array
    cone_dims: dict[str, int | list[int]]
    solver_ctx: SolverContext | None  # None when a SolverInterface is used
    solver: str | SolverInterface  # SolverInterface instance for custom solvers
    var_recover: list[VariableRecovery]
    user_order_to_col_order: tuple[int, ...]
    batch_sizes: list[int] | None = (
        None  # Track which params are batched (0=unbatched, N=batch size)
    )
    # Original CVXPY problem and variables — used by CvxpygenInterface to read
    # var.value / set var.gradient without needing canonical matrix bookkeeping.
    problem: cp.Problem | None = None
    variables: list[cp.Variable] | None = None
    # GP (Geometric Programming) support
    gp: bool = False
    # Maps original GP parameters to their log-space DCP parameters
    # Used to determine which parameters need log transformation in forward pass
    gp_param_to_log_param: dict[cp.Parameter, cp.Parameter] | None = None
    # Pre-computed mask: which params need log() for GP (JIT-compatible)
    gp_log_mask: tuple[bool, ...] | None = None
    # Pre-computed upper-triangle indices for symmetric/PSD/NSD parameters.
    # Entry i is (row_indices, col_indices) if parameter i needs upper-tri
    # extraction before building p_stack, or None if it doesn't.
    param_triu_indices: tuple[tuple[tuple[int, ...], tuple[int, ...]] | None, ...] = ()

    def validate_params(self, values: list) -> tuple:
        if len(values) != len(self.parameters):
            raise ValueError(
                f"A tensor must be provided for each CVXPY parameter; "
                f"received {len(values)} tensors, expected {len(self.parameters)}",
            )

        # Determine batch size from all parameters
        batch_sizes = []
        for i, (value, param) in enumerate(zip(values, self.parameters, strict=False)):
            # Check if value has the right shape (with or without batch dimension)
            if len(value.shape) == len(param.shape):
                # No batch dimension for this parameter
                if value.shape != param.shape:
                    raise ValueError(
                        f"Invalid parameter shape for parameter {i}. "
                        f"Expected: {param.shape}, Got: {value.shape}",
                    )
                batch_sizes.append(0)
            elif len(value.shape) == len(param.shape) + 1:
                # Has batch dimension
                if value.shape[1:] != param.shape:
                    shape_str = ", ".join(map(str, param.shape))
                    raise ValueError(
                        f"Invalid parameter shape for parameter {i}. "
                        f"Expected batched shape: (batch_size, {shape_str}), "
                        f"Got: {value.shape}",
                    )
                batch_sizes.append(value.shape[0])
            else:
                raise ValueError(
                    f"Invalid parameter dimensionality for parameter {i}. "
                    f"Expected {len(param.shape)} or {len(param.shape) + 1} dimensions, "
                    f"Got: {len(value.shape)} dimensions",
                )

        # Check that all non-zero batch sizes are the same
        nonzero_batch_sizes = [b for b in batch_sizes if b > 0]
        if nonzero_batch_sizes:
            batch_size = nonzero_batch_sizes[0]
            if not all(b == batch_size for b in nonzero_batch_sizes):
                raise ValueError(
                    f"Inconsistent batch sizes. Expected all batched parameters to have "
                    f"the same batch size, but got: {batch_sizes}",
                )
            # Store batch_sizes for use in forward pass
            self.batch_sizes = batch_sizes
            return (batch_size,)
        self.batch_sizes = batch_sizes
        return ()



def _build_dual_var_map(problem: cp.Problem) -> dict[int, cp.Constraint]:
    """Build mapping from dual variable ID to parent constraint.

    Args:
        problem: CVXPY problem

    Returns:
        Dictionary mapping dual variable ID to its parent constraint
    """
    dual_var_to_constraint: dict[int, cp.Constraint] = {}
    for con in problem.constraints:
        for dv in con.dual_variables:
            dual_var_to_constraint[dv.id] = con
    return dual_var_to_constraint


def _dual_var_offset(var: cp.Variable, constraint: cp.Constraint) -> int:
    """Get the offset of a dual variable within its parent constraint's dual vector."""
    offset = 0
    for dv in constraint.dual_variables:
        if dv.id == var.id:
            return offset
        offset += dv.size
    raise ValueError(f"Variable {var} not found in constraint {constraint}")


def _build_primal_recovery(
    var: cp.Variable,
    param_prob: ParamConeProg,
    var_id_map: dict[int, int],
) -> VariableRecovery:
    """Build recovery info for a primal variable."""
    start = param_prob.var_id_to_col[var_id_map.get(var.id, var.id)]

    if var.attributes.get("diag"):
        # CVXPY lowers a diagonal variable to the vector of its n diagonal entries.
        # (Leaf.is_symmetric() is also True for it, but it is not stored as an svec.)
        n = var.shape[0]  # type: ignore[index]
        return VariableRecovery(
            primal=slice(start, start + n),
            dual=None,
            shape=var.shape,
            source="primal",
            unpack_fn="diag",
        )

    is_sym = var.is_symmetric() and len(var.shape) >= 2

    if is_sym:
        n = var.shape[0]  # type: ignore[index]
        svec_size = n * (n + 1) // 2
        return VariableRecovery(
            primal=slice(start, start + svec_size),
            dual=None,
            shape=var.shape,
            is_symmetric=True,
            source="primal",
            unpack_fn="svec_primal",
        )
    return VariableRecovery(
        primal=slice(start, start + var.size),
        dual=None,
        shape=var.shape,
        source="primal",
        unpack_fn="reshape",
    )


def _build_dual_recovery(
    var: cp.Variable,
    parent_con: cp.Constraint,
    constr_id_to_slice: dict[int, slice],
    constr_id_map: dict[int, int],
    dual_upper: bool = False,
) -> VariableRecovery:
    """Build recovery info for a dual variable."""
    constr_slice = constr_id_to_slice[constr_id_map.get(parent_con.id, parent_con.id)]
    offset = _dual_var_offset(var, parent_con)
    dual_start = constr_slice.start + offset

    is_psd = isinstance(parent_con, cvxpy.constraints.PSD)
    # PSD duals are stored in svec format: n*(n+1)//2 elements
    if is_psd:
        n = var.shape[0]
        dual_size = n * (n + 1) // 2
    else:
        dual_size = var.size

    dual_indices = None
    # ConeFormat interleaves the arguments of vectorized cones. Recover each
    # original dual argument in Fortran order, rather than slicing across cones.
    if isinstance(parent_con, cvxpy.constraints.SOC):
        sizes = parent_con.cone_sizes()
        starts = np.cumsum([0] + sizes[:-1])
        if offset == 0:
            indices = starts
        else:
            indices = np.array([s + j for s, n in zip(starts, sizes) for j in range(1, n)])
            if parent_con.axis == 1:
                indices = indices.reshape(len(sizes), -1).ravel(order="F")
        dual_indices = tuple((constr_slice.start + indices).tolist())
    elif isinstance(parent_con, (cvxpy.constraints.ExpCone, cvxpy.constraints.PowCone3D)):
        indices = 3 * np.arange(var.size) + offset // var.size
        dual_indices = tuple((constr_slice.start + indices).tolist())
    elif isinstance(parent_con, cvxpy.constraints.PowConeND):
        sizes = parent_con.cone_sizes()
        starts = np.cumsum([0] + sizes[:-1])
        if offset == 0:
            indices = np.array([s + j for s, n in zip(starts, sizes) for j in range(n - 1)])
            if parent_con.axis == 1:
                indices = indices.reshape(len(sizes), -1).ravel(order="F")
        else:
            indices = starts + np.array(sizes) - 1
        dual_indices = tuple((constr_slice.start + indices).tolist())

    return VariableRecovery(
        primal=None,
        dual=slice(dual_start, dual_start + dual_size),
        shape=var.shape,
        is_psd_dual=is_psd,
        dual_indices=dual_indices,
        dual_upper=dual_upper,
        source="dual",
        unpack_fn="svec_dual" if is_psd else "reshape",
    )


def _build_constr_id_to_slice(param_prob: ParamConeProg) -> dict[int, slice]:
    """Build mapping from constraint ID to slice in dual solution vector.

    The dual solution vector is ordered by cone type:
    Zero (equalities) -> NonNeg (inequalities) -> SOC -> PSD/SvecPSD -> ExpCone -> PowCone3D

    Args:
        param_prob: CVXPY's parametrized cone program

    Returns:
        Dictionary mapping constraint ID to slice in dual solution vector
    """
    constr_id_to_slice: dict[int, slice] = {}
    cur_idx = 0

    # Process each cone type in canonical order
    cone_types = [
        cvxpy.constraints.Zero,
        cvxpy.constraints.NonNeg,
        cvxpy.constraints.SOC,
        cvxpy.constraints.PSD,
        cvxpy.constraints.SvecPSD,
        cvxpy.constraints.ExpCone,
        cvxpy.constraints.PowCone3D,
        cvxpy.constraints.PowConeND,
    ]

    for cone_type in cone_types:
        for c in param_prob.constr_map.get(cone_type, []):
            # PSD constraints use scaled vectorization (svec) in the dual
            # For an n x n PSD constraint, svec size is n*(n+1)//2
            if cone_type is cvxpy.constraints.PSD:
                n = c.shape[0]  # Matrix dimension
                cone_size = n * (n + 1) // 2
            else:
                cone_size = c.size
            constr_id_to_slice[c.id] = slice(cur_idx, cur_idx + cone_size)
            cur_idx += cone_size

    # Moreau appends recovered direct-cone duals after the slack duals.
    for cone in getattr(param_prob, "dir_cones", []):
        start = constr_id_to_slice.get(cone.constr_id, slice(cur_idx, cur_idx)).start
        cur_idx += len(cone.indices)
        constr_id_to_slice[cone.constr_id] = slice(start, cur_idx)

    return constr_id_to_slice


def _validate_problem(
    problem: cp.Problem,
    variables: list[cp.Variable],
    parameters: list[cp.Parameter],
    gp: bool,
    dual_var_to_constraint: dict[int, cp.Constraint],
    qp_solver: bool,
) -> None:
    """Validate that the problem is DPP-compliant and inputs are well-formed.

    Args:
        problem: CVXPY problem to validate
        variables: List of CVXPY variables to track (can include constraint dual variables)
        parameters: List of CVXPY parameters
        gp: Whether this is a geometric program (GP)
        dual_var_to_constraint: Mapping from dual variable ID to parent constraint
        qp_solver: Whether the solver handles quadratic objectives directly.
            When True, quad_form(x, P) with parametric P is allowed in the
            objective but rejected in constraints.

    Raises:
        ValueError: If problem is not DPP-compliant or inputs are invalid
    """
    if gp:
        if not problem.is_dpp('dgp'):
            raise ValueError("Problem must be DPP for geometric programming.")
    elif qp_solver:
        if not problem.is_dpp(quad_form_dpp='qp'):  # type: ignore[call-arg]
            raise ValueError(
                "Problem must be DPP. Note: quad_form(x, P) with parametric P "
                "is only supported in the objective, not in constraints."
            )
    else:
        if not problem.is_dpp():
            raise ValueError("Problem must be DPP.")

    # Validate parameters match problem definition
    if not set(problem.parameters()) == set(parameters):
        raise ValueError("The layer's parameters must exactly match problem.parameters")
    if not isinstance(parameters, list) and not isinstance(parameters, tuple):
        raise ValueError("The layer's parameters must be provided as a list or tuple")
    if not isinstance(variables, list) and not isinstance(variables, tuple):
        raise ValueError("The layer's variables must be provided as a list or tuple")

    # Validate variables: each must be either a primal variable or a constraint dual variable
    primal_vars = set(problem.variables())
    for v in variables:
        if v in primal_vars:
            continue  # Valid primal variable
        if v.id not in dual_var_to_constraint:
            raise ValueError(
                f"Variable {v} must be a subset of problem.variables or a constraint dual variable"
            )


def _build_user_order_mapping(
    parameters: list[cp.Parameter],
    param_prob: ParamConeProg,
    gp_param_to_log_param: dict[cp.Parameter, cp.Parameter] | None,
    param_id_map: dict[int, int],
) -> tuple[int, ...]:
    """Build mapping from user parameter order to column order.

    CVXPY internally reorders parameters when canonicalizing problems. This
    creates a mapping from the user's parameter order to the internal column
    order used in the canonical form.

    Args:
        parameters: List of CVXPY parameters in user order
        param_prob: CVXPY's parametrized problem object
        gp_param_to_log_param: Mapping from GP params to log-space DCP params, or None
        param_id_map: Flat mapping from original param IDs to final canonical IDs

    Returns:
        Tuple mapping user parameter index to column order index (JIT-compatible)
    """
    def _resolve(raw_id: int) -> int:
        return param_id_map.get(raw_id, raw_id)

    # For GP problems, we need to use the log-space DCP parameter IDs
    if gp_param_to_log_param:
        # Map user order index to column using log-space DCP parameters
        # Must sort by column position (same as non-GP path) so that
        # sequential slot indices match the canonical parameter order
        user_order_to_col = {
            i: col
            for col, i in sorted(
                [
                    (
                        param_prob.param_id_to_col[
                            _resolve(
                                gp_param_to_log_param[p].id if p in gp_param_to_log_param else p.id
                            )
                        ],
                        i,
                    )
                    for i, p in enumerate(parameters)
                ],
            )
        }
    else:
        # Standard DCP problem - use original parameters
        user_order_to_col = {
            i: col
            for col, i in sorted(
                [(param_prob.param_id_to_col[_resolve(p.id)], i) for i, p in enumerate(parameters)],
            )
        }

    # Convert column indices to sequential order mapping as a tuple
    # user_order_to_col_order[i] = j means user param i goes to column order j
    user_order_to_col_order = [0] * len(parameters)
    for j, i in enumerate(user_order_to_col.keys()):
        user_order_to_col_order[i] = j

    return tuple(user_order_to_col_order)


def parse_args(
    problem: cp.Problem,
    variables: list[cp.Variable],
    parameters: list[cp.Parameter],
    solver: str | None,
    gp: bool = False,
    verbose: bool = False,
    canon_backend: str | None = None,
    solver_args: dict[str, Any] | None = None,
    custom_solver: Any = None,
) -> LayersContext:
    """Parse and canonicalize a CVXPY problem for use in differentiable layers.

    This function validates the problem, extracts the parametrized cone program
    representation, and creates a context object containing all information needed
    for forward/backward passes.

    Args:
        problem: CVXPY problem to canonicalize
        variables: List of variables to return from forward pass
        parameters: List of parameters that will be provided at runtime
        solver: Solver backend to use (DIFFCP, MOREAU, CUCLARABEL, MPAX), or
            the CVXPY canonicalization solver string when custom_solver is set.
        gp: Whether this is a geometric program
        verbose: Whether to print solver output
        canon_backend: Backend for canonicalization
        solver_args: Default solver arguments
        custom_solver: A SolverInterface subclass instance.  When provided,
            ``solver`` is used only for CVXPY canonicalization and
            LayersContext.solver is set to the SolverInterface object itself.

    Returns:
        LayersContext containing canonicalized problem data
    """
    # Build dual variable map for O(1) constraint lookup
    dual_var_to_constraint = _build_dual_var_map(problem)

    if custom_solver is not None:
        # Use the custom solver's canon_solver as the CVXPY solver string,
        # falling back to whatever the caller passed in solver.
        solver = solver or custom_solver.canon_solver_name
    elif solver is None:
        solver = "MOREAU"

    if custom_solver is not None:
        qp_solver = solver in SUPPORTS_QUAD_OBJ or custom_solver.supports_quad_obj
    else:
        qp_solver = solver in SUPPORTS_QUAD_OBJ

    _validate_problem(problem, variables, parameters, gp, dual_var_to_constraint, qp_solver)

    # Enter quad_form_dpp_scope for QP-capable solvers so that get_problem_data
    # caches and canonicalizes under the QP-aware key (parametric quad_form P allowed).
    with (scopes.quad_form_dpp_scope() if qp_solver else contextlib.nullcontext()):

        # Handle GP problems using native CVXPY reduction (cvxpy >= 1.7.4)
        gp_param_to_log_param = None
        if gp:
            # Apply native CVXPY DGP→DCP reduction
            dgp2dcp = cp.reductions.Dgp2Dcp(problem)  # type: ignore[attr-defined]
            dcp_problem, _ = dgp2dcp.apply(problem)

            # Extract parameter mapping from the reduction
            gp_param_to_log_param = dgp2dcp.canon_methods._parameters

            # Get problem data from the already-transformed DCP problem
            data, chain, _ = dcp_problem.get_problem_data(
                solver=solver,
                gp=False,
                verbose=verbose,
                canon_backend=canon_backend,
                solver_opts=solver_args,
            )

            # In newer CVXPY, Dgp2Dcp gives fresh IDs to log-space variables
            _dcp_var_map = {k: v[0] for k, v in chain.compose_var_id_map().items()}
            var_id_map: dict[int, int] = {
                orig_id: _dcp_var_map.get(log_ids[0], log_ids[0])
                for orig_id, log_ids in dgp2dcp.var_id_map.items()
            }
            param_id_map: dict[int, int] = {}  # GP params handled via gp_param_to_log_param
        else:
            # Standard DCP path
            data, chain, _ = problem.get_problem_data(
                solver=solver,
                gp=False,
                verbose=verbose,
                canon_backend=canon_backend,
                solver_opts=solver_args,
            )

            # In newer CVXPY, lowered variables and parameters receive fresh IDs
            raw_vmap = chain.compose_var_id_map()
            if any(len(v) > 1 for v in raw_vmap.values()):
                raise NotImplementedError("Complex variables are not yet supported.")
            var_id_map = {k: v[0] for k, v in raw_vmap.items()}
            param_id_map = {k: v[0] for k, v in chain.compose_param_id_map().items()}

        # In newer CVXPY PSD is converted to SvecPSD with fresh IDs
        constr_id_map = chain.compose_constr_id_map()

    # Solver layouts and coordinate scaling belong to this layer, not CVXPY's
    # cached parametrization (which may be reused by another layer).
    param_prob = copy.copy(data[cp.settings.PARAM_PROB])  # type: ignore[attr-defined]
    param_prob.reduced_P = copy.copy(param_prob.reduced_P)
    param_prob.reduced_A = copy.copy(param_prob.reduced_A)
    cone_dims = data["dims"]

    # Create solver context — skip for custom solvers (no built-in ctx needed)
    if custom_solver is not None:
        solver_ctx = None
        # Store the SolverInterface object directly as the solver identifier.
        layer_solver = custom_solver
    else:
        solver_ctx = cvxpylayers.interfaces.get_solver_ctx(
            solver,
            param_prob,
            cone_dims,
            data,
            solver_args,
            verbose=verbose,
        )
        layer_solver = solver

    # Build parameter ordering mapping
    user_order_to_col_order = _build_user_order_mapping(
        parameters, param_prob, gp_param_to_log_param, param_id_map
    )

    q = param_prob.q

    # Build variable recovery info for each requested variable
    constr_id_to_slice = _build_constr_id_to_slice(param_prob)
    primal_vars = set(problem.variables())

    var_recover = []
    for v in variables:
        if v in primal_vars:
            var_recover.append(_build_primal_recovery(v, param_prob, var_id_map))
        else:
            parent_con = dual_var_to_constraint[v.id]
            var_recover.append(
                _build_dual_recovery(
                    v, parent_con, constr_id_to_slice, constr_id_map, dual_upper=solver == "MOREAU"
                )
            )

    # Pre-compute GP log mask for JIT compatibility
    gp_log_mask = None
    if gp and gp_param_to_log_param:
        gp_log_mask = tuple(p in gp_param_to_log_param for p in parameters)

    # Pre-compute upper-triangle indices for (symmetric/hermitian/PSD/NSD attributes)
    # parameters that CVXPY lowered to their upper-tri vector form
    triu_list: list[tuple[tuple[int, ...], tuple[int, ...]] | None] = []
    for p in parameters:
        if getattr(p, "_has_dim_reducing_attr", False) and p.id in param_id_map:
            if any(p.attributes.get(a) for a in ("symmetric", "hermitian", "PSD", "NSD")):
                n = p.shape[-1]
                rows, cols = np.triu_indices(n)
                triu_list.append((tuple(rows.tolist()), tuple(cols.tolist())))
            else:
                raise NotImplementedError(
                    f"Parameter '{p.name()}' has a dimension-reducing attribute "
                    f"(diag, sparsity, or similar) that cvxpylayers does not yet handle"
                )
        else:
            triu_list.append(None)
    param_triu_indices = tuple(triu_list)

    return LayersContext(
        parameters,
        param_prob.reduced_P,
        q,
        param_prob.reduced_A,
        cone_dims,
        solver_ctx,  # type: ignore[arg-type]
        layer_solver,
        var_recover=var_recover,
        user_order_to_col_order=user_order_to_col_order,
        gp=gp,
        gp_param_to_log_param=gp_param_to_log_param,
        gp_log_mask=gp_log_mask,
        problem=problem,
        variables=list(variables),
        param_triu_indices=param_triu_indices,
    )
