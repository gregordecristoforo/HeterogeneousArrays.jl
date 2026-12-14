# User-facing entry point of the CollectionVector ODE solver wrapper.
#
# Only the function name and its documentation live here, in the main package, so that
# `cv_wrapper` can be exported and documented without making SciMLBase a dependency. The
# implementation (the wrapper type, the unit translation of problem, keyword arguments and
# ODE function, and the solution with units) is in the package extension
# ext/HeterogeneousArraysSciMLBaseExt.jl, which Julia loads automatically as soon as SciMLBase
# is loaded (e.g. by `using OrdinaryDiffEq`). Until then `cv_wrapper` has no methods.

"""
    cv_wrapper(alg = nothing)

Wrap an ODE solver algorithm so that a problem whose state is a [`CollectionVector`](@ref) is
solved on the unitless storage ([`rawdata`](@ref)) and the result is given back with units.

```julia
using OrdinaryDiffEq, Unitful, HeterogeneousArrays

function decay!(du, u, p, t)
    du.N = -p.k * u.N          # u.N in mol, du.N in mol/s: unit-checked on assignment
    du.E = p.k * u.N * p.e
end
u0 = CollectionVector(N = 1.0u"mol", E = 0.0u"J")
prob = ODEProblem(decay!, u0, (0.0u"s", 1.0u"hr"), (k = 1.0e-3u"s^-1", e = 5.0e4u"J/mol"))
sol = solve(prob, cv_wrapper(Rodas5P()); abstol = (N = 1.0e-9u"mol", E = 1.0e-3u"J"))
sol.u[end].N, sol(30u"minute").E
```

The ODE function is passed as-is: inside the solver it is called with `du` and `u` as
`CollectionVector`s over the solver's raw arrays (no copies), and `t` with the unit of
`tspan`. `du` has the units of `u` divided by the unit of time, and writing a value with the
wrong dimension into it throws a `DimensionError`.

Since the solver only ever sees a plain `Vector`, solvers that need a Jacobian (implicit,
Rosenbrock, BDF, ...) work, including with ForwardDiff.
Fields can hold complex numbers and complex quantities. They are stored as their real and
imaginary parts, so the solver and its Jacobian work with respect to these real parts; the
Jacobian is therefore also correct for a right-hand side that is not holomorphic (e.g. one
using `conj` or `abs2`).

# ODEFunction fields
The functions in the problem's `ODEFunction` are called like the right-hand side: `u` (and
`v`) as `CollectionVector`s, `t` with the unit of `tspan`, `p` as given.
- `tgrad(dT, u, p, t)` / `tgrad(u, p, t)`: `dT` has the units of `u` per unit of time squared.
- `jvp(Jv, v, u, p, t)` / `jvp(v, u, p, t)`: `Jv` has the units of `du`, `v` those of `u`.
- `mass_matrix` must be a diagonal matrix of plain real numbers, with one row and column
  per storage slot. In `M*du = f`, each entry of `f` must have the units of the
  corresponding entry of `du`, even for algebraic equations (zeros on the diagonal).
  For example, to impose `0 = u.a + u.b - c`, set the diagonal entry corresponding
  to `b` to zero and divide the residual by a time:
  `du.b = (u.a + u.b - c) / 1u"s"`.
- `jac_prototype`, `sparsity`, `colorvec`, `W_prototype` act on the raw storage slots and
  are passed on unchanged. SciMLOperators are rejected.
- `jac` is not supported: its matrix holds plain numbers, so its units could not be checked.
  Solvers that need a Jacobian compute it by automatic or finite differentiation.
- `analytic`, `vjp`, `paramjac`, `vjp_p`, `Wfact`, `Wfact_t`, `observed`, `sys`,
  `initialization_data` and `nlstep_data` are not supported: setting them throws an error.

# Keyword arguments
- `tspan` sets the unit of the independent variable. Given to `solve`, it replaces that of
  the ODE problem (as `u0` and `p` do). `dt`, `dtmin`, `dtmax`, `saveat`, `tstops` and
  `d_discontinuities` must have the same dimension.
- `abstol` is given per field, as a `NamedTuple` (`(N = 1e-9u"mol", E = 1e-3u"J")`, with an
  array for an array field) or a `CollectionVector` with the same fields. A plain number is
  rejected since its unit would be ambiguous. For a complex field, a real tolerance
  (`(z = 1e-9u"m",)`) applies to both the real and the imaginary part, and a complex one
  (`(z = (1e-9 + 1e-6im)u"m",)`) gives them separately. For a field of a custom element
  type that takes several storage slots, the tolerance is an element of that type, holding
  one tolerance per slot. A plain real number is rejected for such a field unless the type
  defines the behavior with `HeterogeneousArrays.slot_tolerances`. Without `abstol`, the solver default applies to
  the raw values, i.e. in the units of the problem's `u0`.
- `reltol` is a plain real number, applied to every storage slot.
- `isoutofdomain(u, p, t)`, `unstable_check(dt, u, p, t)` and `progress_message(dt, u, p, t)`
  get `u` as a `CollectionVector` and `dt`, `t` with the unit of `tspan`.
- `internalnorm(x, t)` is passed on unchanged and gets raw numbers and the raw time.
- Callbacks, `step_limiter`, `stage_limiter` and `save_idxs` throw an error.
- Keyword arguments that involve neither the state nor the time (`maxiters`, `adaptive`,
  `save_everystep`, `dense`, `controller`, `verbose`, `progress`, `initializealg`, ...) are
  passed on unchanged. Any other keyword argument throws an error, including
  solver-specific ones that the wrapper does not know.
- Only `solve` is supported: the integrator interface (`init`, `step!`, ...) throws an error.

# Solution
A regular `ODESolution` with units: `sol.u` holds `CollectionVector`s, `sol.t` and `sol(t)`
take units. The raw solution is `sol.original`; `sol.k` is `nothing`.

!!! note
    Requires SciMLBase to be loaded (e.g. through `using OrdinaryDiffEq`).
"""
function cv_wrapper end
