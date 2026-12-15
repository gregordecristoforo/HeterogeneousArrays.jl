module HeterogeneousArraysSciMLBaseExt

# Implementation of `cv_wrapper` (documented in src/solver_wrapper.jl).
#
# `solve(prob, cv_wrapper(alg); kwargs...)` dispatches to the `solve` method below. There we
#   1. build the same problem on the unitless storage `rawdata(u0)`, with times in the unit
#      of `tspan`, and an ODE function (`RawRHS`) that re-attaches the units before calling
#      the user's function,
#   2. `solve` that plain-Vector problem with the wrapped algorithm, so the algorithm gets
#      the same preparation and checks as without the wrapper (and Jacobian-based solvers
#      work),
#   3. return the solution with the units attached again: an `ODESolution` on the user's
#      problem, interpolated through `CVInterpolation`.
#
# Notation:
# SU = shape of u (`shapeof(u0)`: field names, storage slots and field types),
# SD = shape of du (field types of u divided by the field type of time),
# tft = field type of the time (`field_type(t)`: its unit, or `nothing` for a plain number).

using HeterogeneousArrays: HeterogeneousArrays, CollectionVector, rawdata,
                           attach, shapeof, is_storable, rawtype, field_type, elementtype,
                           slotcount, stripelement, attachelement, slot_tolerances
using LinearAlgebra: UniformScaling, isdiag
using SciMLBase: SciMLBase
using Unitful: Unitful

## The wrapper type: only marks "solve on the raw storage" and holds the real algorithm
## (`nothing` = default algorithm).

struct CVWrapper{A} <: SciMLBase.AbstractODEAlgorithm
    alg::A
end
HeterogeneousArrays.cv_wrapper(alg = nothing) = CVWrapper(alg)

# Print as the call the user wrote, `cv_wrapper(Rodas5P(...))`, instead of the internal type
# name. Adds a `show` method for CVWrapper only; nothing else is affected.
Base.show(io::IO, w::CVWrapper) = print(io, "cv_wrapper(", something(w.alg, ""), ")")

# Algorithm traits are those of the wrapped algorithm. `solve` never asks the wrapper (it
# only asks the wrapped algorithm, about the raw problem). These serve code that inspects
# `sol.alg`. Traits owned by solver packages (e.g. OrdinaryDiffEqCore's `isfsal`) are not
# covered: query them on `sol.alg.alg`.
for trait in (:isautodifferentiable, :forwarddiffs_model, :forwarddiffs_model_time,
    :forwarddiff_chunksize, :allows_arbitrary_number_types, :allowscomplex, :isadaptive,
    :isdiscrete, :has_global_error, :has_lazy_interpolation, :alg_order,
    :allows_late_binding_tstops)
    @eval SciMLBase.$trait(w::CVWrapper) = SciMLBase.$trait(w.alg)
end

## Field types of the time and of the derivatives

# The time is stored like a single-slot element (a real number or a real quantity), so it
# converts to and from its raw number with `stripelement`/`attachelement`.
function time_field_type(t)
    is_storable(typeof(t)) && slotcount(float(rawtype(typeof(t))), field_type(t)) == 1 ||
        throw(ArgumentError("cv_wrapper: the time must be a real number or a real " *
                            "quantity, got $t of type $(typeof(t))"))
    return field_type(t)
end

# Shape of the n-th time derivative of u: same slots, the field type of each element divided
# by that of the time, n times. The result type of `^n` depends on the value of `n`, so `n`
# enters through a `Val` and the whole map is computed at compile time.
derivative_shape(SU, tft, n = 1) = derivative_shape(SU, tft, Val(n))
function derivative_shape(SU, tft, ::Val{n}) where {n}
    map(((slot, ft),) -> (slot, derivative_field_type(ft, tft, Val(n))), SU)
end
# The field type is that of an element divided by a time to the n-th power. The number type
# used for the division (`Float64`) does not affect the resulting field type. A
# dimensionless result is a plain number (`nothing`), as in the constructor.
function derivative_field_type(ft, tft, ::Val{n}) where {n}
    q = oneunit(elementtype(Float64, ft)) / oneunit(elementtype(Float64, tft))^n
    is_storable(typeof(q)) || throw(ArgumentError(
        "cv_wrapper: a field of type $ft has a time derivative of type $(typeof(q)), " *
        "which CollectionVector cannot store"))
    return field_type(q)
end

# A time (or collection of times) as plain floating-point number(s) in the field type `tft`
# of `tspan`. `name` is the keyword argument, for the error message.
function strip_time(tft, x, name)
    try
        return stripelement(float(rawtype(typeof(x))), tft, x)
    catch e
        throw(ArgumentError("cv_wrapper: `$name` is $x, which cannot be converted to " *
                            "the time of `tspan` (unit: $(something(tft, "none"))). " *
                            "Cause: $(sprint(showerror, e))"))
    end
end
function strip_time(tft, x::Union{AbstractArray, Tuple}, name)
    map(xi -> strip_time(tft, xi, name), x)
end
strip_time(tft, ::Nothing, name) = nothing

## The ODE function on raw storage
#
# Callable struct with the shapes and the field type of the time as type parameters, so
# `attach` is resolved at compile time: wrapping the solver's arrays costs nothing and
# allocates nothing, and this also works for ForwardDiff.Dual arrays (autodiff Jacobians)

struct RawRHS{IIP, SU, SD, F, TU} <: Function
    f::F    # the user's ODE function
end

# In-place: the user writes into a unitful view of the solver's `du`. Compatible units are
# converted on assignment, a wrong dimension throws a DimensionError.
function (r::RawRHS{true, SU, SD, F, TU})(du, u, p, t) where {SU, SD, F, TU}
    r.f(attach(SD, du), attach(SU, u), p, attachelement(TU, t))
    return nothing
end
# Out-of-place: the result goes through `raw_result` with the shape SD.
function (r::RawRHS{false, SU, SD, F, TU})(u, p, t) where {SU, SD, F, TU}
    return raw_result(SD, r.f(attach(SU, u), p, attachelement(TU, t)), u)
end

# Converts `y`, the CollectionVector returned by an out-of-place user function, to the raw
# vector the solver expects: shape `S`, same array type as the solver's array `like`.
# `y`'s own storage is returned when it already has that shape and array type. Otherwise
# `y` is copied into a new vector of shape `S`, which converts the units and throws if the
# fields do not match.
function raw_result(S, y, like)
    y isa CollectionVector || throw(ArgumentError(
        "cv_wrapper: an out-of-place function returned a $(typeof(y)); it must return a " *
        "CollectionVector"))
    data = rawdata(y)
    shapeof(y) == S && typeof(data) === typeof(like) && return data
    out = attach(S, similar(like))
    copyto!(out, y)
    return rawdata(out)
end

## Wrapper for other user functions on raw storage
# For things like `tgrad`, `jvp`, `isoutofdomain`, which are called by the solver with the
# raw storage but call a user's function with units.
#
# `RawFunction{N, ARGS, RET, TU}(f)` is called by the solver with `N` raw arguments and calls
# `f` with each argument converted as `ARGS` (an `N`-tuple):
#     a shape (NamedTuple)  --> wrap as a CollectionVector with that shape
#     TimeArg()             --> attach the field_type `TU` of `tspan`
#     PassArg()             --> unchanged (e.g. parameters, raw matrices)
# and converts `f`'s result as `RET`:
#     Discard()             --> `nothing` is returned (in-place functions)
#     PassArg()             --> returned unchanged (raw matrices, Bool, String, ...)
#     a shape (NamedTuple)  --> convert to raw storage with `raw_result`
#
# The conversions are type parameters, so they are resolved at compile time.
# Actual recipes/tables (ARGS and RET) for each function are defined further down.

struct TimeArg end
struct PassArg end
struct Discard end

struct RawFunction{N, ARGS, RET, TU, F} <: Function
    f::F
end
function RawFunction{N, ARGS, RET, TU}(f) where {N, ARGS, RET, TU}
    return RawFunction{N, ARGS, RET, TU, typeof(f)}(f)
end

raw_function(::Nothing, args, ret, tft) = nothing
raw_function(f, args, ret, tft) = RawFunction{length(args), args, ret, tft}(f)

@inline attach_arg(S::NamedTuple, tft, x) = attach(S, x)
@inline attach_arg(::TimeArg, tft, x) = attachelement(tft, x)
@inline attach_arg(::PassArg, tft, x) = x

@inline raw_return(::Discard, y, x1) = nothing
@inline raw_return(::PassArg, y, x1) = y
@inline raw_return(S::NamedTuple, y, x1) = raw_result(S, y, x1)

# The recipe `ARGS` must reach `attach` as a compile-time constant, since the shape decides
# the type of the CollectionVector. Must be inlined.
@inline attach_args(tft, ::Tuple{}, ::Tuple{}) = ()
@inline function attach_args(tft, specs::Tuple, xs::Tuple)
    return (attach_arg(first(specs), tft, first(xs)),
        attach_args(tft, Base.tail(specs), Base.tail(xs))...)
end

@inline function call_attached(
        a::RawFunction{N, ARGS, RET, TU}, x1, xs...) where {N, ARGS, RET, TU}
    return raw_return(RET, a.f(attach_args(TU, ARGS, (x1, xs...))...), x1)
end

# One method per number of arguments: SciMLBase tells in-place from out-of-place functions
# by the number of arguments of their methods.
(a::RawFunction{3})(x1, x2, x3) = call_attached(a, x1, x2, x3)
(a::RawFunction{4})(x1, x2, x3, x4) = call_attached(a, x1, x2, x3, x4)
(a::RawFunction{5})(x1, x2, x3, x4, x5) = call_attached(a, x1, x2, x3, x4, x5)

## The fields of the ODEFunction
#
# Every field of SciMLBase's ODEFunction is listed here, as one of
#   Wrap()          a function of the state and time (gets a `RawFunction`)
#   Pass()          acts on the raw storage slots and is passed on unchanged
#   Refuse()        not supported: setting it throws
# A field missing from this list makes `solve` throw, so that a field added to ODEFunction
# is never dropped silently.

struct Wrap end
struct Pass end
struct Refuse end

const ODEFUNCTION_FIELDS = (
    f = Wrap(),
    mass_matrix = Pass(),
    analytic = Refuse(),            # its error metrics combines fields of different units
    tgrad = Wrap(),
    jac = Refuse(),                 # refused until we have a unit-aware matrix type
    jvp = Wrap(),
    vjp = Refuse(),                 # not implemented for now
    jac_prototype = Pass(),
    sparsity = Pass(),
    Wfact = Refuse(),               # a matrix mixing units, as `jac`
    Wfact_t = Refuse(),             # a matrix mixing units, as `jac`
    W_prototype = Pass(),
    paramjac = Refuse(),            # a matrix mixing units, as `jac`
    vjp_p = Refuse(),               # not implemented for now, like `vjp`
    observed = Refuse(),            # related to symbolic modelling, not supported
    colorvec = Pass(),
    sys = Refuse(),                 # related to symbolic modelling, not supported
    initialization_data = Refuse(), # related to symbolic modelling, not supported
    nlstep_data = Refuse()          # related to symbolic modelling, not supported
)

# `n` is the number of raw storage slots of u0.
function check_fields(f::SciMLBase.ODEFunction, n)
    unknown = setdiff(fieldnames(typeof(f)), keys(ODEFUNCTION_FIELDS))
    isempty(unknown) || throw(ArgumentError(
        "cv_wrapper does not know the ODEFunction field(s) $(Tuple(unknown)), so it " *
        "cannot tell whether they need units"))
    # Pass-through fields first: SciMLBase sets `jac` itself when `jac_prototype` is a
    # SciMLOperator, and the error must name the field the user set.
    for (name, kind) in pairs(ODEFUNCTION_FIELDS)
        kind isa Pass && check_field(kind, f, name, n)
    end
    for (name, kind) in pairs(ODEFUNCTION_FIELDS)
        kind isa Pass || check_field(kind, f, name, n)
    end
    check_mass_matrix(f.mass_matrix)
    return nothing
end
check_field(::Wrap, f, name, n) = nothing
function check_field(::Refuse, f, name, n)
    # An unset field is `nothing`, except `observed`, which holds a default function.
    isset = name === :observed ? SciMLBase.has_observed(f) : getfield(f, name) !== nothing
    isset &&
        throw(ArgumentError("cv_wrapper: the ODEFunction field `$name` is not supported"))
    return nothing
end
# Pass-through fields act on the raw storage slots (a complex element takes two).
function check_field(::Pass, f, name, n)
    value = getfield(f, name)
    value isa SciMLBase.AbstractSciMLOperator && throw(ArgumentError(
        "cv_wrapper does not support a SciMLOperator as the ODEFunction field `$name`: " *
        "its update functions would be called with the solver's raw values, without units"))
    value isa AbstractMatrix && size(value) != (n, n) &&
        throw(DimensionMismatch(
            "cv_wrapper: the ODEFunction field `$name` has size $(size(value)), but u0 has " *
            "$n raw storage slots (a complex element takes two), so it must be $n×$n"))
    value isa AbstractVector && length(value) != n &&
        throw(DimensionMismatch(
            "cv_wrapper: the ODEFunction field `$name` has length $(length(value)), but u0 " *
            "has $n raw storage slots (a complex element takes two)"))
    return nothing
end

# The mass matrix `M` in `M*du = f` holds plain numbers and acts on the raw storage slots.
# The entry [i, j] multiplies du[j] in the row whose right-hand side has the unit of du[i],
# so it is in the unit of u[i] over the unit of u[j].
# On the diagonal, this is a plain number independent of the units of u0.
# Off the diagonal it is not in general, and until we have a unit aware matrix type we just
# refuse nonzero off-diagonal entries
function check_mass_matrix(M)
    throw(ArgumentError("cv_wrapper: the `mass_matrix` must be a matrix or a multiple " *
                        "of `I`, got a $(typeof(M))"))
end
function check_mass_matrix(M::AbstractMatrix)
    check_mass_eltype(eltype(M))
    isdiag(M) && return nothing
    for I in findall(!iszero, M)
        i, j = Tuple(I)
        i == j && continue
        throw(ArgumentError(
            "cv_wrapper: the `mass_matrix` has a nonzero entry [$i, $j] off the diagonal. " *
            "Only a diagonal mass matrix is supported: an off-diagonal entry would be in " *
            "the unit of one field over that of another, which a matrix of plain numbers " *
            "cannot express."))
    end
    return nothing
end
# When no `mass_matrix` arg is passed, SciMLBase sets it to `I`, which is of `UniformScaling`
# type which is NOT an `AbstractMatrix`, so we need a separate method for it.
check_mass_matrix(M::UniformScaling) = check_mass_eltype(eltype(M))
function check_mass_eltype(T)
    T <: Real || throw(ArgumentError(
        "cv_wrapper: the `mass_matrix` has elements of type $T, but it must hold plain " *
        "real numbers. Check that they do not carry units."))
    return nothing
end

# The ODEFunction on raw storage.
# SD2 is the shape of the second time derivative of u (for `tgrad`).
function raw_odefunction(f::SciMLBase.ODEFunction, SU, SD, tft, iip, n)
    check_fields(f, n)
    SD2 = derivative_shape(SU, tft, 2)
    rhs = RawRHS{iip, SU, SD, typeof(f.f), tft}(f.f)
    # A `jac` writing plain numbers into the solver's matrix would be
    #   in-place:      raw_function(f.jac, (PassArg(), SU, PassArg(), TimeArg()), Discard(), tft)
    #   out-of-place:  raw_function(f.jac, (SU, PassArg(), TimeArg()), PassArg(), tft)
    tgrad, jvp = if iip
        (raw_function(f.tgrad, (SD2, SU, PassArg(), TimeArg()), Discard(), tft),
            raw_function(f.jvp, (SD, SU, SU, PassArg(), TimeArg()), Discard(), tft))
    else
        (raw_function(f.tgrad, (SU, PassArg(), TimeArg()), SD2, tft),
            raw_function(f.jvp, (SU, SU, PassArg(), TimeArg()), SD, tft))
    end
    return SciMLBase.ODEFunction{iip, SciMLBase.specialization(f)}(rhs;
        mass_matrix = f.mass_matrix, tgrad, jvp,
        jac_prototype = f.jac_prototype, sparsity = f.sparsity,
        W_prototype = f.W_prototype, colorvec = f.colorvec)
end

## Translating the problem and the keyword arguments

# Every keyword argument of `solve` is in exactly one of these groups. Any other keyword
# throws, so that a keyword whose value lives in state space never reaches the solver
# without units.
#
# Translated: times, tolerances (`raw_abstol`, `raw_reltol`), and functions of the state
# and time.
const TIME_KWARGS = (:dt, :dtmin, :dtmax, :saveat, :tstops, :d_discontinuities)
# Called with (u, p, t) or (dt, u, p, t): `u` gets the shape `SU` of u0, `dt` and `t` the
# unit of `tspan`.
function function_kwargs(SU)
    return (isoutofdomain = (SU, PassArg(), TimeArg()),
        unstable_check = (TimeArg(), SU, PassArg(), TimeArg()),
        progress_message = (TimeArg(), SU, PassArg(), TimeArg()))
end
# Refused, with the reason.
const REFUSED_KWARGS = (
    step_limiter = "it would be called with the raw integrator, without units",
    stage_limiter = "it would be called with the solver's raw values, without units",
    save_idxs = "it indexes the raw storage. Index the solution (`sol(t; idxs)`, " *
                "`sol.u[i].name`) instead"
)
# Passed on unchanged: they involve neither the state nor the time. `internalnorm(x, t)` is
# among them because its arguments have no single unit: it gets raw numbers and the raw time.
const PASSED_KWARGS = (
    :dense, :save_everystep, :save_on, :save_start, :save_end, :save_discretes,
    :initialize_save, :adaptive, :force_dtmin, :controller, :failfactor, :calck,
    :maxiters, :maxtime, :internalnorm, :verbose, :merge_callbacks, :progress,
    :progress_steps, :progress_name, :progress_id, :timeseries_errors, :dense_errors,
    :calculate_error, :wrap, :initializealg, :alg_hints, :kwargshandle, :sensealg,
    :advance_to_tstop, :stop_at_next_tstop, :resume_dt_after_tstop, :alias, :alias_u0
)

# abstol per field, as raw numbers in the units of u0. A NamedTuple or CollectionVector is
# copied field by field into the shape of u0 (`copyto!` converts units and checks that the
# fields match). A plain number is rejected: its unit would be ambiguous.
function raw_abstol(SU, u0raw, tol)
    tol isa Real && throw(ArgumentError(
        "cv_wrapper: `abstol = $tol` has no unit. Give it per field with units, as a " *
        "NamedTuple like `(x = 1e-6u\"m\", v = 1e-6u\"m/s\")` or a CollectionVector."))
    tol isa CollectionVector && (tol = NamedTuple(tol))
    tol isa NamedTuple || throw(ArgumentError(
        "cv_wrapper: `abstol` must be given per field, as a NamedTuple or a " *
        "CollectionVector with the fields of u0; got a $(typeof(tol))"))
    out = attach(SU, similar(u0raw))
    copyto!(out, CollectionVector(field_tolerances(eltype(u0raw), SU, tol)))
    return rawdata(out)
end
# reltol is dimensionless and applies to every storage slot.
function raw_reltol(tol)
    tol isa Real || throw(ArgumentError(
        "cv_wrapper: `reltol` must be a plain real number, got $tol of type $(typeof(tol))"))
    return tol
end

# The tolerance of each field of `tol` as an element (or an array of elements) of that field
# in `SU`, where `T` is the type of the raw storage. An element that takes one slot has one
# tolerance, which `copyto!` stores with `convert`. An element that takes several slots has
# one tolerance per slot, as defined by `slot_tolerances`.
function field_tolerances(::Type{T}, SU, tol::NamedTuple) where {T}
    vals = map(keys(tol), values(tol)) do name, v
        haskey(SU, name) || return v
        _, ft = getfield(SU, name)
        slotcount(T, ft) == 1 ? v : field_tolerances(ft, v)
    end
    return NamedTuple{keys(tol)}(vals)
end
field_tolerances(ft, v) = slot_tolerances(ft, v)
field_tolerances(ft, v::AbstractArray) = map(x -> slot_tolerances(ft, x), v)

function unsupported_kwarg_message(k)
    haskey(REFUSED_KWARGS, k) &&
        return "cv_wrapper does not support the keyword argument `$k`: " *
               getfield(REFUSED_KWARGS, k)
    return "cv_wrapper has not classified the keyword argument `$k`, so it cannot tell " *
           "whether its value needs units"
end

function raw_kwargs(SU, u0raw, tft; kwargs...)
    kw = Dict{Symbol, Any}(kwargs)
    # Callbacks would be called with the raw integrator (no units): refuse them for now.
    cb = get(kw, :callback, nothing)
    cb === nothing ||
        cb isa SciMLBase.CallbackSet &&
        isempty(cb.continuous_callbacks) &&
        isempty(cb.discrete_callbacks) ||
        throw(ArgumentError("cv_wrapper does not support callbacks yet"))
    # Not forwarded: some solvers (LSODA) reject any `callback` keyword, even an empty one.
    delete!(kw, :callback)
    funcs = function_kwargs(SU)
    for k in keys(kw)
        k in TIME_KWARGS || k in (:abstol, :reltol) || haskey(funcs, k) ||
            k in PASSED_KWARGS || throw(ArgumentError(unsupported_kwarg_message(k)))
    end
    for k in TIME_KWARGS
        haskey(kw, k) && (kw[k] = strip_time(tft, kw[k], k))
    end
    for (k, args) in pairs(funcs)
        haskey(kw, k) && (kw[k] = raw_function(kw[k], args, PassArg(), tft))
    end
    haskey(kw, :abstol) && (kw[:abstol] = raw_abstol(SU, u0raw, kw[:abstol]))
    haskey(kw, :reltol) && (kw[:reltol] = raw_reltol(kw[:reltol]))
    return NamedTuple(kw)
end

# The problem `prob` on the raw storage. `u0`, `p` and `tspan` replace those of the problem
# when given. The unit of time is then that of the given `tspan`. Returns the user's problem
# with these applied, the raw problem, the raw keyword arguments, the shape of u and the
# field type of the time.
function raw_problem(prob::SciMLBase.AbstractODEProblem;
        u0 = nothing, p = nothing, tspan = nothing, kwargs...)
    prob.f isa SciMLBase.ODEFunction || throw(ArgumentError(
        "cv_wrapper needs a problem with an ODEFunction, got a $(nameof(typeof(prob.f)))"))
    u0 === nothing || (prob = SciMLBase.remake(prob; u0))
    p === nothing || (prob = SciMLBase.remake(prob; p))
    tspan === nothing || (prob = SciMLBase.remake(prob; tspan))
    u0 = prob.u0
    u0 isa CollectionVector || throw(ArgumentError(
        "cv_wrapper needs a CollectionVector as u0, got a $(typeof(u0))"))
    SU = shapeof(u0)
    tft = time_field_type(first(prob.tspan))
    iip = SciMLBase.isinplace(prob)
    # Same problem on the raw storage. `p` is passed unchanged (the user's functions get
    # it as-is), and the specialization of the user's ODEFunction is kept.
    f = raw_odefunction(
        prob.f, SU, derivative_shape(SU, tft), tft, iip, length(rawdata(u0)))
    rawtspan = strip_time(tft, prob.tspan, :tspan)
    rawprob = SciMLBase.ODEProblem{iip}(f, copy(rawdata(u0)), rawtspan, prob.p)
    # Keyword arguments stored in the problem are translated together with those of the
    # call, which take precedence.
    rawkw = raw_kwargs(SU, rawprob.u0, tft; prob.kwargs..., kwargs...)
    return prob, rawprob, rawkw, SU, tft
end

# This is a method of `solve` and not of `__solve`: what DiffEqBase's `solve` does before
# `__solve` (wrapping the ODE function for the number types the algorithm will call it
# with, `prepare_alg`, checking the algorithm against the problem and the keyword arguments,
# choosing the default algorithm, etc.) must happen for the wrapped algorithm and the raw
# problem. We don't need it to work on the wrapper itself.
function SciMLBase.solve(prob::SciMLBase.AbstractODEProblem, w::CVWrapper, args...;
        kwargs...)
    prob, rawprob, rawkw, SU, tft = raw_problem(prob; kwargs...)
    alg = w.alg === nothing ? () : (w.alg,)
    rawsol = SciMLBase.solve(rawprob, alg..., args...; rawkw...)
    return SciMLBase.build_solution(rawsol, w, prob, SU, tft)
end

# The integrator interface (`init`, `step!`, ...) is not supported: it would need an
# integrator wrapper with units (also needed for callbacks).
function SciMLBase.init(::SciMLBase.AbstractODEProblem, ::CVWrapper, args...; kwargs...)
    throw(ArgumentError("cv_wrapper supports `solve` only; the integrator interface " *
                        "(`init`, `step!`, ...) is not implemented yet"))
end

## The solution with units
#
# A regular `ODESolution` on the user's problem, built like OrdinaryDiffEq builds its own.
# `sol.u` are views over the raw states, `sol.original` is the raw solution, and `sol.k` is
# `nothing` (stage units depend on the solver). `CVInterpolation` handles the units in `sol(t)`.

struct CVInterpolation{SU, TU, R} <: SciMLBase.AbstractDiffEqInterpolation
    raw::R  # the raw solution
end
CVInterpolation(raw, SU, tft) = CVInterpolation{SU, tft, typeof(raw)}(raw)

SciMLBase.interp_summary(ci::CVInterpolation) = SciMLBase.interp_summary(ci.raw.interp)

# `sol(t, Val{n}; idxs)` lands here: u(t), or its n-th derivative, with the field types
# given by `derivative_shape`.
# `idxs` (an index or a vector of indices) picks elements of that state.
function (ci::CVInterpolation{SU, TU})(t::Number, idxs, ::Type{Val{n}}, p,
        continuity) where {SU, TU, n}
    x = ci.raw(strip_time(TU, t, :t), Val{n}; continuity)
    u = attach(derivative_shape(SU, TU, Val(n)), x)
    return idxs === nothing ? u : u[idxs]
end
function (ci::CVInterpolation)(t::AbstractVector{<:Number}, idxs, deriv, p, continuity)
    return SciMLBase.DiffEqArray([ci(ti, idxs, deriv, p, continuity) for ti in t], t)
end
function (ci::CVInterpolation)(v, t, idxs, deriv, p, continuity)
    throw(ArgumentError("cv_wrapper: in-place interpolation `sol(v, t)` is not supported"))
end

function SciMLBase.build_solution(rawsol::SciMLBase.AbstractODESolution, w::CVWrapper,
        prob::SciMLBase.AbstractODEProblem, SU, tft)
    u = [attach(SU, x) for x in rawsol.u]
    t = map(x -> attachelement(tft, x), rawsol.t)
    # we wrap `rawsol.alg` instead of using `w.alg`, as in specific cases (e.g. user gave
    # `cv_wrapper() and `solve` chose a default algorithm), `rawsol.alg` is different from
    # what was passing (e.g. in the same example w.alg would be `nothing`)
    return SciMLBase.build_solution(prob, CVWrapper(rawsol.alg), t, u;
        interp = CVInterpolation(rawsol, SU, tft), dense = rawsol.dense,
        alg_choice = rawsol.alg_choice, calculate_error = false, stats = rawsol.stats,
        retcode = rawsol.retcode, original = rawsol)
end

end # module
