module HeterogeneousArraysSciMLBaseExt

# Implementation of `cv_wrapper` (documented in src/solver_wrapper.jl).
#
# `solve(prob, cv_wrapper(alg); kwargs...)` runs DiffEqBase's normal `solve` checks and then
# calls `SciMLBase.__solve(prob, ::CVWrapper; kwargs...)` below. There we
#   1. build the same problem on the unitless storage `rawdata(u0)`, with times in the unit
#      of `tspan`, and an ODE function (`RawRHS`) that re-attaches the units before calling
#      the user's function,
#   2. solve that plain-Vector problem with the wrapped algorithm (so Jacobian-based solvers
#      work),
#   3. return the solution with the units attached again: an `ODESolution` on the user's
#      problem, interpolated through `CVInterpolation`.
#
# Notation:
# SU = shape of u (`shapeof(u0)`: field names, storage slots and field types),
# SD = shape of du (field types of u divided by the field type of time),
# tft = field type of the time (`field_type(t)`: its unit, or `nothing` for a plain number).

using HeterogeneousArrays: HeterogeneousArrays, CollectionVector, ComplexField, rawdata,
                           attach, shapeof, is_storable, rawtype, field_type, elementtype,
                           slotcount, stripelement, attachelement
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

# DiffEqBase checks these traits on the unitful problem before calling `__solve`:
# without `allows_arbitrary_number_types` it would reject the Quantity `tspan`, and without
# `allowscomplex` it would reject a CollectionVector with a complex field (complex `eltype`).
# The wrapped algorithm only sees the real storage.
SciMLBase.allows_arbitrary_number_types(::CVWrapper) = true
SciMLBase.allowscomplex(::CVWrapper) = true
SciMLBase.isadaptive(w::CVWrapper) = w.alg === nothing || SciMLBase.isadaptive(w.alg)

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
# Out-of-place: pass through f's own storage when it already has the shape and units of SD;
# otherwise copy into SD, which converts units and checks the fields. Pass-through is what a
# plain out-of-place function already promises (fresh vector per call, solver owns it).
function (r::RawRHS{false, SU, SD, F, TU})(u, p, t) where {SU, SD, F, TU}
    du = r.f(attach(SU, u), p, attachelement(TU, t))
    data = rawdata(du)
    if shapeof(du) == SD && typeof(data) === typeof(u)
        return data  # f's own storage is already what the solver expects
    end
    out = attach(SD, similar(u))
    copyto!(out, du)
    return rawdata(out)
end

## Translating the problem and the keyword arguments

const TIME_KWARGS = (:dt, :dtmin, :dtmax, :saveat, :tstops, :d_discontinuities)

# abstol per field, as raw numbers in the units of u0. A NamedTuple or CollectionVector is
# copied field by field into the shape of u0 (`copyto!` converts units and checks that the
# fields match). A plain number is rejected: its unit would be ambiguous.
function raw_abstol(SU, u0raw, tol)
    tol isa Real && throw(ArgumentError(
        "cv_wrapper: `abstol = $tol` has no unit. Give it per field with units, as a " *
        "NamedTuple like `(x = 1e-6u\"m\", v = 1e-6u\"m/s\")` or a CollectionVector."))
    tol isa CollectionVector && (tol = NamedTuple(tol))
    tol isa NamedTuple && (tol = CollectionVector(complex_tolerances(SU, tol)))
    out = attach(SU, similar(u0raw))
    copyto!(out, tol)
    return rawdata(out)
end

# A complex field stores the real and the imaginary part in separate slots, each with its
# own tolerance. A real tolerance for a complex field (a field of `SU` with a `ComplexField`
# field type) applies to both parts, and a complex tolerance applies separately.
function complex_tolerances(SU, tol::NamedTuple)
    vals = map(keys(tol), values(tol)) do name, v
        haskey(SU, name) && getfield(SU, name)[2] isa ComplexField ? bothparts(v) : v
    end
    return NamedTuple{keys(tol)}(vals)
end
bothparts(v::AbstractArray) = map(bothparts, v)
bothparts(v::Union{Real, Unitful.AbstractQuantity{<:Real}}) = v * (1 + im)
bothparts(v) = v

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
    for k in TIME_KWARGS
        haskey(kw, k) && (kw[k] = strip_time(tft, kw[k], k))
    end
    haskey(kw, :abstol) && (kw[:abstol] = raw_abstol(SU, u0raw, kw[:abstol]))
    return NamedTuple(kw)  # all other keyword arguments are passed on unchanged
end

function SciMLBase.__solve(prob::SciMLBase.AbstractODEProblem, w::CVWrapper, args...;
        kwargs...)
    prob.u0 isa CollectionVector || throw(ArgumentError(
        "cv_wrapper needs a CollectionVector as u0, got a $(typeof(prob.u0))"))
    SU = shapeof(prob.u0)
    tft = time_field_type(first(prob.tspan))
    iip = SciMLBase.isinplace(prob)
    # Same problem on the raw storage. `p` is passed unchanged (the user's function gets
    # it as-is), and the specialization of the user's ODEFunction is kept.
    rhs = RawRHS{iip, SU, derivative_shape(SU, tft), typeof(prob.f.f), tft}(prob.f.f)
    f = SciMLBase.ODEFunction{iip, SciMLBase.specialization(prob.f)}(rhs)
    tspan = strip_time(tft, prob.tspan, :tspan)
    rawprob = SciMLBase.ODEProblem{iip}(f, copy(rawdata(prob.u0)), tspan, prob.p)

    rawkw = raw_kwargs(SU, rawprob.u0, tft; kwargs...)
    rawsol = SciMLBase.__solve(rawprob, w.alg, args...; rawkw...)
    return SciMLBase.build_solution(rawsol, w, prob, SU, tft)
end

# The integrator interface (`init`, `step!`, ...) is not supported: it would need an
# integrator wrapper with units (also needed for callbacks). Without this method `init`
# would fall back to DiffEqBase's default and fail with an unrelated error.
function SciMLBase.__init(::SciMLBase.AbstractODEProblem, ::CVWrapper, args...; kwargs...)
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
    return SciMLBase.build_solution(prob, w, t, u;
        interp = CVInterpolation(rawsol, SU, tft), dense = rawsol.dense,
        alg_choice = rawsol.alg_choice, calculate_error = false, stats = rawsol.stats,
        retcode = rawsol.retcode, original = rawsol)
end

end # module
