using Unitful: ustrip, unit

"""
    CollectionVector{T, S, D, E} <: AbstractVector{E}

A structured state vector with flat, contiguous, unitless storage of eltype `T`
and compile-time shape `S` (field names, slot ranges, and field types). `E` is the
promoted type (`promote_type`) of the per-field element types `elementtype(T, field_type)`,
and is determined by `T` and `S`.

Elements are unitful: both flat indexing and property access attach the unit of
the field that owns the element, and both assignment forms convert into it or
throw. Flat indexing counts elements: a complex element is one element, although it
occupies two storage slots. The plain numbers live behind [`rawdata`](@ref).

```julia
julia> using HeterogeneousArrays, Unitful

julia> x = CollectionVector(θ = 0.1u"rad", pos = [1.0, 2.0]u"m");

julia> x.θ            # unit re-attached at compile time, zero cost
0.1 rad

julia> x[2]           # flat index, unit of the owning field
1.0 m

julia> rawdata(x)     # the unitless storage
3-element Vector{Float64}:
 0.1
 1.0
 2.0

julia> x.pos[1] = 50.0u"cm"; x.pos[1]   # unit-checked, converting assignment
0.5 m

julia> x.θ = 1.0u"m"  # wrong dimension
ERROR: DimensionError: ...
```

Construct from a `NamedTuple` of unitful scalars/arrays. Array fields with mixed units of
the same dimension are converted to the unit of their first element.
"""
struct CollectionVector{T, S, D <: AbstractVector{T}, E} <: AbstractVector{E}
    data::D

    function CollectionVector{T, S, D, E}(data) where {T, S, D, E}
        # Fields are accessed through a `reinterpret` view over the storage vector, which
        # supports isbits number type (e.g. Float64, Float32, Int, ForwardDiff.Dual, etc
        # but not something like BigFloat).
        isbitstype(T) || throw(ArgumentError(
            "CollectionVector storage type must be an isbits number type, got $T"))
        # Check that every field elementtype is made only of `T` values, and that `data` has
        # as many slots as the shape `S` needs.
        checklayouts(T, S)
        length(data) == shape_length(T, S) || throw(DimensionMismatch(
            "Data length $(length(data)) does not match shape length $(shape_length(T, S))"))
        return new{T, S, D, E}(data)
    end
end

## Element type compatibility API
# What the container needs to know about an element type `Q`
#   is_storable(Q)        -> Bool          opt-in gate; false by default, true for supported types
#   rawtype(Q)            -> Type          plain isbits number type stored for a `Q` (storage vector eltype)
#   field_type(q)         -> isbits value  what identifies the field's elements once the raw
#                                          number is removed (a unit, `nothing`, ...); goes into `S`
#   elementtype(T, ft)    -> Type          element type seen through the container. Elements are
#                                          read and written by reinterpreting their slots in the
#                                          storage vector, so every real-number component of this
#                                          type must be a `T` (see `haslayout`)
#   slot_tolerances(ft, tol) -> element    (optional) meaning of a plain real `abstol` in the
#                                          solver wrapper, for a field of type `ft` whose
#                                          element takes several slots
# A value `q` is stored as `convert(elementtype(T, ft), q)`: this must succeed for every value
# that belongs in the field and throw for any other.

@inline is_storable(::Type) = false
function field_type end
function elementtype end

# Plain real numbers: no unit. Field type set to `nothing`.
@inline is_storable(::Type{<:Real}) = true
@inline rawtype(::Type{Q}) where {Q <: Real} = Q
@inline field_type(::Real) = nothing
@inline elementtype(::Type{T}, ::Nothing) where {T} = T

# Unitful quantities: the field type is the unit.
@inline is_storable(::Type{<:Unitful.AbstractQuantity{<:Real}}) = true
@inline rawtype(::Type{Q}) where {Q <: Unitful.AbstractQuantity} = Unitful.numtype(Q)
@inline field_type(q::Unitful.AbstractQuantity) = unit(q)
@inline function elementtype(::Type{T}, u::U) where {T, U <: Unitful.Units}
    Unitful.Quantity{T, Unitful.dimension(u), U}
end

# Complex numbers and complex quantities: two real slots per element, so the storage stays
# real (solvers and ForwardDiff only ever see reals; the RHS sees `Complex{T}` or a
# `Quantity{Complex{T}}` through the reinterpret view). The field type wraps the field type
# shared by the real and imaginary parts: `ComplexField(nothing)` or `ComplexField(unit)`.
struct ComplexField{FT}
    ft::FT
end
@inline is_storable(::Type{<:Complex{<:Real}}) = true
@inline is_storable(::Type{<:Unitful.AbstractQuantity{<:Complex{<:Real}}}) = true
@inline rawtype(::Type{Complex{T}}) where {T} = T # storage eltype is the real part type
@inline rawtype(::Type{<:Unitful.AbstractQuantity{Complex{T}}}) where {T} = T
@inline field_type(::Complex) = ComplexField(nothing)
@inline field_type(q::Unitful.AbstractQuantity{<:Complex}) = ComplexField(unit(q))
@inline elementtype(::Type{T}, cf::ComplexField) where {T} = elementtype(Complex{T}, cf.ft)

# Constructor helpers built on the API
firstelem(v::AbstractArray) = first(v)
firstelem(v) = v
fieldlen(v::AbstractArray) = length(v)
fieldlen(v) = 1

# Conversion of a single element between its value and its raw number, for field types
# whose elements occupy one slot (`slotcount(T, ft) == 1`). The solver wrapper uses these
# for the time, which is a scalar outside any CollectionVector and so has no field view
# to convert through.
# `stripelement` gives the raw number of type `T` of `q` stored in field type `ft`
# (throws if `q` does not belong in that field, like if it has a wrong unit).
# `attachelement` is the inverse: it takes the storage type from `x`, which may be any
# slot type (e.g. a ForwardDiff.Dual).
stripelement(::Type{T}, ft, q) where {T} = reinterpret(T, convert(elementtype(T, ft), q))
attachelement(ft, x) = reinterpret(elementtype(typeof(x), ft), x)

# `slot_tolerances(ft, tol)` turns the absolute tolerance `tol` given for one element of a
# field of type `ft` into one tolerance per storage slot. The result has the element type of
# the field, and each of its slots holds the tolerance of that slot: for a complex field,
# `slot_tolerances(ft, 1e-6)` is `1e-6 + 1e-6im`. The solver wrapper calls this for the
# fields whose element takes several slots. An element that takes one slot has one
# tolerance, which is stored with `convert` like any value of the field.
# A tolerance that is already an element of the field is returned as is. A plain real number
# is rejected unless a method below says how it is distributed over the slots: `convert`
# to the element type does not answer that (`convert(ComplexF64, 1e-6)` is `1e-6 + 0.0im`).
slot_tolerances(ft, tol) = tol
function slot_tolerances(ft, tol::Real)
    throw(ArgumentError(
        "the tolerance $tol is a plain real number, and an element of a field of type $ft " *
        "takes several storage slots. Give the tolerance as an element of the field, or " *
        "define `HeterogeneousArrays.slot_tolerances(::$(typeof(ft)), tol::Real)`."))
end
# Complex fields: a real tolerance applies to the real and the imaginary part.
slot_tolerances(::ComplexField, tol::Real) = tol * (1 + im)
slot_tolerances(::ComplexField, tol::Unitful.AbstractQuantity{<:Real}) = tol * (1 + im)

# The gate: check if the element type of this field is supported
function checkelement(name, v)
    unsupported(Q) = ArgumentError(
        "Field '$name' has element type $Q, which CollectionVector does not support. " *
        "Extend `HeterogeneousArrays.is_storable`, `rawtype`, `field_type` and `elementtype` " *
        "for it, and make sure `convert` into its element type works.")
    if v isa AbstractArray && !isconcretetype(eltype(v))
        # Abstract eltype (e.g. `Vector{Any}`): check all elements
        for x in v
            is_storable(typeof(x)) || throw(unsupported(typeof(x)))
        end
    else
        # Concrete eltype: check only the first
        Q = typeof(firstelem(v))
        is_storable(Q) || throw(unsupported(Q))
    end
    return nothing
end

# Storage type contributed by a field.
# Promoted over all elements if not concrete.
function fieldrawtype(v::AbstractArray)
    Q = eltype(v)
    isconcretetype(Q) && return rawtype(Q)
    return mapreduce(x -> rawtype(typeof(x)), promote_type, v)
end
fieldrawtype(v) = rawtype(typeof(v))

# A reinterpret view over an element's slots is valid when every real-number component of the
# element type is `T`. The element then occupies `slotcount(T, ft)` slots with no padding.
checklayouts(::Type{T}, S::NamedTuple) where {T} = checklayouts(T, keys(S), values(S))
function checklayouts(::Type{T}, names::Tuple, specs::Tuple) where {T}
    _, ft = first(specs)
    checklayout(first(names), T, ft)
    return checklayouts(T, Base.tail(names), Base.tail(specs))
end
checklayouts(::Type{T}, ::Tuple{}, ::Tuple{}) where {T} = nothing

function checklayout(name, ::Type{T}, ft) where {T}
    Q = elementtype(T, ft)
    haslayout(T, Q) || throw(ArgumentError(
        "Field '$name': elements of type $Q do not have the memory layout of consecutive $T " *
        "slots. Their components are $(componenttypes(Q)), and all must be $T"))
    return nothing
end

haslayout(::Type{T}, ::Type{Q}) where {T, Q} = all(C -> C === T, componenttypes(Q))

# Components are found by descending into struct fields, stopping at `Real` types
# and at types without fields.
componenttypes(::Type{Q}) where {Q <: Real} = (Q,)
function componenttypes(::Type{Q}) where {Q}
    isconcretetype(Q) && fieldcount(Q) > 0 || return (Q,)
    return concat_componenttypes(fieldtypes(Q))
end
function concat_componenttypes(ts::Tuple)
    (componenttypes(first(ts))..., concat_componenttypes(Base.tail(ts))...)
end
concat_componenttypes(::Tuple{}) = ()

# Store `q` as element `j` of the field view `fv` (`nothing` for a scalar field), rethrowing
# any conversion error with the field name and position.
function storeelement!(fv, name, j, ft, q)
    try
        fv[something(j, 1)] = q
    catch e
        where = j === nothing ? "value" : "element $j"
        throw(ArgumentError("Field '$name': $where is $q, which cannot be expressed in the " *
                            "field's type $ft (taken from the first element). Cause: $(sprint(showerror, e))"))
    end
    return nothing
end

## Constructor from a NamedTuple
function CollectionVector(nt::NamedTuple)
    # Check for empty fields and for unsupported element types, before anything else
    isempty(nt) && throw(ArgumentError("CollectionVector requires at least one field"))
    for (name, v) in pairs(nt)
        v isa AbstractArray && isempty(v) &&
            throw(ArgumentError("Field '$name' is an empty array. Empty fields are not supported"))
        checkelement(name, v)
    end
    # Storage type: promoted over all fields, must be isbits (checked again in the inner
    # constructor, but here the error comes before any conversion is attempted)
    T = promote_type(map(fieldrawtype, values(nt))...)
    isbitstype(T) || throw(ArgumentError(
        "CollectionVector storage type must be an isbits number type, got $T"))
    # The field type of a field is that of its first element; every other element is converted
    # into it or rejected with an error. An element occupies `slotcount(T, ft)` slots.
    fts = map(v -> field_type(firstelem(v)), values(nt))
    foreach((name, ft) -> checklayout(name, T, ft), keys(nt), fts)
    data = Vector{T}(undef, sum(map((v, ft) -> fieldlen(v) * slotcount(T, ft), values(nt), fts)))
    # Walk through the fields, record values in the storage vector (`data`) and their
    # slot/field type in a `specs` vector
    offset = 0
    specs = Any[]
    for (name, v, ft) in zip(keys(nt), values(nt), fts)
        k = slotcount(T, ft)
        if v isa AbstractArray
            r = (offset + 1):(offset + k * length(v))
            fv = fieldview(data, r, ft)
            for (j, q) in enumerate(v)
                storeelement!(fv, name, j, ft, q)
            end
            push!(specs, (r, ft))
            offset += k * length(v)
        else
            storeelement!(slotview(data, offset + 1, ft), name, nothing, ft, v)
            push!(specs, (offset + 1, ft))
            offset += k
        end
    end
    # Build the shape NamedTuple from the `specs` vector
    shape = NamedTuple{keys(nt)}(Tuple(specs))
    # Build the CollectionVector with the computed shape and storage vector
    return CollectionVector{T, shape, Vector{T}}(data)
end

# Convenience constructor from keyword arguments
CollectionVector(; kwargs...) = CollectionVector(NamedTuple(kwargs))

# Constructor that computes E from T and S
@inline function CollectionVector{T, S, D}(data) where {T, S, D}
    CollectionVector{T, S, D, eltypeof(T, S)}(data)
end
@inline eltypeof(::Type{T}, S::NamedTuple) where {T} = eltypeof(T, values(S))
@inline function eltypeof(::Type{T}, specs::Tuple) where {T}
    _, ft = first(specs)
    return promote_type(elementtype(T, ft), eltypeof(T, Base.tail(specs)))
end
@inline eltypeof(::Type{T}, ::Tuple{}) where {T} = Union{}
# Number of storage slots one element of field type `ft` occupies
@inline slotcount(::Type{T}, ft) where {T} = sizeof(elementtype(T, ft)) ÷ sizeof(T)

## Tooling to attach/detach units of a whole CollectionVector at once
"""
    rawdata(x) -> AbstractVector

Access the raw (unitless) storage of a `CollectionVector` (identity on other vectors).
"""
@inline rawdata(x::CollectionVector) = getfield(x, :data)
@inline rawdata(x::AbstractVector) = x

Unitful.ustrip(x::CollectionVector) = rawdata(x)

"""
    attach(S::NamedTuple, data::AbstractVector) -> CollectionVector

Wrap raw storage `data` with a shape parameter `S` to create a `CollectionVector`.
The shape parameter of an existing CollectionVector can be accessed with the
[`shapeof`](@ref) function.
"""
@inline function attach(S::NamedTuple, data::AbstractVector)
    CollectionVector{eltype(data), S, typeof(data)}(data)
end
# Number of storage slots the shape `S` spans. Done as a recursion over the spec tuple to
# keep things efficient (no runtime dispatch) with more than 32 fields.
@inline shape_length(::Type{T}, S::NamedTuple) where {T} = shape_length(T, values(S))
@inline function shape_length(::Type{T}, specs::Tuple) where {T}
    slot, ft = first(specs)
    return spec_len(T, slot, ft) + shape_length(T, Base.tail(specs))
end
@inline shape_length(::Type, ::Tuple{}) = 0
@inline spec_len(::Type, r::UnitRange{Int}, ft) = length(r)
@inline spec_len(::Type{T}, ::Int, ft) where {T} = slotcount(T, ft)

# Number of elements of the fields in `specs`, i.e. the length of the CollectionVector
@inline function elementcount(::Type{T}, specs::Tuple) where {T}
    slot, ft = first(specs)
    return fieldlength(T, slot, ft) + elementcount(T, Base.tail(specs))
end
@inline elementcount(::Type, ::Tuple{}) = 0
# Number of elements of one field
@inline fieldlength(::Type, ::Int, ft) = 1
@inline function fieldlength(::Type{T}, r::UnitRange{Int}, ft) where {T}
    length(r) ÷ slotcount(T, ft)
end

"""
    shapeof(x::CollectionVector) -> NamedTuple

The compile-time shape of a `CollectionVector`: a NamedTuple mapping field names to
`(slot, field type)`.
"""
@inline shapeof(::CollectionVector{T, S}) where {T, S} = S

## Tooling to access and modidy property/fields of a CollectionVector
# e.g. x.pos = [3.0, 4.0]u"cm"
# e.g. x.pos[1] = 1.0u"cm"
@inline Base.@constprop :aggressive function Base.getproperty(
        x::CollectionVector{T, S}, name::Symbol) where {T, S}
    slot, ft = fieldspec(S, name)
    return fieldview(getfield(x, :data), slot, ft)
end

# Helper to get the slot and field type of field `name`
@inline Base.@constprop :aggressive function fieldspec(S::NamedTuple, name::Symbol)
    haskey(S, name) ||
        throw(ArgumentError("CollectionVector has no field '$name'. Available fields: $(keys(S))"))
    return getfield(S, name)
end

# Scalar field: a value, the single element of the view over the field's slots.
@inline fieldview(data, i::Int, ft) = slotview(data, i, ft)[]
# Array field: the view over the field's slots.
@inline fieldview(data, r::UnitRange{Int}, ft) = slotview(data, r, ft)

"""
    slotview(x::CollectionVector, name::Symbol)
    slotview(data, slot, ft)

Writable view over the storage slots of field `name`, of element type `elementtype(T, ft)`.
For an array field this is the array that `getproperty` returns. For a scalar field it is a
one-element view, whose single element `getproperty` returns.

The view lets code that writes into a field (`materialize!`, `setindex!`) treat scalar and
array fields alike. The second form takes the field's slot (an `Int` or a `UnitRange`) and
field type from the shape.
"""
@inline Base.@constprop :aggressive function slotview(
        x::CollectionVector{T, S}, name::Symbol) where {T, S}
    slot, ft = fieldspec(S, name)
    return slotview(getfield(x, :data), slot, ft)
end
@inline function slotview(data, i::Int, ft)
    # `r` will almost spans one slot, but it can be two for a complex scalar
    r = i:(i + slotcount(eltype(data), ft) - 1)
    return slotview(data, r, ft)
end
# A plain-number field is just a view. Anything else is the same bytes reinterpreted as `Q`
# (which also handles multi-slot elements such as Complex).
@inline function slotview(data, r::UnitRange{Int}, ft)
    Q = elementtype(eltype(data), ft)
    v = view(data, r)
    Q === eltype(data) ? v : reinterpret(Q, v)
end

@inline Base.@constprop :aggressive function Base.setproperty!(
        x::CollectionVector{T, S}, name::Symbol, val) where {T, S}
    slot, ft = fieldspec(S, name)
    return setfield!(getfield(x, :data), slot, ft, val)
end
# Assignment writes through the reinterpreted view that `slotview` returns. Indexing into
# that view will convert the value to the element type or throw.
@inline function setfield!(data, i::Int, ft, val)
    slotview(data, i, ft)[] = val
    return val
end
@inline function setfield!(data, r::UnitRange{Int}, ft, val::AbstractArray)
    fv = slotview(data, r, ft)
    length(val) == length(fv) || throw(DimensionMismatch(
        "Cannot assign $(length(val)) elements to an array field of $(length(fv)) elements"))
    fv .= val
    return val
end
@inline function setfield!(data, r::UnitRange{Int}, u, val)
    throw(ArgumentError("Cannot assign a scalar to array field spanning $(r); assign elementwise or with an array"))
end

# `x.pos .= rhs` lowers to `Base.dotgetproperty(x, :pos)`. The slotview works for both
# scalar and array fields.
@inline Base.@constprop :aggressive function Base.dotgetproperty(x::CollectionVector, name::Symbol)
    slotview(x, name)
end

# For REPL tab completion of fields
Base.propertynames(::CollectionVector{T, S}) where {T, S} = keys(S)

"""
    NamedTuple(x::CollectionVector)

Materialize the unitful contents as a NamedTuple (scalar fields become
`Quantity`s, array fields become `Vector{Quantity}`s).

This makes a copy of the values, it is not a view into the CollectionVector storage.
"""
function Base.NamedTuple(x::CollectionVector{T, S}) where {T, S}
    map(((slot, ft),) -> materialize_field(getfield(x, :data), slot, ft), S)
end
materialize_field(data, i::Int, ft) = fieldview(data, i, ft)
materialize_field(data, r::UnitRange{Int}, ft) = collect(fieldview(data, r, ft))

## Tooling to index directly on CollectionVector
# e.g. x[2] = 50u"cm"
# Flat indexing counts elements across the fields in order: a scalar field is one element,
# an array field contributes its length, and a multi-slot element (e.g. a complex number)
# counts once. `x[i]` is the element with the field's element type.
# Note that if the index `i` is a runtime value, the compiler cannot know which field owns
# the element (and as such its type) and so the return type will be a Union of all the
# possible element types of the CollectionVector. If there are not too many of them (maximum
# 3 on Julia 1.13), the compiler will do some union splitting and produce specialized code
# for each possibility. But if there are more than that, it will widen the return type to
# an abstract type, which can then cause runtime dispatch if used in other functions.
# This is not a problem when indexing on fields.
@inline Base.size(x::CollectionVector{T, S}) where {T, S} = (elementcount(T, values(S)),)

@inline function Base.getindex(x::CollectionVector{T, S}, i::Int) where {T, S}
    return elementget(x, i, 0, values(S))
end

@inline function Base.setindex!(x::CollectionVector{T, S}, v, i::Int) where {T, S}
    elementset!(x, v, i, 0, values(S))
    return x
end

# Walk the fields, `offset` being the number of elements before the current field. The field
# with `offset < i <= offset + n` owns element `i`. An index that no field owns is out of
# bounds.
@inline function elementget(x, i, offset, specs::Tuple)
    data = getfield(x, :data)
    slot, ft = first(specs)
    n = fieldlength(eltype(data), slot, ft)
    offset < i <= offset + n && return elementof(data, slot, ft, i - offset)
    return elementget(x, i, offset + n, Base.tail(specs))
end
@inline elementget(x, i, offset, ::Tuple{}) = throw(BoundsError(x, i))
@inline elementof(data, slot::Int, ft, j) = fieldview(data, slot, ft)
@inline elementof(data, r::UnitRange{Int}, ft, j) = fieldview(data, r, ft)[j]

@inline function elementset!(x, v, i, offset, specs::Tuple)
    data = getfield(x, :data)
    slot, ft = first(specs)
    n = fieldlength(eltype(data), slot, ft)
    if offset < i <= offset + n
        slotview(data, slot, ft)[i - offset] = v
        return nothing
    end
    return elementset!(x, v, i, offset + n, Base.tail(specs))
end
@inline elementset!(x, v, i, offset, ::Tuple{}) = throw(BoundsError(x, i))

## Array interface
Base.copy(x::CollectionVector) = attach(shapeof(x), copy(rawdata(x)))
Base.zero(x::CollectionVector) = attach(shapeof(x), zero(rawdata(x)))
Base.similar(x::CollectionVector) = attach(shapeof(x), similar(rawdata(x)))
# Tell the compiler that the CollectionVector and its storage vector share the same memory,
# important for correct alias behavior in some cases of in-place broadcasting.
Base.dataids(x::CollectionVector) = Base.dataids(rawdata(x))

# Same shape: copy the storage directly.
function Base.copyto!(dest::CollectionVector{<:Any, S}, src::CollectionVector{
        <:Any, S}) where {S}
    copyto!(rawdata(dest), rawdata(src))
    return dest
end

# Different shapes: the fields names must match, must be of same length or type
# (scalar/array), but may differ in unit or element type as long as conversion is
# possible (e.g. 'ft' to 'm' or 'Int' to 'Float64').
function Base.copyto!(dest::CollectionVector{<:Any, S1}, src::CollectionVector{
        <:Any, S2}) where {S1, S2}
    keys(S1) == keys(S2) || throw(layoutmismatch("field names", S1, S2))
    names = valnames(Val(keys(S1)))
    checkfieldlayouts(Val(S1), Val(S2), names)
    return copyfields!(dest, src, names)
end
function layoutmismatch(what, S1, S2)
    return DimensionMismatch(
        "cannot copy between CollectionVectors with different $what: \n" *
        "destination shape: $S1 \n" *
        "source shape:      $S2")
end

# The field names `names` as a tuple of `Val`s. The loops over the fields of a
# CollectionVector recurse over such a tuple: inference widens a recursion that carries the
# names in a `Val{names}` from the third field on, but recursion over a tuple of `Val`s keeps
# things stable.
@inline function valnames(::Val{names}) where {names}
    ntuple(i -> Val(names[i]), Val(length(names)))
end

# Check that fields with the same names are of the same kind (scalar/array) and have the
# same length.
@inline function checkfieldlayouts(v1::Val, v2::Val, names::Tuple)
    checkfieldlayout(v1, v2, first(names))
    return checkfieldlayouts(v1, v2, Base.tail(names))
end
@inline function checkfieldlayout(::Val{S1}, ::Val{S2}, ::Val{name}) where {S1, S2, name}
    dest, _ = getfield(S1, name)
    src, _ = getfield(S2, name)
    (dest isa Int) == (src isa Int) ||
        throw(layoutmismatch("field kinds (scalar/array)", S1, S2))
    length(dest) == length(src) || throw(layoutmismatch("field lengths", S1, S2))
    return nothing
end
@inline checkfieldlayouts(::Val, ::Val, ::Tuple{}) = nothing

# copy field values field by field using the `setproperty!` interface
@inline function copyfields!(dest, src, names::Tuple)
    copyfield!(dest, src, first(names))
    return copyfields!(dest, src, Base.tail(names))
end
@inline function copyfield!(dest, src, ::Val{name}) where {name}
    setproperty!(dest, name, getproperty(src, name))
    return nothing
end
@inline copyfields!(dest, src, ::Tuple{}) = dest

# Redirect copy! to copyto!, to also get the shape error messages and unit conversion rather
# than the less informative errors about resize!
Base.copy!(dest::CollectionVector, src::CollectionVector) = copyto!(dest, src)

# Approximate equality is decided field by field, so `rtol` applies to each field on its own
# scale and fields with different but compatible units compare after conversion. A unitful
# `atol` only works when every field has that dimension. Vectors whose field names differ
# will return false.
function Base.isapprox(
        x::CollectionVector{<:Any, S1}, y::CollectionVector{
            <:Any, S2}; kwargs...) where {S1, S2}
    keys(S1) == keys(S2) || return false
    return fieldsapprox(x, y, valnames(Val(keys(S1))), NamedTuple(kwargs))
end
# The keyword arguments travel as one NamedTuple `kw`: splatting `kwargs...` through every
# level of the recursion allocates on Julia 1.10.
@inline function fieldsapprox(x, y, names::Tuple, kw)
    fieldapprox(x, y, first(names), kw) || return false
    return fieldsapprox(x, y, Base.tail(names), kw)
end
@inline function fieldapprox(x, y, ::Val{name}, kw) where {name}
    a, b = getproperty(x, name), getproperty(y, name)
    # A scalar field and an array field are never approximately equal.
    (a isa AbstractArray) == (b isa AbstractArray) || return false
    return isapprox(a, b; kw...)
end
@inline fieldsapprox(x, y, ::Tuple{}, kw) = true

## Display
function Base.summary(io::IO, x::CollectionVector{T, S}) where {T, S}
    print(io, length(x), "-element CollectionVector{", T,
        "} with fields ", keys(S))
end

function Base.show(io::IO, ::MIME"text/plain", x::CollectionVector{T, S}) where {T, S}
    summary(io, x)
    print(io, ":")
    ctx = IOContext(io, :limit => true, :compact => true)
    for name in keys(S)
        slot, ft = getfield(S, name)
        println(io)
        print(io, "  ", name, " = ")
        show_field(ctx, getfield(x, :data), slot, ft)
    end
end

show_field(io, data, i::Int, ft) = show(io, materialize_field(data, i, ft))
# Array fields with a unit: print the unit-free values with the unit once, avoiding the
# parametric eltype noise of Vector{Quantity{...}} display.
function show_field(io, data, r::UnitRange{Int}, ft::Unitful.Units)
    show(io, data[r])
    print(io, " ", ft)
end
function show_field(io, data, r::UnitRange{Int}, cf::ComplexField{<:Unitful.Units})
    show(io, collect(slotview(data, r, ComplexField(nothing))))
    print(io, " ", cf.ft)
end
show_field(io, data, r::UnitRange{Int}, ft) = show(io, materialize_field(data, r, ft))
