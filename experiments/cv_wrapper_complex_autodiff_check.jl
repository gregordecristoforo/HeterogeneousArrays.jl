# Check ForwardDiff through a complex quantity field of a CollectionVector and cv_wrapper.
#
# Run from the repository root with:
#   julia --project=examples experiments/cv_wrapper_complex_autodiff_check.jl
#
# z = x + iy occupies two real storage slots. ForwardDiff differentiates those real slots,
# while the ODE operates on a quantity whose value is a Complex{Dual}. For this holomorphic
# ODE, its real Jacobian can be checked against the known scalar complex derivative.

using HeterogeneousArrays, Unitful
using HeterogeneousArrays: rawdata
using ForwardDiff: ForwardDiff, Dual
using ADTypes: AutoFiniteDiff
import DifferentialEquations as DE

# A nonlinear holomorphic ODE with a rapidly decaying transient: z' = λz + μz², with z in
# metres and t in seconds.
p = (λ = (-1000.0 + 10.0im)u"s^-1", μ = (0.5 + 0.25im)u"m^-1*s^-1")
tspan = (0.0u"s", 0.01u"s")
u0 = CollectionVector(z = (1.0 + 2.0im)u"m")

# The storage is a plain real vector: real part, imaginary part. The unit is not stored.
@assert rawdata(u0) == [1.0, 2.0]
@assert eltype(rawdata(u0)) == Float64

# If f'(z) = a + ib, its Jacobian with respect to (real(z), imag(z)) has this form.
# The entries are in s^-1.
function exact_jacobian(z, p)
    derivative = ustrip(u"s^-1", p.λ + 2 * p.μ * z)
    a, b = real(derivative), imag(derivative)
    return [a -b; b a]
end

# One row per storage slot, one column per ForwardDiff partial.
function partials_matrix(x)
    [ForwardDiff.partials(xi, j) for xi in x, j in 1:ForwardDiff.npartials(first(x))]
end

# What the right-hand side observes when it is called with Dual-valued states.
calls = (dual = Ref(0), seeded = falses(2), max_jacobian_error = Ref(0.0))
function rhs!(du, u, p, t)
    du.z = p.λ * u.z + p.μ * u.z^2
    U, DU = rawdata(u), rawdata(du)
    if eltype(U) <: Dual
        calls.dual[] += 1
        @assert u.z isa Unitful.Quantity{<:Complex{<:Dual}}
        @assert du.z isa Unitful.Quantity{<:Complex{<:Dual}}
        Pu, Pdu = partials_matrix(U), partials_matrix(DU)
        # Which of the two slots (real part, imaginary part) carry a nonzero partial
        calls.seeded .|= vec(any(!iszero, Pu; dims = 2))
        z = complex(ForwardDiff.value.(U)...) * u"m"
        J = exact_jacobian(z, p)
        # Chain rule: the partials of du must be J times the partials of u
        err = maximum(abs, Pdu - J * Pu) / maximum(abs, J)
        calls.max_jacobian_error[] = max(calls.max_jacobian_error[], err)
    end
    return nothing
end

# Exact solution of z' = λz + μz².
e = exp(p.λ * tspan[2])
z_exact = u0.z * e / (1 - (p.μ / p.λ) * u0.z * (e - 1))
println("Holomorphic ODE: z' = λz + μz²")
println("Initial real storage: ", rawdata(u0))
println("Complex derivative at z0: ", p.λ + 2 * p.μ * u0.z)
println("Corresponding real Jacobian (in s^-1):\n", exact_jacobian(u0.z, p))
println()

prob = DE.ODEProblem(rhs!, u0, tspan, p)
for (name, alg, uses_duals) in (("ForwardDiff", DE.Rodas5P(), true),
    ("finite differences", DE.Rodas5P(autodiff = AutoFiniteDiff()), false))
    calls.dual[], calls.max_jacobian_error[] = 0, 0.0
    calls.seeded .= false
    sol = DE.solve(prob, cv_wrapper(alg); reltol = 1e-9, abstol = (z = 1e-10u"m",))
    @assert sol.retcode == DE.ReturnCode.Success "$name: solve failed"
    solution_error = abs(sol.u[end].z - z_exact)
    @assert solution_error < 1e-9u"m" "$name: solution differs from the exact complex solution"
    if uses_duals
        @assert calls.dual[] > 0 "$name: no Dual state reached the ODE"
        @assert all(calls.seeded) "$name: not all real and imaginary coordinates were differentiated"
        @assert calls.max_jacobian_error[] < 1e-12 "$name: Jacobian partials differ from the analytic result"
    else
        @assert calls.dual[] == 0 "$name: finite differences unexpectedly used Duals"
    end
    println(name, ": Dual state calls=", calls.dual[],
        ", Jacobian relative error=", uses_duals ? calls.max_jacobian_error[] : "n/a",
        ", solution error=", solution_error)
end
println("All checks passed.")
