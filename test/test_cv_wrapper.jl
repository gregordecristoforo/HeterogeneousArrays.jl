using DifferentialEquations
using OrdinaryDiffEqSDIRK: KenCarp4, TRBDF2, ImplicitEuler
using OrdinaryDiffEqLowOrderRK: RK4
using LSODA: lsoda
using ADTypes: AutoFiniteDiff
using SciMLBase: SciMLBase, ReturnCode

# Exponential decay N -> energy E, with an exact solution
function decay!(du, u, p, t)
    du.N = -p.k * u.N
    du.E = p.k * u.N * p.e
    return nothing
end
# Out-of-place, returning the derivative in other (compatible) units
function decay(u, p, t)
    CollectionVector(N = uconvert(u"mol/minute", -p.k * u.N), E = p.k * u.N * p.e)
end

@testset "cv_wrapper" begin
    u0 = CollectionVector(N = 1.0u"mol", E = 0.0u"J")
    p = (k = 1.0e-3u"s^-1", e = 5.0e4u"J/mol")
    tol = (N = 1.0e-10u"mol", E = 1.0e-5u"J")
    prob = ODEProblem(decay!, u0, (0.0u"s", 1.0u"hr"), p)
    N_exact(t) = exp(-uconvert(NoUnits, p.k * t)) * u0.N

    @testset "solvers ($(nameof(typeof(alg))))" for alg in (
        Tsit5(), Rodas5P(), FBDF(), KenCarp4(), TRBDF2(),
        Rosenbrock23(autodiff = AutoFiniteDiff()), ImplicitEuler())
        sol = solve(prob, cv_wrapper(alg); abstol = tol, reltol = 1e-8)
        @test sol.retcode == ReturnCode.Success
        @test eltype(sol.u) <: CollectionVector
        @test isconcretetype(eltype(sol.u))
        @test sol.t[end] ≈ 3600.0u"s"
        rtol = alg isa ImplicitEuler ? 1e-2 : 1e-5
        @test isapprox(sol.u[end].N, N_exact(1u"hr"); rtol)
        # Conservation: E = e * (N0 - N)
        @test isapprox(sol.u[end].E, p.e * (u0.N - sol.u[end].N); rtol)
    end

    # LSODA.jl overloads `__solve` directly and calls a C library, so this checks that the
    # wrapper works with solvers outside OrdinaryDiffEq. LSODA does not report `stats`.
    @testset "external __solve (LSODA)" begin
        sol = solve(prob, cv_wrapper(lsoda()); abstol = tol, reltol = 1e-8,
            saveat = 0u"minute":10u"minute":60u"minute")
        @test sol.retcode == ReturnCode.Success
        @test eltype(sol.u) <: CollectionVector
        @test isconcretetype(eltype(sol.u))
        @test sol.t ≈ (0:600:3600)u"s"
        @test isapprox(sol.u[end].N, N_exact(1u"hr"); rtol = 1e-5)
        @test isapprox(sol.u[end].E, p.e * (u0.N - sol.u[end].N); rtol = 1e-5)
        # out-of-place, tspan in hours
        prob_oop = ODEProblem(decay, u0, (0.0u"hr", 1.0u"hr"), p)
        sol = solve(prob_oop, cv_wrapper(lsoda()); abstol = tol, reltol = 1e-8)
        @test sol.t[end] ≈ 1.0u"hr"
        @test isapprox(sol.u[end].N, N_exact(1u"hr"); rtol = 1e-5)
        # LSODA's own interpolation is coarse: check that `sol(t)` matches it with units
        @test sol(30u"minute").N ≈ first(sol.original(0.5)) * u"mol"
        @test isapprox(sol(30u"minute").N, N_exact(30u"minute"); rtol = 1e-2)
    end

    @testset "default algorithm" begin
        sol = solve(prob, cv_wrapper(); abstol = tol)
        @test sol.retcode == ReturnCode.Success
    end

    @testset "solution" begin
        sol = solve(prob, cv_wrapper(Tsit5()); abstol = tol, reltol = 1e-10,
            saveat = 0u"minute":10u"minute":60u"minute")
        @test sol.t ≈ (0:600:3600)u"s"
        @test length(sol.u) == 7
        @test first(sol.u) == u0
        @test sol.stats.naccept > 0  # taken over from the raw solution
        # a regular ODESolution on the user's problem, so SciMLBase's interface works
        @test sol isa SciMLBase.ODESolution
        @test sol.prob.u0 === prob.u0 && sol.prob.f === prob.f && sol.prob.p === prob.p &&
              sol.prob.tspan == prob.tspan
        @test sol.original isa SciMLBase.ODESolution
        @test sol.original.u[end] == HeterogeneousArrays.rawdata(sol.u[end])
        @test SciMLBase.successful_retcode(sol)
        @test sol[:, end] == sol.u[end]
        @test size(Array(sol)) == (2, 7)
        # compact printing: the raw solution and its type are not shown
        str = sprint(show, MIME"text/plain"(), sol)
        @test startswith(str, "retcode: Success")
        @test !occursin("ODEProblem", str)
        # interpolation with a unitful time, and its derivative
        sol = solve(prob, cv_wrapper(Tsit5()); abstol = tol, reltol = 1e-10)
        x = sol(30u"minute")
        @test x isa CollectionVector
        @test isapprox(x.N, N_exact(30u"minute"); rtol = 1e-6)
        dx = sol(30u"minute", Val{1})
        @test unit(dx.N) == u"mol/s"
        @test isapprox(dx.N, -p.k * N_exact(30u"minute"); rtol = 1e-6)
        xs = sol([10u"minute", 20u"minute"])
        @test length(xs.u) == 2 && xs.u[2] isa CollectionVector
        @test_throws ArgumentError sol(1.0u"m")
        # single elements with idxs, as for an unwrapped solution
        @test sol(30u"minute"; idxs = 1) == x.N
        @test sol(30u"minute"; idxs = [1, 2]) == [x.N, x.E]
        @test sol(30u"minute", Val{1}; idxs = 1) == dx.N
        @test sol([10u"minute", 30u"minute"]; idxs = 1).u[2] == x.N
        @test_throws ArgumentError sol(similar(u0), 30u"minute")
    end

    @testset "time units" begin
        # tspan in hours, dt in seconds
        prob_hr = ODEProblem(decay!, u0, (0.0u"hr", 1.0u"hr"), p)
        sol = solve(prob_hr, cv_wrapper(RK4()); dt = 1u"s", adaptive = false)
        @test sol.stats.naccept == 3600
        @test sol.t[end] ≈ 1u"hr"
        @test isapprox(sol.u[end].N, N_exact(1u"hr"); rtol = 1e-8)
        @test_throws "`dt` is 1 m" solve(prob, cv_wrapper(RK4()); dt = 1u"m")
        @test_throws ArgumentError solve(prob, cv_wrapper(RK4()); dt = 1.0)
        @test_throws ArgumentError solve(prob, cv_wrapper(Tsit5()); abstol = tol,
            saveat = [1.0, 2.0])
        # unitless independent variable
        prob_nounit = ODEProblem((du, u, p, t) -> (du.x = -u.x; nothing),
            CollectionVector(x = 1.0u"m"), (0.0, 1.0))
        sol = solve(prob_nounit, cv_wrapper(Rodas5P()); abstol = (x = 1e-10u"m",))
        @test isapprox(sol.u[end].x, exp(-1.0)u"m"; rtol = 1e-5)
    end

    @testset "out-of-place" begin
        prob_oop = ODEProblem(decay, u0, (0.0u"s", 1.0u"hr"), p)
        sol = solve(prob_oop, cv_wrapper(Rodas5P()); abstol = tol, reltol = 1e-8)
        @test isapprox(sol.u[end].N, N_exact(1u"hr"); rtol = 1e-5)
        # derivative in exactly the du units: passes through instead of copying
        decay_strict(u, p, t) = CollectionVector(N = -p.k * u.N, E = p.k * u.N * p.e)
        prob_strict = ODEProblem(decay_strict, u0, (0.0u"s", 1.0u"hr"), p)
        sol = solve(prob_strict, cv_wrapper(Rodas5P()); abstol = tol, reltol = 1e-8)
        @test isapprox(sol.u[end].N, N_exact(1u"hr"); rtol = 1e-5)
        # moody RHS: the derivative in per-second and per-hour units, alternating by minute
        function decay_moody(u, p, t)
            dN, dE = -p.k * u.N, p.k * u.N * p.e
            per_hr = isodd(floor(Int, ustrip(u"minute", t)))
            CollectionVector(N = per_hr ? uconvert(u"mol/hr", dN) : dN,
                E = per_hr ? uconvert(u"J/hr", dE) : dE)
        end
        sol = solve(ODEProblem(decay_moody, u0, (0.0u"s", 1.0u"hr"), p),
            cv_wrapper(Rodas5P()); abstol = tol, reltol = 1e-8)
        @test eltype(sol.u) <: CollectionVector
        @test isconcretetype(eltype(sol.u))
        @test isapprox(sol.u[end].N, N_exact(1u"hr"); rtol = 1e-5)
    end

    @testset "derivative shape type stability" begin
        Ext = Base.get_extension(HeterogeneousArrays, :HeterogeneousArraysSciMLBaseExt)
        SU = HeterogeneousArrays.shapeof(u0)
        tu = u"s"
        # The unit of each slot depends on the *value* of `n` (as `tu^n`), so `n` must
        # arrive through a `Val`: with a runtime `Int` the slots infer as `Any`.
        rt = only(Base.code_typed(Ext.derivative_shape, (typeof(SU), typeof(tu), Val{1})))[2]
        @test !occursin("Any", string(rt))       # every slot's type statically known
        @test occursin("FreeUnits", string(rt))  # and not just `Nothing` fallbacks
        rt_int = only(Base.code_typed(Ext.derivative_shape, (typeof(SU), typeof(tu), Int)))[2]
        @test occursin("Any", string(rt_int))    # honest: runtime `n` cannot be inferred
    end

    @testset "derivative shapes" begin
        Ext = Base.get_extension(HeterogeneousArrays, :HeterogeneousArraysSciMLBaseExt)
        shape(; kw...) = HeterogeneousArrays.shapeof(CollectionVector(; kw...))
        ds(SU, tft, n) = Ext.derivative_shape(SU, tft, Val(n))
        # unitless state, unitless time
        @test ds(shape(x = 1.0), nothing, 0) == (x = (1, nothing),)
        @test ds(shape(x = 1.0), nothing, 2) == (x = (1, nothing),)
        # unitful state, unitless time
        @test ds(shape(x = 1.0u"m"), nothing, 1) == (x = (1, u"m"),)
        # unitless state, unitful time
        @test ds(shape(x = 1.0), u"s", 0) == (x = (1, nothing),)
        @test ds(shape(x = 1.0), u"s", 1) == (x = (1, u"s^-1"),)
        @test ds(shape(x = 1.0), u"s", 2) == (x = (1, u"s^-2"),)
        # unitful state, unitful time
        @test ds(shape(x = [1.0, 2.0]u"m"), u"s", 0) == (x = (1:2, u"m"),)
        @test ds(shape(x = [1.0, 2.0]u"m"), u"s", 1) == (x = (1:2, u"m/s"),)
        @test ds(shape(x = [1.0, 2.0]u"m"), u"s", 2) == (x = (1:2, u"m/s^2"),)
        # a time derivative of a time is dimensionless and stored as a plain number
        @test ds(shape(x = 1.0u"s"), u"s", 0) == (x = (1, u"s"),)
        @test ds(shape(x = 1.0u"s"), u"s", 1) == (x = (1, nothing),)
        @test ds(shape(x = 1.0u"s"), u"s", 2) == (x = (1, u"s^-1"),)
        # units are divided, not converted: s / hr is a unit of its own
        @test ds(shape(x = 1.0u"s"), u"hr", 1) == (x = (1, u"s/hr"),)
        # complex field: with a unitless time the derivative is complex too
        cfield = shape(z = 1.0 + 2.0im)
        @test ds(cfield, nothing, 1) == cfield
        # a complex quantity is not a storable element type, so this derivative is rejected
        @test_throws "cannot store" ds(cfield, u"s", 1)
    end

    @testset "complex field" begin
        decay_z!(du, u, p, t) = (du.z = -im * u.z; nothing)
        z0 = CollectionVector(z = 1.0 + 0.0im)
        sol = solve(ODEProblem(decay_z!, z0, (0.0, 1.0)), cv_wrapper(Tsit5()); reltol = 1e-10)
        @test sol.retcode == ReturnCode.Success
        @test sol.u[end].z ≈ exp(-im)
        @test sol(0.5).z ≈ exp(-0.5im)
        # a complex derivative per unitful time cannot be stored
        @test_throws "cannot store" solve(ODEProblem(decay_z!, z0, (0.0u"s", 1.0u"s")),
            cv_wrapper(Tsit5()))
    end

    @testset "abstol" begin
        ref = solve(prob, cv_wrapper(Tsit5()); abstol = tol).u[end]
        # same tolerance as a CollectionVector in other units
        cvtol = CollectionVector(N = 1.0e-7u"mmol", E = 1.0e-8u"kJ")
        @test solve(prob, cv_wrapper(Tsit5()); abstol = cvtol).u[end] ≈ ref
        # array field
        prob_arr = ODEProblem(
            (du, u, p, t) -> (du.x .= -u.x ./ u"s"; du.y = -u.y / u"s"; nothing),
            CollectionVector(x = [1.0, 2.0]u"m", y = 1.0u"K"), (0.0u"s", 1.0u"s"))
        sol = solve(prob_arr, cv_wrapper(Tsit5());
            abstol = (x = [1e-9, 1e-9]u"m", y = 1e-9u"K"))
        @test isapprox(sol.u[end].x, [1.0, 2.0]u"m" .* exp(-1); rtol = 1e-5)
        # unitless abstol is rejected with a helpful message
        err = try
            solve(prob, cv_wrapper(Tsit5()); abstol = 1e-6)
        catch e
            e
        end
        @test err isa ArgumentError && occursin("has no unit", err.msg)
        # wrong dimension or missing fields
        @test_throws Exception solve(prob, cv_wrapper(Tsit5());
            abstol = (N = 1e-6u"mol", E = 1u"m"))
        @test_throws Exception solve(prob, cv_wrapper(Tsit5()); abstol = (N = 1e-6u"mol",))
    end

    @testset "unit checking in the RHS" begin
        bad!(du, u, p, t) = (du.N = -p.k * u.N; du.E = p.k * u.N; nothing)
        prob_bad = ODEProblem(bad!, u0, (0.0u"s", 1.0u"hr"), p)
        @test_throws Unitful.DimensionError solve(prob_bad, cv_wrapper(Rodas5P()); abstol = tol)
    end

    @testset "unsupported" begin
        @test_throws ArgumentError solve(prob, cv_wrapper(Tsit5()); abstol = tol,
            callback = DiscreteCallback((u, t, i) -> false, i -> nothing))
        hv_prob = ODEProblem((du, u, p, t) -> (du .= -u ./ u"s"; nothing),
            HeterogeneousVector(x = 1.0u"m"), (0.0u"s", 1.0u"s"))
        @test_throws ArgumentError solve(hv_prob, cv_wrapper(Tsit5()))
        @test_throws ArgumentError init(prob, cv_wrapper(Tsit5()))
    end

    @testset "no allocations in the wrapped RHS" begin
        Ext = Base.get_extension(HeterogeneousArrays, :HeterogeneousArraysSciMLBaseExt)
        SU = HeterogeneousArrays.shapeof(u0)
        tu = u"s"
        rhs = Ext.RawRHS{true, SU, Ext.derivative_shape(SU, tu), typeof(decay!), tu}(decay!)
        u = copy(HeterogeneousArrays.rawdata(u0))
        du = similar(u)
        rhs(du, u, p, 1.0)
        @test (@allocated rhs(du, u, p, 1.0)) == 0
        @test du ≈ [-1e-3, 50.0]
        ud = ForwardDiff.Dual.(u, 1.0)
        dud = similar(ud)
        rhs(dud, ud, p, 1.0)
        @test (@allocated rhs(dud, ud, p, 1.0)) == 0
        # out-of-place pass-through: with the du shape and units already exact, f's own
        # storage goes to the solver without a copy
        ret = CollectionVector(N = 1.0u"mol/s", E = 2.0u"J/s")
        fstrict = (u, p, t) -> ret
        rhs_oop = Ext.RawRHS{false, SU, Ext.derivative_shape(SU, tu), typeof(fstrict), tu}(
            fstrict)
        @test rhs_oop(u, p, 1.0) === HeterogeneousArrays.rawdata(ret)
    end
end
