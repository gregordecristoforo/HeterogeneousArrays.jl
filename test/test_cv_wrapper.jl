using DifferentialEquations
using LSODA: lsoda
using ADTypes: AutoFiniteDiff
using ForwardDiff: ForwardDiff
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
    @testset "complex fields" begin
        # Plain complex field, unit-free time
        complex_rhs!(du, u, p, t) = (du.z = (-2 + 3im) * u.z; nothing)
        complex_rhs(u, p, t) = CollectionVector(z = (-2 + 3im) * u.z)
        z0 = 1.0 + 2.0im
        for rhs in (complex_rhs!, complex_rhs)
            f = rhs === complex_rhs! ? ODEFunction{true, SciMLBase.FullSpecialize}(rhs) : rhs
            prob_complex = ODEProblem(f, CollectionVector(z = z0), (0.0, 1.0))
            sol_complex = solve(prob_complex, cv_wrapper(Rodas5P()); reltol = 1e-9)
            @test sol_complex.retcode == ReturnCode.Success
            @test sol_complex.u[end].z ≈ z0 * exp(-2 + 3im) rtol = 1e-6
            @test sol_complex(0.5).z ≈ z0 * exp((-2 + 3im) * 0.5) rtol = 1e-6
            @test sol_complex(0.5, Val{1}).z ≈ (-2 + 3im) * z0 * exp((-2 + 3im) * 0.5) rtol = 1e-5
        end
        vector_rhs!(du, u, p, t) = (du.z .= (-2 + 3im) .* u.z; nothing)
        vector_f = ODEFunction{true, SciMLBase.FullSpecialize}(vector_rhs!)
        z0s = [z0, 3.0 - 4.0im]
        prob_vector = ODEProblem(vector_f, CollectionVector(z = z0s), (0.0, 1.0))
        sol_vector = solve(prob_vector, cv_wrapper(Rodas5P()); reltol = 1e-9)
        @test sol_vector.retcode == ReturnCode.Success
        @test sol_vector.u[end].z ≈ z0s .* exp(-2 + 3im) rtol = 1e-6
        # `idxs` picks whole complex elements
        @test sol_vector(0.5; idxs = 2) == sol_vector(0.5).z[2]
        # Plain complex field, unitful time: du.z is in s^-1
        rate!(du, u, p, t) = (du.z .= (-2 + 3im)u"s^-1" .* u.z; nothing)
        prob_rate = ODEProblem(rate!, CollectionVector(z = z0s), (0.0u"s", 1.0u"s"))
        sol_rate = solve(prob_rate, cv_wrapper(Rodas5P()); reltol = 1e-9)
        @test sol_rate.u[end].z ≈ z0s .* exp(-2 + 3im) rtol = 1e-6
        @test unit(sol_rate(0.5u"s", Val{1}).z[1]) == u"s^-1"
    end

    @testset "complex quantity fields" begin
        # z' = λz + μz², with z in m and t in s, has an exact solution
        p = (λ = (-1000.0 + 10.0im)u"s^-1", μ = (0.5 + 0.25im)u"m^-1*s^-1")
        z0 = (1.0 + 2.0im)u"m"
        function z_exact(t)
            e = exp(p.λ * t)
            return z0 * e / (1 - (p.μ / p.λ) * z0 * (e - 1))
        end
        seen = Set{Type}()  # types of `u.z` the right-hand side is called with
        function riccati!(du, u, p, t)
            push!(seen, typeof(u.z))
            du.z = p.λ * u.z + p.μ * u.z^2
            return nothing
        end
        riccati(u, p, t) = CollectionVector(z = p.λ * u.z + p.μ * u.z^2)
        tspan = (0.0u"s", 0.01u"s")
        tol = (z = 1e-10u"m",)
        dual_z = Unitful.Quantity{<:Complex{<:ForwardDiff.Dual}}
        for (alg, uses_duals) in ((Rodas5P(), true), (Rodas5P(autodiff = AutoFiniteDiff()), false))
            empty!(seen)
            prob = ODEProblem(riccati!, CollectionVector(z = z0), tspan, p)
            sol = solve(prob, cv_wrapper(alg); reltol = 1e-9, abstol = tol)
            @test sol.retcode == ReturnCode.Success
            @test abs(sol.u[end].z - z_exact(tspan[2])) < 1e-9u"m"
            # ForwardDiff differentiates through the complex quantity, finite differences not
            @test any(T -> T <: dual_z, seen) == uses_duals
            @test unit(sol(5u"ms").z) == u"m"
            @test unit(sol(5u"ms", Val{1}).z) == u"m/s"
            @test isapprox(sol(5u"ms").z, z_exact(5u"ms"); rtol = 1e-5)
            @test isapprox(sol(5u"ms", Val{1}).z, riccati(sol(5u"ms"), p, 5u"ms").z;
                rtol = 1e-3)
            prob_oop = ODEProblem(riccati, CollectionVector(z = z0), tspan, p)
            sol_oop = solve(prob_oop, cv_wrapper(alg); reltol = 1e-9, abstol = tol)
            @test abs(sol_oop.u[end].z - z_exact(tspan[2])) < 1e-9u"m"
        end
        # Array field
        riccati_vec!(du, u, p, t) = (du.z .= p.λ .* u.z .+ p.μ .* u.z .^ 2; nothing)
        prob_vec = ODEProblem(riccati_vec!, CollectionVector(z = [z0, z0]), tspan, p)
        sol_vec = solve(prob_vec, cv_wrapper(Rodas5P()); reltol = 1e-9,
            abstol = (z = [1e-10, 1e-10]u"m",))
        @test all(z -> abs(z - z_exact(tspan[2])) < 1e-9u"m", sol_vec.u[end].z)

        # Right-hand side that is not holomorphic: the Jacobian with respect to the real and
        # imaginary parts is not that of a complex derivative, and ForwardDiff must still get
        # it right
        function nonholo!(du, u, p, t)
            du.z = -1000u"s^-1" * u.z + 5u"s^-1" * conj(u.z) +
                   1im * 0.3u"m^-2*s^-1" * abs2(u.z) * u.z
            return nothing
        end
        prob_nh = ODEProblem(nonholo!, CollectionVector(z = z0), tspan)
        sols = [solve(prob_nh, cv_wrapper(alg); reltol = 1e-10, abstol = tol)
                for alg in (Rodas5P(), Rodas5P(autodiff = AutoFiniteDiff()), Tsit5())]
        @test all(sol -> sol.retcode == ReturnCode.Success, sols)
        @test abs(sols[1].u[end].z - sols[3].u[end].z) < 1e-9u"m"
        @test abs(sols[1].u[end].z - sols[2].u[end].z) < 1e-9u"m"
        Ext = Base.get_extension(HeterogeneousArrays, :HeterogeneousArraysSciMLBaseExt)
        SU = HeterogeneousArrays.shapeof(prob_nh.u0)
        rhs = Ext.RawRHS{true, SU, Ext.derivative_shape(SU, u"s"), typeof(nonholo!), u"s"}(
            nonholo!)
        x = [0.3, -0.7]
        J = ForwardDiff.jacobian((du, u) -> rhs(du, u, nothing, 0.0), similar(x), x)
        h = 1e-6
        J_fd = reduce(hcat, map(1:2) do j
            e = h * (1:2 .== j)
            dp, dm = similar(x), similar(x)
            rhs(dp, x .+ e, nothing, 0.0)
            rhs(dm, x .- e, nothing, 0.0)
            (dp .- dm) ./ 2h
        end)
        @test J ≈ J_fd rtol = 1e-6
    end

    @testset "complex abstol" begin
        Ext = Base.get_extension(HeterogeneousArrays, :HeterogeneousArraysSciMLBaseExt)
        U = CollectionVector(z = (1.0 + 2.0im)u"m", w = [1.0 + 0im, 2.0 + 0im], x = 1.0u"s")
        SU, raw = HeterogeneousArrays.shapeof(U), HeterogeneousArrays.rawdata(U)
        # A real tolerance applies to both parts of a complex field
        @test Ext.raw_abstol(SU, raw, (z = 1e-10u"m", w = [1e-3, 1e-4], x = 1e-6u"s")) ≈
              [1e-10, 1e-10, 1e-3, 1e-3, 1e-4, 1e-4, 1e-6]
        @test Ext.raw_abstol(SU, raw,
            CollectionVector(z = 1e-8u"cm", w = [1e-3, 1e-4], x = 1e-3u"ms")) ≈
              [1e-10, 1e-10, 1e-3, 1e-3, 1e-4, 1e-4, 1e-6]
        # A complex tolerance sets the parts separately
        @test Ext.raw_abstol(SU, raw,
            (z = (1e-8 + 2e-8im)u"cm", w = [1e-3 + 1e-2im, 1e-4 + 2e-4im], x = 1e-6u"s")) ≈
              [1e-10, 2e-10, 1e-3, 1e-2, 1e-4, 2e-4, 1e-6]
        @test_throws "has no unit" Ext.raw_abstol(SU, raw, 1e-6)
        @test_throws "different field names" Ext.raw_abstol(SU, raw, (z = 1e-10u"m",))
        @test_throws "different field lengths" Ext.raw_abstol(SU, raw,
            (z = 1e-10u"m", w = [1e-3], x = 1e-6u"s"))
        @test_throws Unitful.DimensionError Ext.raw_abstol(SU, raw,
            (z = 1e-10u"s", w = [1e-3, 1e-4], x = 1e-6u"s"))
    end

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
        @test sol.prob === prob
        @test sol.original isa SciMLBase.ODESolution
        @test sol.original.u[end] == HeterogeneousArrays.rawdata(sol.u[end])
        @test SciMLBase.successful_retcode(sol)
        @test sol[end] == sol.u[end] && length(sol) == 7
        @test size(Array(sol)) == (2, 7)
        @test [u for (u, t) in SciMLBase.tuples(sol)] == sol.u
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
        @test length(xs) == 2 && xs[2] isa CollectionVector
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
        @test_throws ArgumentError solve(prob, cv_wrapper(RK4()); dt = 1u"m")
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
        # arrive through a `Val`: with a runtime `Int` — or one captured as a closure
        # field, which is how the first version called `dunit` — the slots infer as `Any`.
        rt = only(Base.code_typed(Ext.derivative_shape, (typeof(SU), typeof(tu), Val{1})))[2]
        @test !occursin("Any", string(rt))       # every slot's type statically known
        @test occursin("FreeUnits", string(rt))  # and not just `Nothing` fallbacks
        rt_int = only(Base.code_typed(Ext.derivative_shape, (typeof(SU), typeof(tu), Int)))[2]
        @test occursin("Any", string(rt_int))    # honest: runtime `n` cannot be inferred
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
