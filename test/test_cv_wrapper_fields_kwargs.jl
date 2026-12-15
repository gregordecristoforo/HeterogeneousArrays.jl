using DifferentialEquations
using ForwardDiff: ForwardDiff
using LinearAlgebra: Diagonal, I
using SparseArrays: sparse
using SciMLBase: SciMLBase, ReturnCode

@testset "cv_wrapper: ODEFunction fields and keyword arguments" begin
    Ext = Base.get_extension(HeterogeneousArrays, :HeterogeneousArraysSciMLBaseExt)
    rawdata, shapeof = HeterogeneousArrays.rawdata, HeterogeneousArrays.shapeof

    # Exponential decay N -> energy E, with an exact solution
    function decay!(du, u, p, t)
        du.N = -p.k * u.N
        du.E = p.k * u.N * p.e
        return nothing
    end
    decay(u, p, t) = CollectionVector(N = -p.k * u.N, E = p.k * u.N * p.e)
    u0 = CollectionVector(N = 1.0u"mol", E = 0.0u"J")
    p = (k = 1.0e-3u"s^-1", e = 5.0e4u"J/mol")
    tol = (N = 1.0e-10u"mol", E = 1.0e-5u"J")
    tspan = (0.0u"s", 1.0u"hr")
    N_exact(t) = exp(-uconvert(NoUnits, p.k * t)) * u0.N
    # Raw Jacobian: rows du.N in mol/s, du.E in J/s; columns u.N in mol, u.E in J
    njac = Ref(0)
    function decay_jac!(J, u, p, t)
        njac[] += 1
        @assert u isa CollectionVector && unit(t) == u"s"
        J .= 0
        J[1, 1] = -ustrip(u"s^-1", p.k)
        J[2, 1] = ustrip(u"J/(mol*s)", p.k * p.e)
        return nothing
    end
    decay_jac(u, p, t) = (J = zeros(2, 2); decay_jac!(J, u, p, t); J)

    @testset "every ODEFunction field is classified" begin
        @test Set(fieldnames(SciMLBase.ODEFunction)) == Set(keys(Ext.ODEFUNCTION_FIELDS))
    end

    # TODO: uncomment the tests below once `jac` is supported (it is refused until there
    # is a matrix type that carries units). With such a matrix the entries are assigned with
    # their units, so also remove the `ustrip` calls in `decay_jac!` above and in `jac!`
    # below.
    #=
    @testset "jac" begin
        njac[] = 0
        prob = ODEProblem(ODEFunction(decay!; jac = decay_jac!), u0, tspan, p)
        sol = solve(prob, cv_wrapper(Rodas5P()); abstol = tol, reltol = 1e-8)
        @test sol.retcode == ReturnCode.Success
        @test njac[] > 0
        @test isapprox(sol.u[end].N, N_exact(1u"hr"); rtol = 1e-5)
    end

    @testset "jac, out-of-place" begin
        njac[] = 0
        prob = ODEProblem(ODEFunction(decay; jac = decay_jac), u0, tspan, p)
        sol = solve(prob, cv_wrapper(Rodas5P()); abstol = tol, reltol = 1e-8)
        @test njac[] > 0
        @test isapprox(sol.u[end].N, N_exact(1u"hr"); rtol = 1e-5)
    end

    @testset "jac with a complex field" begin
        # z' = λz: in the slots (re z, im z) the raw Jacobian is [re λ  -im λ; im λ  re λ]
        λ = (-2.0 + 30.0im)u"s^-1"
        nz = Ref(0)
        rhs!(du, u, p, t) = (du.z = λ * u.z; nothing)
        function jac!(J, u, p, t)
            nz[] += 1
            l = ustrip(u"s^-1", λ)
            J .= [real(l) -imag(l); imag(l) real(l)]
            return nothing
        end
        z0 = (1.0 + 2.0im)u"m"
        prob = ODEProblem(ODEFunction(rhs!; jac = jac!), CollectionVector(z = z0),
            (0.0u"s", 1.0u"s"))
        sol = solve(prob, cv_wrapper(Rodas5P()); abstol = (z = 1e-12u"m",), reltol = 1e-10)
        @test nz[] > 0
        @test abs(sol.u[end].z - z0 * exp(λ * 1u"s")) < 1e-8u"m"
    end
    =#

    @testset "jac_prototype, sparsity and colorvec" begin
        # A chain a -> b -> c: the Jacobian is lower bidiagonal
        k = (2.0u"s^-1", 0.5u"s^-1")
        chain!(du, u, p, t) = (du.a = -k[1] * u.a; du.b = k[1] * u.a - k[2] * u.b;
            du.c = k[2] * u.b; nothing)
        # TODO: once `jac` is supported, pass `jac = chain_jac!` to the ODEFunction below and
        # test `nj[] > 0` after the solve. With a matrix type that carries units, also remove
        # the `ustrip` and assign `k[1]` and `k[2]` directly.
        #=
        nj = Ref(0)
        function chain_jac!(J, u, p, t)
            nj[] += 1
            k1, k2 = ustrip.(u"s^-1", k)
            J[1, 1] = -k1
            J[2, 1] = k1
            J[2, 2] = -k2
            J[3, 2] = k2
            return nothing
        end
        =#
        pattern = sparse([1, 2, 2, 3], [1, 1, 2, 2], [1.0, 1.0, 1.0, 1.0], 3, 3)
        c0 = CollectionVector(a = 1.0u"mol", b = 0.0u"mol", c = 0.0u"mol")
        ctol = (a = 1e-12u"mol", b = 1e-12u"mol", c = 1e-12u"mol")
        f = ODEFunction(chain!; jac_prototype = pattern,
            sparsity = pattern, colorvec = [1, 2, 1])
        sol = solve(ODEProblem(f, c0, (0.0u"s", 3.0u"s")), cv_wrapper(Rodas5P());
            abstol = ctol, reltol = 1e-10)
        @test sol.retcode == ReturnCode.Success
        @test isapprox(sol.u[end].a, exp(-6.0)u"mol"; rtol = 1e-6)
        # The raw function keeps the prototype, the sparsity pattern and the coloring
        SU = shapeof(c0)
        rawf = Ext.raw_odefunction(f, SU, Ext.derivative_shape(SU, u"s"), u"s", true, 3)
        @test rawf.jac_prototype === f.jac_prototype && rawf.sparsity === f.sparsity &&
              rawf.colorvec === f.colorvec
        # A prototype that does not match the raw storage
        bad = ODEFunction(chain!; jac_prototype = sparse(Diagonal(ones(2))))
        @test_throws "must be 3×3" solve(ODEProblem(bad, c0, (0.0u"s", 3.0u"s")),
            cv_wrapper(Rodas5P()))
        bad = ODEFunction(chain!; jac_prototype = pattern, colorvec = [1, 2])
        @test_throws "`colorvec` has length 2" solve(
            ODEProblem(bad, c0, (0.0u"s", 3.0u"s")), cv_wrapper(Rodas5P()))
    end

    @testset "singular mass matrix (Robertson DAE)" begin
        # y1' = -k1 y1 + k2 y2 y3, y2' = k1 y1 - k2 y2 y3 - k3 y2², 0 = y1 + y2 + y3 - c0.
        # The algebraic row is written into du.y3, in mol/(L*s): the constraint is divided
        # by a time (any time: its value scales the residual, not the solution).
        k1, k2, k3 = 0.04u"s^-1", 1.0e4u"L/(mol*s)", 3.0e7u"L/(mol*s)"
        c0 = 1.0u"mol/L"
        function robertson!(du, u, p, t)
            du.y1 = -k1 * u.y1 + k2 * u.y2 * u.y3
            du.y2 = k1 * u.y1 - k2 * u.y2 * u.y3 - k3 * u.y2^2
            du.y3 = (u.y1 + u.y2 + u.y3 - c0) / 1u"s"
            return nothing
        end
        function robertson_raw!(du, u, p, t)
            du[1] = -0.04 * u[1] + 1.0e4 * u[2] * u[3]
            du[2] = 0.04 * u[1] - 1.0e4 * u[2] * u[3] - 3.0e7 * u[2]^2
            du[3] = u[1] + u[2] + u[3] - 1.0
            return nothing
        end
        M = Diagonal([1.0, 1.0, 0.0])
        y0 = CollectionVector(y1 = 1.0u"mol/L", y2 = 0.0u"mol/L", y3 = 0.0u"mol/L")
        prob = ODEProblem(ODEFunction(robertson!; mass_matrix = M), y0, (0.0u"s", 40.0u"s"))
        sol = solve(prob, cv_wrapper(Rodas5P()); reltol = 1e-8,
            abstol = (y1 = 1e-10u"mol/L", y2 = 1e-14u"mol/L", y3 = 1e-10u"mol/L"))
        reference = solve(
            ODEProblem(ODEFunction(robertson_raw!; mass_matrix = M),
                [1.0, 0.0, 0.0], (0.0, 40.0)),
            Rodas5P();
            reltol = 1e-8,
            abstol = [1e-10, 1e-14, 1e-10])
        @test sol.retcode == ReturnCode.Success
        @test rawdata(sol.u[end]) ≈ reference.u[end] rtol = 1e-6
        @test sol.u[end].y1 + sol.u[end].y2 + sol.u[end].y3 ≈ c0
        @test_throws "must be 3×3" solve(
            ODEProblem(ODEFunction(robertson!; mass_matrix = Diagonal([1.0, 0.0])), y0,
                (0.0u"s", 40.0u"s")), cv_wrapper(Rodas5P()))
    end

    @testset "non-diagonal mass matrix" begin
        y0 = CollectionVector(y1 = 1.0u"mol/L", y2 = 0.0u"mol/L", y3 = 2.0u"mmol/L")
        function rhs!(du, u, p, t)
            du.y1 = -p.k * u.y1
            du.y2 = p.k * u.y1
            du.y3 = -p.k * u.y3
            return nothing
        end
        solve_with(M) = solve(
            ODEProblem(ODEFunction(rhs!; mass_matrix = M), y0, (0.0u"s", 1.0u"s"),
                (k = 1.0u"s^-1",)),
            cv_wrapper(Rodas5P()))
        # Refused between fields of different units and of the same unit, dense and sparse
        M = [1.0 0 0; 0 1.0 0; 1.0 0 1.0]
        @test_throws "`mass_matrix` has a nonzero entry [3, 1] off the diagonal" solve_with(M)
        @test_throws "`mass_matrix` has a nonzero entry [3, 1] off the diagonal" solve_with(sparse(M))
        M = [1.0 1.0 0; 0 1.0 0; 0 0 1.0]
        @test_throws "`mass_matrix` has a nonzero entry [1, 2] off the diagonal" solve_with(M)
        # A diagonal matrix stored as a dense or sparse matrix is accepted
        for A in ([2.0 0 0; 0 1.0 0; 0 0 1.0], sparse(Diagonal([2.0, 1.0, 1.0])))
            sol = solve_with(A)
            @test sol.retcode == ReturnCode.Success
            @test isapprox(sol.u[end].y1, exp(-0.5)u"mol/L"; rtol = 1e-3)
        end
        # A multiple of `I`
        @test isapprox(solve_with(2.0 * I).u[end].y1, exp(-0.5)u"mol/L"; rtol = 1e-3)
        # Elements with units, and a value that is not a matrix
        @test_throws "it must hold plain real numbers" solve_with(
            Diagonal([2.0u"kg", 1.0u"kg", 1.0u"kg"]))
        @test_throws "it must hold plain real numbers" solve_with(2.0u"kg" * I)
        @test_throws "must be a matrix or a multiple of `I`" solve_with([1.0, 1.0, 1.0])
    end

    @testset "tgrad (non-autonomous)" begin
        # x' = -k x + a t, so ∂f/∂t = a, in m/s²
        q = (k = 2.0u"s^-1", a = 3.0u"m/s^2")
        x0 = 1.0u"m"
        forced!(du, u, p, t) = (du.x = -p.k * u.x + p.a * t; nothing)
        forced(u, p, t) = CollectionVector(x = -p.k * u.x + p.a * t)
        x_exact(t) = q.a / q.k * t - q.a / q.k^2 + (x0 + q.a / q.k^2) * exp(-q.k * t)
        nt = Ref(0)
        tgrad!(dT, u, p, t) = (nt[] += 1; dT.x = p.a; nothing)
        tgrad(u, p, t) = (nt[] += 1; CollectionVector(x = uconvert(u"m/minute^2", p.a)))
        for f in (ODEFunction(forced!; tgrad = tgrad!), ODEFunction(forced; tgrad))
            nt[] = 0
            prob = ODEProblem(f, CollectionVector(x = x0), (0.0u"s", 2.0u"s"), q)
            sol = solve(prob, cv_wrapper(Rodas5P()); abstol = (x = 1e-12u"m",),
                reltol = 1e-10)
            @test nt[] > 0
            @test isapprox(sol.u[end].x, x_exact(2.0u"s"); rtol = 1e-8)
        end
        # dT is unit-checked
        bad_tgrad!(dT, u, p, t) = (dT.x = p.a * 1u"s"; nothing)
        prob = ODEProblem(
            ODEFunction(forced!; tgrad = bad_tgrad!), CollectionVector(x = x0),
            (0.0u"s", 2.0u"s"), q)
        @test_throws Unitful.DimensionError solve(prob, cv_wrapper(Rodas5P());
            abstol = (x = 1e-12u"m",))
    end

    @testset "jvp" begin
        jvp!(Jv, v, u, p, t) = (Jv.N = -p.k * v.N; Jv.E = p.k * p.e * v.N; nothing)
        jvp(v, u, p, t) = CollectionVector(N = -p.k * v.N, E = p.k * p.e * v.N)
        SU = shapeof(u0)
        SD = Ext.derivative_shape(SU, u"s")
        v = [2.0, 7.0]
        for (iip, f) in ((true, ODEFunction(decay!; jvp = jvp!)),
            (false, ODEFunction(decay; jvp)))
            rawf = Ext.raw_odefunction(f, SU, SD, u"s", iip, 2)
            Jv = iip ? (out = zeros(2); rawf.jvp(out, v, rawdata(u0), p, 0.0); out) :
                 rawf.jvp(v, rawdata(u0), p, 0.0)
            @test Jv ≈ [-2.0e-3, 100.0]
        end
    end

    @testset "refused ODEFunction fields" begin
        f5(a, b, c, d, e) = nothing
        f3(a, b, c) = nothing
        for (name, value) in (:jac => decay_jac!, :analytic => f3, :vjp => f5,
            :paramjac => decay_jac!,
            :vjp_p => f5, :Wfact => f5, :Wfact_t => f5, :observed => f3)
            prob = ODEProblem(ODEFunction(decay!; name => value), u0, tspan, p)
            @test_throws "the ODEFunction field `$name` is not supported" solve(prob,
                cv_wrapper(Rodas5P()); abstol = tol)
        end
        prob = ODEProblem(ODEFunction(decay!; sys = SciMLBase.SymbolCache([:N, :E])),
            u0, tspan, p)
        @test_throws "the ODEFunction field `sys` is not supported" solve(prob,
            cv_wrapper(Rodas5P()); abstol = tol)
        # A SciMLOperator in a pass-through field
        op = SciMLBase.MatrixOperator(zeros(2, 2))
        prob = ODEProblem(ODEFunction(decay!; jac_prototype = op), u0, tspan, p)
        @test_throws "SciMLOperator as the ODEFunction field `jac_prototype`" solve(prob,
            cv_wrapper(Rodas5P()); abstol = tol)
    end

    prob = ODEProblem(decay!, u0, tspan, p)

    @testset "tspan, u0 and p keywords" begin
        sol = solve(prob, cv_wrapper(Tsit5()); abstol = tol, reltol = 1e-10,
            tspan = (0.0u"minute", 30.0u"minute"))
        @test sol.t[end] === 30.0u"minute"
        @test sol.prob.tspan == (0.0u"minute", 30.0u"minute")
        @test isapprox(sol.u[end].N, N_exact(30u"minute"); rtol = 1e-7)
        sol = solve(prob, cv_wrapper(Tsit5()); abstol = tol, reltol = 1e-10,
            u0 = CollectionVector(N = 2.0u"mol", E = 0.0u"J"), p = (
                k = 2.0e-3u"s^-1", e = p.e))
        @test sol.prob.u0.N == 2.0u"mol" && sol.prob.p.k == 2.0e-3u"s^-1"
        @test isapprox(sol.u[end].N, 2 * exp(-7.2)u"mol"; rtol = 1e-7)
        @test_throws "needs a CollectionVector as u0" solve(prob, cv_wrapper(Tsit5());
            u0 = [1.0, 0.0])
        # the time unit comes from `tspan`, so du.N must be in mol/m
        @test_throws Unitful.DimensionError solve(prob, cv_wrapper(Tsit5());
            tspan = (0.0u"m", 1.0u"m"))
    end

    @testset "reltol" begin
        for reltol in ([1e-6, 1e-6], (N = 1e-6, E = 1e-6), 1e-6u"m")
            @test_throws "`reltol` must be a plain real number" solve(prob,
                cv_wrapper(Tsit5()); abstol = tol, reltol)
        end
    end

    @testset "isoutofdomain" begin
        # x' = -1 m/s reaches x = 0 at t = 1 s. Rejecting negative states stops the solver
        # there. The comparison with 0 m only works if u.x has its unit.
        drain!(du, u, p, t) = (du.x = -1.0u"m/s"; nothing)
        dprob = ODEProblem(drain!, CollectionVector(x = 1.0u"m"), (0.0u"s", 2.0u"s"))
        ncalls = Ref(0)
        negative(u, p, t) = (ncalls[] += 1; @assert unit(t) == u"s"; u.x < 0u"m")
        free = solve(dprob, cv_wrapper(Tsit5()); abstol = (x = 1e-8u"m",))
        @test free.retcode == ReturnCode.Success
        @test free.u[end].x ≈ -1.0u"m"
        guarded = solve(dprob, cv_wrapper(Tsit5()); abstol = (x = 1e-8u"m",),
            isoutofdomain = negative)
        @test guarded.retcode != ReturnCode.Success
        @test ncalls[] > 0
        @test guarded.stats.nreject > 0
        @test all(u -> u.x >= 0u"m", guarded.u)
        @test guarded.t[end] ≈ 1.0u"s" rtol = 1e-6
    end

    @testset "unstable_check and progress_message" begin
        dts = Set{Type}()
        function half_gone(dt, u, p, t)
            push!(dts, typeof(dt))
            return u.N < 0.5u"mol"
        end
        sol = solve(prob, cv_wrapper(Tsit5()); abstol = tol, unstable_check = half_gone)
        @test sol.retcode == ReturnCode.Unstable
        @test log(2) / p.k <= sol.t[end] < 1u"hr"
        @test all(T -> T <: Unitful.Time, dts)
        message(dt, u, p, t) = "N = $(u.N) at $t (dt = $dt)"
        kw = Ext.raw_kwargs(shapeof(u0), rawdata(u0), u"s"; progress_message = message)
        @test kw.progress_message(2.0, [0.5, 1.0], p, 3.0) ==
              "N = 0.5 mol at 3.0 s (dt = 2.0 s)"
    end

    @testset "internalnorm" begin
        # Applied to raw numbers, with the raw time
        seen = Set{Type}()
        function norm_(x, t)
            push!(seen, typeof(x), typeof(t))
            return sqrt(sum(abs2, x) / length(x))
        end
        sol = solve(prob, cv_wrapper(Tsit5()); abstol = tol, internalnorm = norm_)
        @test sol.retcode == ReturnCode.Success
        @test seen ⊆ Set{Type}([Float64, Vector{Float64}])
    end

    @testset "passed and refused keywords" begin
        @test solve(prob, cv_wrapper(Tsit5()); abstol = tol, maxiters = 3).retcode ==
              ReturnCode.MaxIters
        sol = solve(prob, cv_wrapper(Tsit5()); abstol = tol, save_everystep = false,
            save_start = false, dense = false)
        @test length(sol.u) == 1
        @test_throws "does not support the keyword argument `step_limiter`" solve(prob,
            cv_wrapper(Tsit5()); abstol = tol, step_limiter = (u, integ, p, t) -> nothing)
        @test_throws "does not support the keyword argument `stage_limiter`" solve(prob,
            cv_wrapper(Tsit5()); abstol = tol, stage_limiter = (u, integ, p, t) -> nothing)
        @test_throws "does not support the keyword argument `save_idxs`" solve(prob,
            cv_wrapper(Tsit5()); abstol = tol, save_idxs = [1])
        @test_throws "has not classified the keyword argument `userdatum`" solve(prob,
            cv_wrapper(Tsit5()); abstol = tol, userdatum = 1)
        @test_throws "cannot be converted to the time of `tspan`" solve(
            prob, cv_wrapper(Tsit5());
            abstol = tol, tstops = (p, tspan) -> [tspan[2] / 2])
        # keyword arguments stored in the problem go through the same checks
        prob_kw = ODEProblem(decay!, u0, tspan, p; save_idxs = [1])
        @test_throws "`save_idxs`" solve(prob_kw, cv_wrapper(Tsit5()); abstol = tol)
        # and a keyword of the call replaces the same keyword stored in the problem
        prob_kw = ODEProblem(decay!, u0, tspan, p; abstol = tol, maxiters = 3)
        @test solve(prob_kw, cv_wrapper(Tsit5())).retcode == ReturnCode.MaxIters
        @test solve(prob_kw, cv_wrapper(Tsit5()); maxiters = 10^6).retcode ==
              ReturnCode.Success
    end

    @testset "no allocations in the wrapped jac and tgrad" begin
        SU = shapeof(u0)
        tu = u"s"
        jac = Ext.raw_function(
            decay_jac!, (
                Ext.PassArg(), SU, Ext.PassArg(), Ext.TimeArg()), Ext.Discard(), tu)
        u = copy(rawdata(u0))
        J = zeros(2, 2)
        jac(J, u, p, 1.0)
        @test (@allocated jac(J, u, p, 1.0)) == 0
        @test J ≈ [-1e-3 0; 50 0]
        tgrad!(dT, u, p, t) = (dT.N = -p.k * u.N / 1u"s"; dT.E = 0u"J/s^2"; nothing)
        SD2 = Ext.derivative_shape(SU, tu, 2)
        tgrad = Ext.raw_function(tgrad!, (SD2, SU, Ext.PassArg(), Ext.TimeArg()), Ext.Discard(), tu)
        dT = zeros(2)
        tgrad(dT, u, p, 1.0)
        @test (@allocated tgrad(dT, u, p, 1.0)) == 0
        @test dT ≈ [-1e-3, 0]
        # with ForwardDiff.Dual arrays
        ud = ForwardDiff.Dual.(u, 1.0)
        dTd = similar(ud)
        tgrad(dTd, ud, p, 1.0)
        @test (@allocated tgrad(dTd, ud, p, 1.0)) == 0
    end
end
