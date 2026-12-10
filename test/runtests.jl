using HeterogeneousArrays
using Test
using Unitful
using BenchmarkTools
using OffsetArrays

@testset "HeterogeneousArrays.jl" begin
    include("test_interface.jl")
    include("test_iteration.jl")
    include("test_broadcasting.jl")
    include("test_allocation.jl")
    include("test_nesting.jl")
    include("test_reductions.jl")
    include("test_performance.jl")
    include("test_printing.jl")

    include("collectionvector_test_utilities.jl")
    include("test_collectionvector.jl")
    include("test_collectionvector_broadcasting.jl")
    include("test_collectionvector_reductions.jl")
    include("test_cv_wrapper.jl")
    include("test_cv_wrapper_fields_kwargs.jl")
end
