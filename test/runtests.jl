using SketchingOperators
using Test
using Aqua
using JET

@testset "SketchingOperators" begin
    @testset "Code quality (Aqua)" begin
        Aqua.test_all(SketchingOperators)
    end
    @testset "Static analysis (JET)" begin
        JET.test_package(SketchingOperators; target_modules = (SketchingOperators,))
    end
    include("interface.jl")
    include("statistics.jl")
    include("trig.jl")
    include("workspace.jl")
    include("threads.jl")
    include("mixed.jl")
end
