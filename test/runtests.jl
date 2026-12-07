using SketchingOperators
using Test
using Aqua
using JET

@testset "SketchingOperators" begin
    @testset "Code quality (Aqua)" begin
        # stale_deps is off while src/ is still stubs; re-enable once the declared deps are used.
        Aqua.test_all(SketchingOperators; stale_deps = false)
    end
    @testset "Static analysis (JET)" begin
        JET.test_package(SketchingOperators; target_modules = (SketchingOperators,))
    end
end
