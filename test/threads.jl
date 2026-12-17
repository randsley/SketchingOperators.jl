# Threading: results must be bitwise identical for every task count.
#
# The kernels take an explicit task count; the public entry points choose it from the work size
# (`_ntasks`), which keeps small test problems single-threaded. So these tests call the kernels
# with forced task counts, including more tasks than items and counts that leave uneven chunks.

using LinearAlgebra, Random, SparseArrays

using SketchingOperators: _foreach_chunk, _chunk, _ntasks, _gaussian_fill!, _saso_fill!,
    _GEN_BLOCK, _block_seeds, _saso_left!, _saso_right!, _hadamard_left!, _hadamard_right!,
    _saso_right_groups!, _saso_use_groups, SparseSignWorkspace, NoWorkspace

const TASK_COUNTS = (1, 2, 3, 8)

@testset "Threading" begin
    @testset "chunks cover the range exactly once" begin
        for n in (0, 1, 5, 16, 17, 1000), nt in (1, 2, 3, 7, 16)
            r = 3:(n + 2)
            nt′ = min(nt, max(n, 1))
            pieces = [_chunk(r, nt′, t) for t in 1:nt′]
            @test reduce(vcat, collect.(pieces); init = Int[]) == collect(r)
        end
        # _foreach_chunk visits every item once, from up to ntasks tasks, task ids in 1:nt.
        for n in (0, 1, 10, 1000), nt in TASK_COUNTS
            hits = zeros(Int, n)
            ids = zeros(Int, n)
            _foreach_chunk(1:n, nt) do c, t
                for i in c
                    hits[i] += 1
                    ids[i] = t
                end
            end
            @test all(==(1), hits)
            @test all(in(1:min(nt, max(n, 1))), ids)
        end
        # Aligned chunks: boundaries on multiples of `align`, still covering everything once.
        for n in (1, 15, 16, 17, 100, 1000), nt in (2, 3, 8), align in (1, 4, 16)
            hits = zeros(Int, n)
            starts = zeros(Int, nt)            # one slot per task: no shared push!
            _foreach_chunk(1:n, nt; align) do c, t
                starts[t] = first(c)
                hits[c] .+= 1
            end
            used = filter(!iszero, starts)
            @test all(==(1), hits)
            @test all(s -> (s - 1) % align == 0, used)
            @test length(used) <= min(nt, cld(n, align))
        end
        @test_throws TaskFailedException _foreach_chunk((c, t) -> t == 2 && error("boom"), 1:10, 3)
    end

    @testset "_ntasks" begin
        @test _ntasks(0) == 1
        @test _ntasks(10^12, 1) == 1
        @test _ntasks(10^12) == Threads.nthreads()
        @test _ntasks(10^12, 10^6) == Threads.nthreads()
    end

    @testset "generation does not depend on the task count: $T" for T in (Float64, ComplexF64)
        seed = UInt64(77)
        # m spans several generation blocks and ends in a partial one.
        d, m, k = 6, 2 * _GEN_BLOCK + 123, 3
        Ms = map(TASK_COUNTS) do nt
            _gaussian_fill!(Matrix{T}(undef, d, m), seed, nt)
        end
        @test all(==(Ms[1]), Ms)
        @test Ms[1] == Matrix(GaussianSketch(T, d, m; seed))       # the constructor's choice
        rv = map(TASK_COUNTS) do nt
            r, z = Vector{Int}(undef, k * m), Vector{T}(undef, k * m)
            _saso_fill!(r, z, d, m, k, seed, nt)
            (r, z)
        end
        @test all(==(rv[1]), rv)
        S = SparseSignSketch(T, d, m; k, seed)
        @test (rowvals(S.S), nonzeros(S.S)) == rv[1]
        # Blocks are distinct streams: the first two blocks differ.
        @test Ms[1][:, 1:10] != Ms[1][:, _GEN_BLOCK .+ (1:10)]
        @test length(unique(_block_seeds(seed, 100))) == 100
    end

    @testset "SparseSignSketch products do not depend on the task count: $T" for T in (Float64, ComplexF64)
        rng = Xoshiro(5)
        d, m, n, p = 9, 700, 37, 29          # 37 columns = 3 blocks of 16 (last partial)
        S = SparseSignSketch(T, d, m; seed = 3)
        A, C = randn(rng, T, m, n), randn(rng, T, p, m)
        As = sprandn(rng, T, m, n, 0.05)
        Cs = sprandn(rng, T, p, m, 0.05)
        α = T(2)
        for (A_, out) in ((A, (d, n)), (As, (d, n)), (view(A, :, 1), (d,)))
            Bs = map(nt -> _saso_left!(zeros(T, out), S.S, A_, α, nt), TASK_COUNTS)
            @test all(==(Bs[1]), Bs)
            @test Bs[1] ≈ α * Matrix(S) * A_       # and it is the product
        end
        for C_ in (C, Cs)
            Ds = map(nt -> _saso_right!(zeros(T, p, d), C_, S.S, α, nt), TASK_COUNTS)
            @test all(==(Ds[1]), Ds)
            @test Ds[1] ≈ α * C_ * Matrix(S)'
        end
    end

    @testset "HadamardSketch products do not depend on the task count: $T, m = $m" for
            T in (Float64, ComplexF64), m in (512, 700)      # 700: padded, and not a multiple of the copy tile
        rng = Xoshiro(6)
        d, n, p = 9, 21, 37                                   # 37 rows: blocks of 16, 16, 5
        S = HadamardSketch(T, d, m; seed = 4)
        A, C = randn(rng, T, m, n), randn(rng, T, p, m)
        As = sprandn(rng, T, m, n, 0.05)
        Cs = sprandn(rng, T, p, m, 0.05)
        α, β = T(2), T(-1) / 2
        B0, C0 = randn(rng, T, d, n), randn(rng, T, p, d)
        for A_ in (A, As, copy(transpose(A))')
            ws = sketch_workspace(S, A; ntasks = 8)
            Bs = map(nt -> _hadamard_left!(copy(B0), S, A_, ws, α, β, nt), TASK_COUNTS)
            @test all(==(Bs[1]), Bs)
            @test Bs[1] == sketch!(copy(B0), S, A_, ws, α, β)  # the public path
        end
        for C_ in (C, Cs)
            ws = sketch_workspace(C_, S'; ntasks = 8)
            Ds = map(nt -> _hadamard_right!(copy(C0), C_, S, ws, α, β, nt), TASK_COUNTS)
            @test all(==(Ds[1]), Ds)
            @test Ds[1] == sketch!(copy(C0), C_, S', ws, α, β)
        end
        x = randn(rng, T, m)
        ws = sketch_workspace(S, x; ntasks = 8)
        @test _hadamard_left!(zeros(T, d), S, x, ws, 1, 0, 8) == _hadamard_left!(zeros(T, d), S, x, ws, 1, 0, 1)
    end

    @testset "HadamardSketch: shared-transform mode gives the same bits" begin
        # Above the cache budget the tasks share one transform. m = 2¹⁸ + 5 pads to 2¹⁹: one
        # Float64 vector is 4 MB, so 3 or more tasks exceed the 8 MB budget.
        m, d, n, p = 2^18 + 5, 7, 3, 5
        S = HadamardSketch(d, m; seed = 2)
        @test !SketchingOperators._cols_in_parallel(S, 3)
        A, C = randn(Xoshiro(1), m, n), randn(Xoshiro(2), p, m)
        ws, wr = sketch_workspace(S, A; ntasks = 8), sketch_workspace(C, S'; ntasks = 8)
        Bs = map(nt -> _hadamard_left!(zeros(d, n), S, A, ws, 1.0, 0.0, nt), TASK_COUNTS)
        Ds = map(nt -> _hadamard_right!(zeros(p, d), C, S, wr, 1.0, 0.0, nt), TASK_COUNTS)
        @test all(==(Bs[1]), Bs) && all(==(Ds[1]), Ds)
    end

    @testset "allocation when threaded: task bookkeeping only, not growing with m" begin
        # Sizes above the threading threshold. With one thread nothing is spawned and nothing is
        # allocated; with more, each spawned task costs a few hundred bytes. Bound: 1 KiB per
        # task, the same at m and 4m (a growing array would break it).
        nt = Threads.nthreads()
        bound = nt == 1 ? 0 : 1024 * nt
        for m in (2^14, 2^16)
            n = 64
            H, P = HadamardSketch(32, m; seed = 1), SparseSignSketch(32, m; seed = 1)
            A, C = randn(m, n), randn(n, m)
            B, D = zeros(32, n), zeros(n, 32)
            ws = sketch_workspace(H, A)     # m̃ ≤ 2¹⁶: one vector per task fits the cache budget
            f1() = @allocated sketch!(B, H, A, ws)
            f2() = @allocated mul!(B, P, A)
            f3() = @allocated mul!(D, C, P')
            for _ in 1:3; f1(); f2(); f3(); end
            @test f1() <= bound
            @test f2() <= bound
            @test f3() <= bound
        end
    end

    @testset "same results in a separate process with 1 and 4 threads" begin
        # Sizes above the threading threshold, so the 4-thread process really uses tasks.
        script = """
        using SketchingOperators, LinearAlgebra, Random
        m, n = 20_000, 40
        A, C = randn(Xoshiro(1), m, n), randn(Xoshiro(2), n, m)
        G = GaussianSketch(16, m; seed = 3)
        P = SparseSignSketch(16, m; seed = 3)
        H = HadamardSketch(16, m; seed = 3)
        print(hash((Matrix(G), Matrix(P), P * A, C * P', H * A, C * H')))
        """
        out(t) = read(`$(Base.julia_cmd()) --startup-file=no -t $t --project=$(Base.active_project()) -e $script`, String)
        @test out(1) == out(4)
    end

    @testset "SparseSignSketch right, column groups: $T" for T in (Float64, ComplexF64)
        # Groups of J = 64 columns, so a small problem has many groups (the public paths use 2¹⁶).
        rng = Xoshiro(8)
        d, m, p, J = 9, 700, 29, 64
        S = SparseSignSketch(T, d, m; seed = 3)
        C = randn(rng, T, p, m)
        α, β = T(2), T(-1) / 2
        C0 = randn(rng, T, p, d)
        buf = Vector{T}(undef, cld(m, J) * p * d)
        Ds = map(nt -> _saso_right_groups!(copy(C0), C, S.S, α, β, buf, nt, J), TASK_COUNTS)
        @test all(==(Ds[1]), Ds)
        @test Ds[1] ≈ α * C * Matrix(S)' + β * C0
        @test !any(isnan, _saso_right_groups!(fill(T(NaN), p, d), C, S.S, α, false, buf, 3, J))
    end

    @testset "SparseSignSketch right: method choice and workspace" begin
        m = 2^16 + 100                       # two groups of 2¹⁶ columns
        S = SparseSignSketch(8, m; seed = 1)
        C, Cwide = randn(Xoshiro(1), 5, m), randn(Xoshiro(2), 3, m)
        @test _saso_use_groups(S, 5)
        @test !_saso_use_groups(SparseSignSketch(8, 2^16; seed = 1), 5)      # one group only
        @test !_saso_use_groups(S, 10^6)                                      # partials too big
        ws = sketch_workspace(C, S')
        @test ws isa SparseSignWorkspace{Float64} && ws.p == 5
        D = C * S'
        @test D ≈ C * Matrix(S)'
        @test sketch!(zeros(5, 8), C, S', ws) == D                            # same method, same bits
        @test sketch!(zeros(3, 8), Cwide, S', ws) == Cwide * S'               # fewer rows: fine
        @test_throws ArgumentError sketch!(zeros(6, 8), randn(6, m), S', ws)  # more rows: refused
        @test_throws ArgumentError sketch!(zeros(5, 8), C, S', NoWorkspace()) # would need partials
        @test sketch_workspace(S, randn(m, 2)) isa SparseSignWorkspace        # left: per-task buffers
        @test sketch!(zeros(8, 2), S, ones(m, 2), ws) == S * ones(m, 2)       # left ignores it
        D2 = similar(D); g() = @allocated sketch!(D2, C, S', ws)
        for _ in 1:3; g(); end
        @test g() <= (Threads.nthreads() == 1 ? 0 : 1024 * Threads.nthreads())
    end

    @testset "SparseSignSketch left, transposed kernel (sketch!): $T" for T in (Float64, ComplexF64)
        # m spans three row chunks of 4096 with a ragged last one; n leaves a ragged last block.
        rng = Xoshiro(9)
        d, m, n = 11, 2 * 4096 + 77, 37
        S = SparseSignSketch(T, d, m; seed = 4)
        A, x = randn(rng, T, m, n), randn(rng, T, m)
        α, β = T(2), T(-1) / 2
        B0 = randn(rng, T, d, n)
        # Tolerance: each entry sums about k m / d terms of size ‖A‖∞/√k, so ≈ √(k m / d) of
        # rounding; 8 m eps(T) is a generous bound.
        tol = 8 * m * eps(real(T))
        Bs = map(nt -> sketch!(copy(B0), S, A, sketch_workspace(S, A; ntasks = nt), α, β), TASK_COUNTS)
        @test all(==(Bs[1]), Bs)
        @test isapprox(Bs[1], α * Matrix(S) * A + β * B0; rtol = tol)
        @test isapprox(sketch!(zeros(T, d), S, x, sketch_workspace(S, x)), Matrix(S) * x; rtol = tol)
        @test !any(isnan, sketch!(fill(T(NaN), d, n), S, A, sketch_workspace(S, A), α, false))
        # A workspace made for another d falls back to mul!.
        S2 = SparseSignSketch(T, d + 1, m; seed = 4)
        @test sketch!(zeros(T, d + 1, n), S2, A, sketch_workspace(S, A)) == S2 * A
    end
end
