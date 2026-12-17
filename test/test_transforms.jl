using DeRhamOrthogonalPolynomials, MultivariateOrthogonalPolynomials, ClassicalOrthogonalPolynomials, ContinuumArrays, StaticArrays, BlockArrays, LinearAlgebra, Test
using DeRhamOrthogonalPolynomials: laurentmode, _complexzernikecolumn, _diskvectordegree
using DeRhamOrthogonalPolynomials: _diskmatrixdegree, _complexzernikecolumn, equivariantjacobimatrix
using MultivariateOrthogonalPolynomials: ModalTrav, zernikegrid
using ContinuumArrays: plan_grid_transform, plan_transform, grid
using QuasiArrays: AbstractQuasiArray, AbstractQuasiMatrix, BroadcastQuasiMatrix
using BlockBandedMatrices: blockbandwidths
using BandedMatrices: isbanded, bandwidths
using BlockArrays: blockisequal

@testset "transforms" begin
    @testset "DiskVector transform" begin
        @testset "basic usage" begin
            𝐟 = splat((x,y) -> SVector(exp(x*sin(y+1)), cos(exp(x)*(y+2)-1)))
            for N = 20:25, 𝐚 in ((0,0), (-1,0), (1,0), (0,-1), (0,1))
                Pl = DiskVectorPlan(N, 𝐚)
                g = zernikegrid(N)
                F = Pl * 𝐟.(g)
                𝐱 = SVector(0.1,0.2)
                kr,jr = axes(F)
                @test sum((DiskVector((-1)^iseven(j) * j ÷ 2, 𝐚)[:,kr]F[:,j])[𝐱]
                    for j in axes(F,2)) ≈ 𝐟(𝐱)
            end
        end

        @testset "ComplexZernike column ordering" begin
            @test [laurentmode(c) for c in 1:7] == [0, -1, 1, -2, 2, -3, 3]
            @test all(_complexzernikecolumn(laurentmode(c)) == c for c in 1:41)
        end

        @testset "disk_colsupport and diskvector_colsupport" begin
            for d in -2:12, j in 1:31
                m = laurentmode(j)
                @test disk_colsupport(d, j) == filter(k -> abs(m) + 2(k-1) ≤ d, 1:20)
                @test diskvector_colsupport(d, j) == filter(r -> _diskvectordegree(m, r) ≤ d, 1:40)
            end
            # the coefficients computed from values on the n × (4n-3) grid
            for N in (7, 9)
                n = N ÷ 2 + 1
                @test all(disk_colsupport(N-1, j) == 1:(n - (j+2) ÷ 4) for j in 1:4n-3)
                G = DiskVectorPlan(N) * [SVector(cos(k + 2j) + im*sin(3k - j), sin(k*j) + im) for k in 1:n, j in 1:4n-3]
                for j in axes(G,2)
                    @test findlast(!iszero, G[:,j]) == last(diskvector_colsupport(N-1, j))
                    @test all(!iszero, G[diskvector_colsupport(N-1, j), j])
                end
            end
        end

        @testset "conversion from DiskVector(m, (a,a)) to DiskVector(m, (a+1,a+1)): m=$m, a=$a" for m in -4:4, a in (-1, 0)
            n = 12
            P, Q = DiskVector(m, (a+1,a+1)), DiskVector(m, (a,a))
            R = (P \ Q)[1:n,1:n]
            for 𝐱 in (SVector(0.3, -0.2), SVector(-0.6, 0.5), SVector(0.0, 0.9))
                @test [Q[𝐱, j] for j in 1:n] ≈ [sum(R[i,j] * P[𝐱, i] for i in 1:n) for j in 1:n]
            end
        end

        weights = ((-1,-1), (0,0), (1,1), (0,1), (1,0), (0,-1), (-1,0))

        @testset "DiskVectorPlan recovers every basis field: 𝐚=$𝐚, N=$N" for 𝐚 in weights, N in (7, 8)
            P = DiskVectorPlan(N, 𝐚)
            𝐱 = zernikegrid(N)
            for m in -N:N, r in 1:2N
                _diskvectordegree(m, r) ≤ N-1 || continue
                V = DiskVector(m, 𝐚)
                G = P * V[𝐱, r]
                E = zeros(ComplexF64, size(G))
                E[r, _complexzernikecolumn(m)] = 1
                @test G ≈ E atol=1e-12
            end
        end

        @testset "a vector field of degree N-1 can have mode N" begin
            N = 5
            P = DiskVectorPlan(N)
            G = P * [(x[1] + im*x[2])^(N-1) * SVector(1, im) for x in zernikegrid(N)]
            @test size(G, 2) == _complexzernikecolumn(N)
            @test G[1, end] ≈ 1
            @test norm(G) ≈ 1
        end

        @testset "DiskVectorPlan(N, a) is DiskVectorPlan(N, (a,a)): a=$a" for a in (-1, 0, 1)
            𝐟 = 𝐱 -> SVector(exp(𝐱[1])*cos(𝐱[2]), sin(𝐱[1] + 2𝐱[2]))
            P, Q = DiskVectorPlan(9, a), DiskVectorPlan(9, (a,a))
            F = 𝐟.(zernikegrid(9))
            @test P * F == Q * F
            @test inv(P) * (P * F) == inv(Q) * (Q * F)
            @test DiskVectorIPlan(9, a) * (P * F) == inv(P) * (P * F)
        end

        @testset "disk2diskvector from ComplexZernike coefficients" begin
            M = 40
            f₁ = [exp(x*cos(3*(y-1))) for (x,y) in UnitDisk()]
            f₂ = [cos(x*sin(3*(y-1))) for (x,y) in UnitDisk()]
            F₁ = ComplexZernike()[:,Block.(Base.OneTo(M+1))] \ f₁
            F₂ = ComplexZernike()[:,Block.(Base.OneTo(M+1))] \ f₂
            G = disk2diskvector(F₁.matrix, F₂.matrix)
            @test size(G) == (2size(F₁.matrix,1), size(F₁.matrix,2)+2)
            n = size(G,1)
            for 𝐱 in (SVector(0.1,0.2), SVector(-0.5,0.3), SVector(0.0,0.0), SVector(0.3,-0.6))
                𝐯 = sum(sum(DiskVector(laurentmode(j))[𝐱,1:n] .* G[:,j]) for j in axes(G,2))
                @test 𝐯 ≈ [f₁[𝐱], f₂[𝐱]]
            end
            P = DiskVectorPlan(M+1)
            @test P * [SVector(f₁[𝐱], f₂[𝐱]) for 𝐱 in zernikegrid(M+1)] ≈ G
            @test_throws AssertionError disk2diskvector(F₁.matrix, F₂.matrix[:,1:end-1])
        end

        @testset "lowering Weighted(DiskVector(m, $𝐚)): m=$m" for 𝐚 in ((0,1), (1,0), (1,1)), m in (-2, 0, 1)
            V, W = DiskVector(m), Weighted(DiskVector(m, 𝐚))
            L = V \ W
            @test istril(L[1:10,1:10])
            𝐱 = SVector(0.3, -0.4)
            for k in 1:8
                @test sum(V[𝐱,j] * L[j,k] for j in 1:12) ≈ W[𝐱,k]
            end
            # no tangential component, no normal component, or neither, on the boundary
            𝐲 = SVector(cos(0.7), sin(0.7))
            for k in 1:10
                𝐚[1] == 1 && @test abs(dot(𝐲, W[𝐲,k])) ≤ 1e-13
                𝐚[2] == 1 && @test abs(dot(SVector(-𝐲[2], 𝐲[1]), W[𝐲,k])) ≤ 1e-13
            end
        end

        @testset "unsupported parameters" begin
            @test_throws ErrorException DiskVectorPlan(5, -2)
            @test_throws ErrorException DiskVectorIPlan(5, -2)
            @test_throws ErrorException DiskVectorPlan(5, (0,2))
            @test_throws ErrorException DiskVectorIPlan(5, (-2,-1))
            @test_throws ErrorException DiskVectorPlan(5, (-2,-2))
            @test_throws ErrorException DiskVectorPlan(5, (0,2); weighted=true)
            @test_throws ErrorException DiskVectorPlan(5, (2,1); weighted=true)
            @test_throws ErrorException DiskVectorIPlan(5, 0; weighted=true)
        end

        @testset "ComplexZernikeITransform: a=$a, N=$N" for a in (0, 1), N in (7, 8)
            Pⁱ = ComplexZernikeITransform(N, a)
            P = inv(Pⁱ)
            Ñ = N ÷ 2 + 1
            F = [2(k-1) + abs(laurentmode(c)) ≤ N-1 ? cos(k + 2c) + im*sin(3k - c) : 0.0im for k = 1:Ñ, c = 1:4Ñ-3]
            vals = Pⁱ * F
            @test size(vals) == size(zernikegrid(N))
            Z = ComplexZernike{ComplexF64}(a)
            for (k, j) in ((1,1), (2,3), (Ñ, 4Ñ-3))
                𝐱 = zernikegrid(N)[k,j]
                @test vals[k,j] ≈ sum(Z[𝐱, Block.(1:N)] .* ModalTrav(F)[Block.(1:N)])
            end
            @test (P * vals) ≈ F
            @test Pⁱ * (P * vals) ≈ vals # P fills the ignored entries with rounding errors
        end

        @testset "diskvector2disk inverts disk2diskvector" begin
            n, ncols = 5, 9
            F₁ = [cos(k + 2c) + im*sin(k*c) for k = 1:n, c = 1:ncols]
            F₂ = [sin(2k - c) + im*cos(k + c) for k = 1:n, c = 1:ncols]
            G = disk2diskvector(F₁, F₂)
            F̃₁, F̃₂ = diskvector2disk(G)
            @test size(F̃₁) == size(F̃₂) == (n, ncols)
            @test F̃₁ ≈ F₁
            @test F̃₂ ≈ F₂
            G = [cos(r + j) + im*sin(2r - j) for r = 1:2n, j = 1:ncols]
            @test disk2diskvector(diskvector2disk(G)...)[:,1:end-4] ≈ G[:,1:end-4]
        end

        @testset "DiskVectorIPlan: 𝐚=$𝐚, N=$N" for 𝐚 in weights, N in (7, 8)
            P = DiskVectorPlan(N, 𝐚)
            Pⁱ = inv(P)
            Ñ = N ÷ 2 + 1
            G = [_diskvectordegree(laurentmode(j), r) ≤ N-1 ? cos(r + 2j) + im*sin(3r - j) : 0.0im for r = 1:2Ñ, j = 1:4Ñ-1]
            𝐅 = Pⁱ * G
            @test P * 𝐅 ≈ G
            for (k, j) in ((1,1), (2,3), (Ñ, 4Ñ-3))
                𝐱 = zernikegrid(N)[k,j]
                @test 𝐅[k,j] ≈ sum(sum(DiskVector(laurentmode(c), 𝐚)[𝐱, 1:2Ñ] .* G[:,c]) for c in axes(G,2))
            end
            𝐟 = 𝐱 -> SVector(exp(𝐱[1])*cos(𝐱[2]), sin(𝐱[1] + 2𝐱[2]))
            P₄₁ = DiskVectorPlan(41, 𝐚)
            @test inv(P₄₁) * (P₄₁ * 𝐟.(zernikegrid(41))) ≈ 𝐟.(zernikegrid(41))
            G_high = zeros(ComplexF64, 2Ñ, 4Ñ-1)
            G_high[2, end] = 1 # type-2 element of degree 2Ñ in mode 2Ñ-1, which is ignored
            @test Pⁱ * (G + G_high) ≈ 𝐅
            # the inverse of a larger plan accepts these coefficients
            𝐅₄₁ = inv(P₄₁) * G
            for (k, j) in ((1,1), (5,40), (21,81))
                𝐱 = zernikegrid(41)[k,j]
                @test 𝐅₄₁[k,j] ≈ sum(sum(DiskVector(laurentmode(c), 𝐚)[𝐱, 1:2Ñ] .* G[:,c]) for c in axes(G,2))
            end
        end

        @testset "weighted DiskVectorPlan recovers every weighted field: 𝐚=$𝐚, N=$N" for 𝐚 in ((0,1), (1,0), (1,1)), N in (7, 8)
            P = DiskVectorPlan(N, 𝐚; weighted=true)
            𝐱 = zernikegrid(N)
            for m in -N:N, r in 1:2N
                _diskvectordegree(m, r, 𝐚) ≤ N-1 || continue
                W = Weighted(DiskVector(m, 𝐚))
                G = P * [W[x, r] for x in 𝐱]
                E = zeros(ComplexF64, size(G))
                E[r, _complexzernikecolumn(m)] = 1
                @test G ≈ E atol=1e-12
            end
        end

        @testset "weighted DiskVectorIPlan: 𝐚=$𝐚, N=$N" for 𝐚 in ((0,1), (1,0), (1,1)), N in (7, 8)
            P = DiskVectorPlan(N, 𝐚; weighted=true)
            Pⁱ = inv(P)
            @test Pⁱ.weighted
            Ñ = N ÷ 2 + 1
            G = [_diskvectordegree(laurentmode(j), r, 𝐚) ≤ N-1 ? cos(r + 2j) + im*sin(3r - j) : 0.0im for r = 1:2Ñ, j = 1:4Ñ-1]
            𝐅 = Pⁱ * G
            @test P * 𝐅 ≈ G
            @test inv(Pⁱ) * 𝐅 ≈ G
            @test DiskVectorIPlan(N, 𝐚; weighted=true) * G ≈ 𝐅
            for (k, j) in ((1,1), (2,3), (Ñ, 4Ñ-3))
                𝐱 = zernikegrid(N)[k,j]
                @test 𝐅[k,j] ≈ sum(sum(Weighted(DiskVector(laurentmode(c), 𝐚))[𝐱, r] * G[r,c] for r in axes(G,1)) for c in axes(G,2))
            end
            G_high = zeros(ComplexF64, 2Ñ, 4Ñ-1)
            G_high[𝐚[2] == 1 ? 2Ñ-2 : 2Ñ-3, 1] = 1 # a weighted field of mode 0, of degree 2Ñ-3, but 2Ñ-1 once weighted, which is ignored
            @test Pⁱ * (G + G_high) ≈ 𝐅
            # a field with no tangential component on the boundary, no normal component, or that vanishes there
            𝐟 = 𝐱 -> (1 - 𝐱[1]^2 - 𝐱[2]^2)^𝐚[1] * exp(𝐱[1])*cos(𝐱[2]) * SVector(𝐱[1], 𝐱[2]) + (1 - 𝐱[1]^2 - 𝐱[2]^2)^𝐚[2] * sin(𝐱[1]) * SVector(-𝐱[2], 𝐱[1]) +
                (1 - 𝐱[1]^2 - 𝐱[2]^2) * SVector(sin(𝐱[1] + 2𝐱[2]), 𝐱[1]^2)
            P₄₁ = DiskVectorPlan(41, 𝐚; weighted=true)
            @test inv(P₄₁) * (P₄₁ * 𝐟.(zernikegrid(41))) ≈ 𝐟.(zernikegrid(41))
        end

        @testset "plan_diskvectortransform, plan_diskvectoritransform and dims" begin
            # fields of degree 4, which DiskVectorPlan(9) resolves exactly
            𝐟 = (𝐱, s) -> SVector(𝐱[1]^2 + s*𝐱[2], s*𝐱[1]*𝐱[2]^3 - 1)
            g = zernikegrid(9) # 5 × 17
            F = 𝐟.(g, 1)

            P = plan_diskvectortransform(F, (0,1))
            @test P isa DiskVectorPlan{Float64}
            @test P.N == 9 && P.𝐚 == (0,1) && !P.weighted && P.dims == (1,2)
            @test P * F ≈ DiskVectorPlan(9, (0,1)) * F
            @test plan_diskvectortransform(F) * F ≈ DiskVectorPlan(9) * F
            @test plan_diskvectortransform(F, (0,1); weighted=true).weighted
            @test plan_diskvectortransform(fill(SVector(1, 2), 5, 17)) isa DiskVectorPlan{Float64}
            @test plan_diskvectortransform(complex.(F)) isa DiskVectorPlan{Float64}
            @test plan_diskvectortransform(complex.(F)) * complex.(F) ≈ DiskVectorPlan(9) * F
            @test plan_diskvectortransform(g) * g ≈ DiskVectorPlan(9) * g # RadialCoordinate values

            Pⁱ = plan_diskvectoritransform(P * F, (0,1))
            @test Pⁱ isa DiskVectorIPlan{Float64}
            @test Pⁱ.plan.N == 9 && Pⁱ.𝐚 == (0,1) && !Pⁱ.weighted && Pⁱ.dims == (1,2)
            @test Pⁱ * (P * F) ≈ F
            @test plan_diskvectoritransform(P * F, (0,1); weighted=true).weighted
            @test plan_diskvectoritransform(zeros(Int, 10, 19)) isa DiskVectorIPlan{Float64}

            # the slices F[:,:,s] for each s
            A₃ = stack(𝐟.(g, s) for s in 1:3)
            G₃ = DiskVectorPlan(9) * A₃
            @test size(G₃) == (10, 19, 3)
            for s in 1:3
                @test G₃[:,:,s] ≈ DiskVectorPlan(9) * 𝐟.(g, s)
            end
            @test inv(DiskVectorPlan(9)) * G₃ ≈ A₃
            @test plan_diskvectoritransform(G₃) * G₃ ≈ A₃

            # slices along dimensions 3 and 1, with rows along dimension 3
            A = [𝐟(g[i,j], s + t) for j in axes(g,2), s in 1:2, i in axes(g,1), t in 1:3]
            P = plan_diskvectortransform(A; dims=(3,1))
            @test P.N == 9 && P.dims == (3,1)
            G = P * A
            @test size(G) == (19, 2, 10, 3)
            for s in 1:2, t in 1:3
                @test G[:,s,:,t] ≈ transpose(DiskVectorPlan(9) * 𝐟.(g, s + t))
            end
            @test inv(P).dims == (3,1)
            @test inv(P) * G ≈ A
            @test DiskVectorIPlan(9; dims=(3,1)) * G ≈ A
            @test inv(inv(P)).dims == (3,1)
            Pⁱ = plan_diskvectoritransform(G; dims=(3,1))
            @test Pⁱ.plan.N == 9 && Pⁱ.dims == (3,1)
            @test Pⁱ * G ≈ A

            @test_throws ArgumentError plan_diskvectortransform(A; dims=(1,1))
            @test_throws ArgumentError plan_diskvectortransform(F; dims=(1,3))
            @test_throws ArgumentError plan_diskvectortransform(F; dims=1)
            @test_throws ArgumentError DiskVectorPlan(9; dims=(0,1))
            @test_throws ArgumentError DiskVectorIPlan(9; dims=(2,2))
            @test_throws ArgumentError DiskVectorPlan(9; dims=(1,3)) * F
            @test_throws DimensionMismatch plan_diskvectortransform(F[:,1:16])
            @test_throws DimensionMismatch plan_diskvectortransform(A; dims=(1,3)) # the slices are 17 × 5
            @test_throws ArgumentError plan_diskvectoritransform(G; dims=(1,5))
            @test_throws DimensionMismatch plan_diskvectoritransform(G₃[1:9,:,:])
            @test_throws DimensionMismatch plan_diskvectoritransform(G₃[:,1:18,:])
            @test_throws DimensionMismatch plan_diskvectoritransform(G; dims=(1,3)) # the slices are 19 × 10
        end

        @testset "mass matrices between DiskVector bases: m=$m" for m in (-2, 0, 1)
            V = DiskVector(m)
            Q = DiskVector(m, (0,-1))
            N = Weighted(DiskVector(m, (0,1)))
            @test (Q'V)[1:6,1:6] ≈ [sum(Q[𝐱,k]'V[𝐱,j] for 𝐱 in UnitDisk()) for k=1:6, j=1:6]
            @test (V'Q)[1:6,1:6] ≈ (Q'V)[1:6,1:6]'
            @test (N'V)[1:6,1:6] ≈ [sum(N[𝐱,k]'V[𝐱,j] for 𝐱 in UnitDisk()) for k=1:6, j=1:6]
            @test (V'N)[1:6,1:6] ≈ (N'V)[1:6,1:6]'
            @test (N'Q)[1:6,1:6] ≈ [sum(N[𝐱,k]'Q[𝐱,j] for 𝐱 in UnitDisk()) for k=1:6, j=1:6]
            @test (Q'Q)[1:6,1:6] ≈ [sum(Q[𝐱,k]'Q[𝐱,j] for 𝐱 in UnitDisk()) for k=1:6, j=1:6]
            B = Weighted(DiskVector(m, (1,1)))
            @test (B'V)[1:6,1:6] ≈ [sum(B[𝐱,k]'V[𝐱,j] for 𝐱 in UnitDisk()) for k=1:6, j=1:6]
            @test (B'B)[1:6,1:6] ≈ [sum(B[𝐱,k]'B[𝐱,j] for 𝐱 in UnitDisk()) for k=1:6, j=1:6]
        end

        @testset "boundary conditions" begin
            # Weighted(DiskVector(m, (0,1))) has no tangential component on the boundary,
            # Weighted(DiskVector(m, (1,0))) has no normal component on the boundary,
            # Weighted(DiskVector(m, (1,1))) vanishes on the boundary.
            # Note that column j of the coefficients holds the mode m = (-1)^iseven(j) * j ÷ 2

            h = 𝐱 -> exp(𝐱[1]) * cos(𝐱[2])
            𝐠 = 𝐱 -> SVector(cos(4𝐱[1] + 𝐱[2]), exp(𝐱[1]) * sin(𝐱[1] - 3𝐱[2]))
            b = 𝐱 -> 1 - 𝐱[1]^2 - 𝐱[2]^2 # vanishes on the boundary
            normal = (𝐯, 𝐲) -> dot(𝐲, 𝐯)
            tangential = (𝐯, 𝐲) -> 𝐲[1]*𝐯[2] - 𝐲[2]*𝐯[1]

            𝐲 = SVector(cos(0.7), sin(0.7))

            weights = ((0, 1), (1, 0), (1, 1))
            fields = (𝐱 -> h(𝐱)*𝐱 + b(𝐱)*𝐠(𝐱),                   # normal on the boundary
                𝐱 -> h(𝐱)*SVector(-𝐱[2], 𝐱[1]) + b(𝐱)*𝐠(𝐱), # tangential on the boundary
                𝐱 -> b(𝐱)*𝐠(𝐱))                             # zero on the boundary
            conditions = ((tangential,), (normal,), (normal, tangential)) # components that vanish on the boundary

            for (𝐚, 𝐟, condition) in zip(weights, fields, conditions)
                # the transform is exact up to rounding for a field of high enough degree
                Q = DiskVectorPlan(41, 𝐚; weighted=true)
                @test inv(Q) * (Q * 𝐟.(zernikegrid(41))) ≈ 𝐟.(zernikegrid(41))

                # with only a few coefficients the boundary condition still holds, unlike for the unweighted basis
                P, P₀ = DiskVectorPlan(9, 𝐚; weighted=true), DiskVectorPlan(9)
                G, G₀ = P * 𝐟.(zernikegrid(9)), P₀ * 𝐟.(zernikegrid(9))
                𝐟ₙ = sum(Weighted(DiskVector((-1)^iseven(j) * j ÷ 2, 𝐚))[𝐲, r] * G[r, j] for r in axes(G, 1), j in axes(G, 2))
                𝐟₀ = sum(DiskVector((-1)^iseven(j) * j ÷ 2)[𝐲, r] * G₀[r, j] for r in axes(G₀, 1), j in axes(G₀, 2))
                for c in condition
                    @test abs(c(𝐟ₙ, 𝐲)) ≤ 1e-14
                    @test abs(c(𝐟₀, 𝐲)) > 1e-5
                end
            end
        end

        @testset "boundary values" begin
            # The boundary values of a vector field can be read off its coefficients in the bases with a = -1.
            M = 40 # total degree
            # column j of the coefficients holds the mode m = (-1)^iseven(j) * j ÷ 2

            𝐟 = 𝐱 -> SVector(cos(4𝐱[1] + 𝐱[2]), exp(𝐱[1]) * sin(𝐱[1] - 3𝐱[2]))
            f_r = θ -> (𝐲=SVector(cos(θ), sin(θ)); dot(𝐲, 𝐟(𝐲)))               # normal component on the boundary
            f_θ = θ -> (𝐲=SVector(cos(θ), sin(θ)); 𝐲[1]*𝐟(𝐲)[2] - 𝐲[2]*𝐟(𝐲)[1]) # tangential component on the boundary
            θ = range(0, 2π; length=97)

            # Only the first two elements of DiskVector(m, (-1,-1)) are nonzero on the boundary. For m ≠ 0 they are exp(im*m*θ)
            # times (1, im*sign(m)) and (1, -im*sign(m)) in polar components, and for m = 0 they are 𝐞_r and 𝐞_θ.
            P = DiskVectorPlan(M+1, -1)
            G = P * 𝐟.(zernikegrid(M+1))
            u_r = θ -> sum((m=(-1)^iseven(j) * j ÷ 2; (iszero(m) ? G[1, j] : G[1, j] + G[2, j]) * cis(m*θ)) for j in axes(G, 2))
            u_θ = θ -> sum((m=(-1)^iseven(j) * j ÷ 2; (iszero(m) ? G[2, j] : im*sign(m)*(G[1, j] - G[2, j])) * cis(m*θ)) for j in axes(G, 2))
            @test u_r.(θ) ≈ f_r.(θ)
            @test u_θ.(θ) ≈ f_θ.(θ)

            # so a field that vanishes on the boundary has no coefficients in the first two rows
            @test norm((P*[(1-𝐱[1]^2-𝐱[2]^2)*𝐟(𝐱) for 𝐱 in zernikegrid(M+1)])[1:2, :]) ≤ 1e-13

            # Only the first element of DiskVector(m, (-1,0)) has a normal component on the boundary, and only the first
            # (the second for m = 0) of DiskVector(m, (0,-1)) has a tangential one.
            G_n = DiskVectorPlan(M+1, (-1, 0)) * 𝐟.(zernikegrid(M+1))
            G_t = DiskVectorPlan(M+1, (0, -1)) * 𝐟.(zernikegrid(M+1))
            # the normal and tangential components on the boundary, each from a single row
            n_r = θ -> sum((m=(-1)^iseven(j) * j ÷ 2; (iszero(m) ? G_n[1, j] : G_n[1, j]/2) * cis(m*θ)) for j in axes(G_n, 2))
            t_θ = θ -> sum((m=(-1)^iseven(j) * j ÷ 2; (iszero(m) ? G_t[2, j] : im*sign(m)*G_t[1, j]/2) * cis(m*θ)) for j in axes(G_t, 2))
            @test n_r.(θ) ≈ f_r.(θ)
            @test t_θ.(θ) ≈ f_θ.(θ)
        end

        @testset "derivatives" begin
            # grad and curl act mode by mode, so the coefficients of the derivatives follow from those of the field:
            #
            #   grad: DiskBasis(m) → DiskCurlFree(m, (1,0)) ⊂ DiskVector(m, (1,0)),   curl: DiskVector(m, (1,0)) → DiskBasis(m, 1)

            N = 41 # total degree N-1
            # column j of the coefficients holds the mode m = (-1)^iseven(j) * j ÷ 2

            u = 𝐱 -> exp(𝐱[1]) * sin(2𝐱[2]) + cos(3𝐱[1]*𝐱[2])
            ∇u = 𝐱 -> SVector(exp(𝐱[1]) * sin(2𝐱[2]) - 3𝐱[2] * sin(3𝐱[1]*𝐱[2]), 2exp(𝐱[1]) * cos(2𝐱[2]) - 3𝐱[1] * sin(3𝐱[1]*𝐱[2]))
            𝐟 = 𝐱 -> SVector(cos(4𝐱[1] + 𝐱[2]), exp(𝐱[1]) * sin(𝐱[1] - 3𝐱[2]))
            curl𝐟 = 𝐱 -> exp(𝐱[1]) * (sin(𝐱[1] - 3𝐱[2]) + cos(𝐱[1] - 3𝐱[2])) + sin(4𝐱[1] + 𝐱[2])

            # grad: the scalar transform gives the coefficients of u in DiskBasis(m)
            S = plan_transform(ComplexZernike{ComplexF64}(), (Block(N),))
            C = (S * u.(grid(ComplexZernike{ComplexF64}(), Block(N)))).matrix
            n = size(C,1)
            G = zeros(ComplexF64, 2n+2, size(C,2))
            for j in axes(C,2) # Put coefficients of gradu into G
                m = (-1)^iseven(j) * j ÷ 2
                G[:,j] = (DiskVector(m, (1,0)) \ grad(DiskBasis(m)))[1:2n+2, 1:n] * C[:,j]
            end
            Pⁱ = DiskVectorIPlan(N+2, (1,0)) # evaluates the coefficients on a grid
            @test Pⁱ * G ≈ ∇u.(zernikegrid(N+2))

            # curl: the vector transform gives the coefficients of 𝐟 in DiskVector(m, (1,0))
            P = DiskVectorPlan(N, (1,0))
            F = P * 𝐟.(zernikegrid(N))
            H = zeros(ComplexF64, size(F,1) ÷ 2, size(F,2)-2)
            for j in axes(H,2) # Put coefficients of curl𝐟 into H
                H[:,j] = coefficients(curl(DiskVector((-1)^iseven(j) * j ÷ 2, (1,0))))[axes(H,1), axes(F,1)] * F[:,j]
            end
            Sⁱ = ComplexZernikeITransform(N, 1) # evaluates the coefficients in DiskBasis(m, 1) on a grid
            @test Sⁱ * H ≈ curl𝐟.(zernikegrid(N))

            # and curl(grad(u)) == 0 holds exactly for the coefficient matrices
            for m in -3:3
                D = (DiskVector(m, (1,0)) \ grad(DiskBasis(m)))[1:2n+2, 1:n]
                K = coefficients(curl(DiskVector(m, (1,0))))[1:n+1, 1:2n+2]
                @test norm(K * D) ≤ 1e-12 * norm(D)
            end
        end
    end


    @testset "DiskMatrix transform" begin
        ρ = θ -> @SMatrix [cos(θ) -sin(θ); sin(θ) cos(θ)] # rotation by θ
        Σ = 𝐱 -> @SMatrix [𝐱[1]^2-𝐱[2]^2 2𝐱[1]*𝐱[2]; 2𝐱[1]*𝐱[2] 𝐱[2]^2-𝐱[1]^2]
        α,δ,β,γ = t -> exp(t) + 2, t -> cos(3t), t -> sin(2t) + 1, t -> 1/(2+t)
        A = 𝐱 -> (t = norm(𝐱)^2; α(t)*I + δ(t)*ρ(π/2) + β(t)*Σ(𝐱) + γ(t)*ρ(π/2)*Σ(𝐱))
        C = (𝐱, r) -> begin # the term with coefficient g[r], as in disk2diskmatrix
            k, ν, t = (r-1) ÷ 4, (r-1) % 4, 𝐱[1]^2 + 𝐱[2]^2
            ν < 2 ? jacobip(k, 0, 0, 2t-1) * ρ(ν*π/2) : jacobip(k, 0, 2, 2t-1) * ρ((ν-2)*π/2) * Σ(𝐱)
        end

        @testset "layout" begin
            @test [_diskmatrixdegree(r) for r in 1:10] == [0,0,2,2,2,2,4,4,4,4]

            @testset "EquivariantDiskMatrix" begin
                E = EquivariantDiskMatrix()
                for 𝐱 in (SVector(0.3, -0.45), SVector(0.0, 0.0)), r in 1:20
                    @test E[𝐱,r] ≈ C(𝐱,r)
                end
                # the transform gives the coefficients in EquivariantDiskMatrix()
                P = DiskMatrixPlan(41)
                g = P * [A(SVector(𝐱[1],𝐱[2])) for 𝐱 in zernikegrid(41)]
                f = E * [g; zeros(∞)]
                fz = DiskMatrix(0) * ((DiskMatrix(0) \ E) * [g; zeros(∞)])
                for 𝐱 in (SVector(0.1,0.2), SVector(-0.5,0.3))
                    @test f[𝐱] ≈ fz[𝐱] ≈ A(𝐱)
                end
            end

            @testset "the complex matrix Zernike polynomials of mode 0 are a recombination" begin
                𝐱 = SVector(0.3, -0.45)
                𝐲₊,𝐲₋ = SVector(1,im),SVector(1,-im)
                for j in 2:5
                    z₋,z₀,z₊ = DiskBasis(-2)[𝐱,j-1],DiskBasis(0)[𝐱,j],DiskBasis(2)[𝐱,j-1]
                    k = j-1
                    @test z₋*𝐲₊*transpose(𝐲₊) ≈ C(𝐱,4k-1) + im*C(𝐱,4k)
                    @test z₊*𝐲₋*transpose(𝐲₋) ≈ C(𝐱,4k-1) - im*C(𝐱,4k)
                    @test z₀*𝐲₋*transpose(𝐲₊) ≈ C(𝐱,4j-3) - im*C(𝐱,4j-2)
                    @test z₀*𝐲₊*transpose(𝐲₋) ≈ C(𝐱,4j-3) + im*C(𝐱,4j-2)
                end
            end
        end

        @testset "DiskMatrixPlan recovers every element: N=$N" for N in (5, 6, 7, 8)
            P = DiskMatrixPlan(N)
            𝐱 = zernikegrid(N)
            Ñ = N ÷ 2 + 1
            for r in 1:4Ñ
                _diskmatrixdegree(r) ≤ N-1 || continue
                g = P * [C(x,r) for x in 𝐱]
                @test length(g) == 4Ñ
                E = zeros(ComplexF64, 4Ñ)
                E[r] = 1
                @test g ≈ E atol=1e-12
            end
        end

        @testset "disk2diskmatrix from ComplexZernike coefficients" begin
            M = 40
            f₁₁ = [A(SVector(x,y))[1,1] for (x,y) in UnitDisk()]
            f₁₂ = [A(SVector(x,y))[1,2] for (x,y) in UnitDisk()]
            f₂₁ = [A(SVector(x,y))[2,1] for (x,y) in UnitDisk()]
            f₂₂ = [A(SVector(x,y))[2,2] for (x,y) in UnitDisk()]
            F₁₁ = ComplexZernike()[:,Block.(Base.OneTo(M+1))] \ f₁₁
            F₁₂ = ComplexZernike()[:,Block.(Base.OneTo(M+1))] \ f₁₂
            F₂₁ = ComplexZernike()[:,Block.(Base.OneTo(M+1))] \ f₂₁
            F₂₂ = ComplexZernike()[:,Block.(Base.OneTo(M+1))] \ f₂₂
            g = disk2diskmatrix(F₁₁, F₁₂, F₂₁, F₂₂)
            @test length(g) == 4size(F₁₁.matrix,1)
            @test g == disk2diskmatrix(F₁₁.matrix, F₁₂.matrix, F₂₁.matrix, F₂₂.matrix)
            for 𝐱 in (SVector(0.1,0.2), SVector(-0.5,0.3), SVector(0.0,0.0), SVector(0.3,-0.6))
                @test sum(C(𝐱,r)*g[r] for r in eachindex(g)) ≈ A(𝐱)
            end
            P = DiskMatrixPlan(M+1)
            @test P * [A(SVector(𝐱[1],𝐱[2])) for 𝐱 in zernikegrid(M+1)] ≈ g
            @test_throws AssertionError disk2diskmatrix(F₁₁.matrix, F₁₂.matrix, F₂₁.matrix, F₂₂.matrix[:,1:end-1])
        end

        @testset "radial coefficients" begin
            P = DiskMatrixPlan(41)
            g = P * [A(SVector(𝐱[1],𝐱[2])) for 𝐱 in zernikegrid(41)]
            n = length(g) ÷ 4
            for t in (0.0, 0.3, 0.8, 1.0)
                @test sum(g[4k-3]*jacobip(k-1,0,0,2t-1) for k in 1:n) ≈ α(t)
                @test sum(g[4k-2]*jacobip(k-1,0,0,2t-1) for k in 1:n) ≈ δ(t)
                @test sum(g[4k-1]*jacobip(k-1,0,2,2t-1) for k in 1:n) ≈ β(t)
                @test sum(g[4k]*jacobip(k-1,0,2,2t-1) for k in 1:n) ≈ γ(t)
            end
            @test norm(imag(g)) ≤ 1e-13

            @testset "real symmetric has δ = 0" begin
                W = 𝐱 -> (t = norm(𝐱)^2; α(t)*I + β(t)*Σ(𝐱) + γ(t)*ρ(π/2)*Σ(𝐱))
                @test all(𝐱 -> W(𝐱) ≈ W(𝐱)', (SVector(0.3,0.2), SVector(-0.1,0.7)))
                @test norm((P * [W(SVector(𝐱[1],𝐱[2])) for 𝐱 in zernikegrid(41)])[2:4:end]) ≤ 1e-13
            end
        end

        @testset "parts that are not equivariant are discarded" begin
            N = 9
            P = DiskMatrixPlan(N)
            B = 𝐱 -> sum(cos(r)*C(𝐱,r) for r in 1:18)
            Bs = [B(SVector(𝐱[1],𝐱[2])) for 𝐱 in zernikegrid(N)]
            S = @SMatrix [1 0; 0 -1]
            H = @SMatrix [0 1; 1 0]
            for Y in (𝐱 -> S, 𝐱 -> H, 𝐱 -> 𝐱[1]*ρ(π/2), 𝐱 -> (@SMatrix [𝐱[1] 𝐱[2]; 𝐱[2] -𝐱[1]]), 𝐱 -> 𝐱[1]*𝐱[2]*I, 𝐱 -> real((𝐱[1]+im*𝐱[2])^4)*Σ(𝐱))
                @test P * (Bs + [Y(SVector(𝐱[1],𝐱[2])) for 𝐱 in zernikegrid(N)]) ≈ P * Bs
            end

            @testset "giving the Frobenius projection" begin
                f = 𝐱 -> @SMatrix [exp(𝐱[1]) sin(𝐱[2]); 𝐱[1]*𝐱[2] cos(𝐱[1]+𝐱[2])]
                Q = DiskMatrixPlan(41)
                g = Q * [f(SVector(𝐱[1],𝐱[2])) for 𝐱 in zernikegrid(41)]
                for r in 1:8
                    @test g[r] ≈ sum(tr(C(𝐱,r)'f(SVector(𝐱[1],𝐱[2]))) for 𝐱 in UnitDisk())/sum(tr(C(𝐱,r)'C(𝐱,r)) for 𝐱 in UnitDisk()) atol=1e-12
                end
            end
        end

        @testset "diskmatrix2disk inverts disk2diskmatrix" begin
            n, ncols = 5, 9
            g = [cos(r) + im*sin(2r) for r = 1:4n]
            F₁₁,F₁₂,F₂₁,F₂₂ = diskmatrix2disk(g)
            @test size(F₁₁) == size(F₁₂) == size(F₂₁) == size(F₂₂) == (n, _complexzernikecolumn(2))
            @test disk2diskmatrix(F₁₁, F₁₂, F₂₁, F₂₂) ≈ g
            @test diskmatrix2disk(g[1:4n-1])[1][n,1] == g[4n-3]
            @test diskmatrix2disk(g[1:4n-1])[1][n,4] == g[4n-1]/2
        end

        @testset "round trip" begin
            P = DiskMatrixPlan(41)
            𝐅 = [A(SVector(𝐱[1],𝐱[2])) for 𝐱 in zernikegrid(41)]
            @test inv(P) * (P * 𝐅) ≈ 𝐅
        end

        @testset "equivariantdotmatrix: m=$m" for m in (0, 1, -1, 3)
            V = DiskVector(m)
            𝐱 = SVector(0.3, -0.45)
            for c in ([0, 0, 1], [0, im], [1+im, 2, -im, 4, 2im])
                M = equivariantdotmatrix(V, [c; zeros(∞)])
                𝐛 = sum(DiskVector(0)[𝐱,i]*c[i] for i in eachindex(c))
                @test blockisequal(axes(M), (axes(DiskBasis(m),2), axes(V,2)))
                @test all(isfinite, blockbandwidths(M))
                @test transpose(DiskBasis(m)[𝐱,1:12])*M[1:12,1:14] ≈ transpose([dot(𝐛, V[𝐱,j]) for j in 1:14])
            end
            @test iszero(equivariantdotmatrix(V, Float64[])[1:6,1:8])
            # 𝐱 ⋅ V raises the degree by one block for m = 0, and lowers it otherwise
            @test blockbandwidths(equivariantdotmatrix(V, [1; zeros(∞)])) == (iszero(m) ? (1,0) : (0,1))

            @testset "dot.(𝐛, V)" begin
                𝐛 = expand(DiskVector(0), 𝐲 -> 𝐲)
                D = dot.(𝐛, V)
                @test basis(D) == DiskBasis(m)
                @test coefficients(D)[1:12,1:14] ≈ equivariantdotmatrix(V, coefficients(𝐛))[1:12,1:14]
                @test D[𝐱,1:14] ≈ [dot(𝐛[𝐱], V[𝐱,j]) for j in 1:14]

                𝐜 = DiskVector(0) * [1+im; 2; -im; zeros(∞)]
                @test dot.(𝐜, V)[𝐱,1:14] ≈ [dot(𝐜[𝐱], V[𝐱,j]) for j in 1:14]

                # non-equivariant 𝐛 is not in the span of DiskBasis(m), so stays lazy
                𝐝 = DiskVector(1) * [1; zeros(∞)]
                @test dot.(𝐝, V) isa BroadcastQuasiMatrix
                @test dot.(𝐝, V)[𝐱,1:5] ≈ [dot(𝐝[𝐱], V[𝐱,j]) for j in 1:5]
            end
        end

        @testset "equivariantdotmatrix(DiskCurlFree(m, -1)): m=$m" for m in (0, 1, -1, 3)
            V = DiskCurlFree(m, -1)
            𝐱 = SVector(0.3, -0.45)
            for c in ([0, 0, 1], [0, im], [1+im, 2, -im, 4, 2im])
                M = equivariantdotmatrix(V, [c; zeros(∞)])
                𝐛 = sum(DiskVector(0)[𝐱,i]*c[i] for i in eachindex(c))
                @test blockisequal(axes(M), (axes(DiskBasis(m),2), axes(V,2)))
                @test isbanded(M)
                # 𝐱⊥ ⋅ V vanishes for m = 0, so atol for the rounding errors in dot(𝐛, V[𝐱,j])
                @test transpose(DiskBasis(m)[𝐱,1:20])*M[1:20,1:14] ≈ transpose([dot(𝐛, V[𝐱,j]) for j in 1:14]) atol=1E-13
            end
            @test iszero(equivariantdotmatrix(V, Float64[])[1:6,1:8])
            # 𝐱 ⋅ V preserves the degree, except that DiskCurlFree(0, -1) starts at degree 1
            @test bandwidths(equivariantdotmatrix(V, [1; zeros(∞)])) == (iszero(m) ? (1,0) : (0,1))
            @test_throws ArgumentError equivariantdotmatrix(DiskCurlFree(m), [1; zeros(∞)])

            @testset "dot.(𝐛, V)" begin
                𝐛 = DiskVector(0) * [1:5; zeros(∞)]
                D = dot.(𝐛, V)
                @test basis(D) == DiskBasis(m)
                @test isbanded(coefficients(D))
                @test D[𝐱,1:14] ≈ [dot(𝐛[𝐱], V[𝐱,j]) for j in 1:14]
                # DiskVector(m) \ G is not implemented for these, so they stay lazy
                for G in (DiskCurlFree(m), DiskWeightedCurlFree(m), DiskCoWeightedCurlFree(m))
                    @test dot.(𝐛, G) isa BroadcastQuasiMatrix
                    @test dot.(𝐛, G)[𝐱,1:5] ≈ [dot(𝐛[𝐱], G[𝐱,j]) for j in 1:5]
                end
            end
        end

        @testset "dot.(𝐛, 𝐜) for equivariant 𝐛, 𝐜" begin
            𝐱 = SVector(0.3, -0.45)
            𝐛 = expand(DiskVector(0), 𝐲 -> 𝐲)
            g = dot.(𝐛, 𝐛)
            @test basis(g) == DiskBasis(0)
            @test coefficients(g)[1:3] ≈ [1/2, 1/2, 0] # r² = (1 + (2r²-1))/2
            @test g[𝐱] ≈ norm(𝐱)^2
            𝐜 = DiskVector(0) * [1+im; 2; -im; 4; 2im; zeros(∞)]
            for (𝐮, 𝐯) in ((𝐜, 𝐛), (𝐛, 𝐜), (𝐜, 𝐜))
                @test basis(dot.(𝐮, 𝐯)) == DiskBasis(0)
                @test dot.(𝐮, 𝐯)[𝐱] ≈ dot(𝐮[𝐱], 𝐯[𝐱])
            end
            # the product with 𝐞 in DiskVector(2) is in DiskBasis(2)
            𝐞 = DiskVector(2) * [1; 2im; 3; zeros(∞)]
            @test basis(dot.(𝐛, 𝐞)) == DiskBasis(2)
            @test dot.(𝐛, 𝐞)[𝐱] ≈ dot(𝐛[𝐱], 𝐞[𝐱])
            # non-equivariant 𝐞 is not in the span of DiskBasis(0), so stays lazy
            @test !(basis(dot.(𝐞, 𝐛)) isa DiskBasis)
            @test dot.(𝐞, 𝐛)[𝐱] ≈ dot(𝐞[𝐱], 𝐛[𝐱])
        end

        @testset "equivariantmultiplication: m=$m" for m in -3:3
            Q = DiskVector(m)
            𝐱 = SVector(0.3, -0.45)
            P = DiskMatrixPlan(41)
            g = P * [A(SVector(𝐱[1],𝐱[2])) for 𝐱 in zernikegrid(41)]
            M = equivariantmultiplication(Q, g)
            N = 70
            Mₙ = M[1:N,1:N]
            for j in 1:14
                @test A(𝐱)*Q[𝐱,j] ≈ sum(Q[𝐱,i]*Mₙ[i,j] for i in 1:N)
            end

            n = 12
            @test equivariantmultiplication(Q, [1.0])[1:n,1:n] ≈ I
            @test equivariantmultiplication(Q, [0.5,0,0,0,0.5])[1:n,1:n] ≈ equivariantjacobimatrix(Val(1), Q)[1:n,1:n] # t = (P₀ + P₁)/2
            @test equivariantmultiplication(Q, [0,0,1.0])[1:n,1:n] ≈ equivariantjacobimatrix(Val(2), Q)[1:n,1:n]
            Mⱼ = equivariantmultiplication(Q, [0,1.0])[1:n,1:n]
            @test Mⱼ'Mⱼ ≈ I
            for j in 1:n
                @test ρ(π/2)*Q[𝐱,j] ≈ sum(Q[𝐱,i]*Mⱼ[i,j] for i in 1:n)
            end
            @test iszero(equivariantmultiplication(Q, Float64[])[1:n,1:n])
        end

        @test_throws AssertionError equivariantmultiplication(DiskVector(1, (0,1)), [1.0])

        @testset "disktransform" begin
            M = 50 # total degree / modes
            f₁ = [exp(x*cos(3*(y-1))) for (x,y) in UnitDisk()]
            f₂ = [cos(x*sin(3*(y-1))) for (x,y) in UnitDisk()]
            F₁  = (ComplexZernike()[:,Block.(Base.OneTo(M+1))] \ f₁).matrix
            F₂  = (ComplexZernike()[:,Block.(Base.OneTo(M+1))] \ f₂).matrix

            # column j holds the coefficients in DiskVector(m) for m = (-1)^iseven(j) * j ÷ 2.
            G = disk2diskvector(F₁, F₂)
            n = size(G,1)

            𝐱 = SVector(0.1,0.2)
            @test sum((m = (-1)^iseven(j) * j ÷ 2;
                    sum(DiskVector(m)[𝐱,1:n] .* G[:,j])) for j = 1:2M+3) ≈ [f₁[𝐱], f₂[𝐱]]

            # the same from values sampled on a grid
            P = DiskVectorPlan(M+1)
            𝐅 = [SVector(f₁[𝐲], f₂[𝐲]) for 𝐲 in zernikegrid(M+1)]
            @test P * 𝐅 ≈ G
            @test inv(P) * G ≈ 𝐅

            # the matrix version, for an equivariant A(𝐱) = α(r²)*I + δ(r²)*ρ(π/2) + β(r²)*Σ(𝐱) + γ(r²)*ρ(π/2)*Σ(𝐱)
            ρ = θ -> @SMatrix [cos(θ) -sin(θ); sin(θ) cos(θ)] # rotation by θ
            Σ = 𝐱 -> @SMatrix [𝐱[1]^2-𝐱[2]^2 2𝐱[1]*𝐱[2]; 2𝐱[1]*𝐱[2] 𝐱[2]^2-𝐱[1]^2]
            A = 𝐱 -> (t = 𝐱'𝐱; exp(t)*I + cos(3t)*ρ(π/2) + sin(2t)*Σ(𝐱) + ρ(π/2)*Σ(𝐱)/(2+t))
            f₁₁ = [A(SVector(x,y))[1,1] for (x,y) in UnitDisk()]
            f₁₂ = [A(SVector(x,y))[1,2] for (x,y) in UnitDisk()]
            f₂₁ = [A(SVector(x,y))[2,1] for (x,y) in UnitDisk()]
            f₂₂ = [A(SVector(x,y))[2,2] for (x,y) in UnitDisk()]
            F₁₁ = (ComplexZernike()[:,Block.(Base.OneTo(M+1))] \ f₁₁).matrix
            F₁₂ = (ComplexZernike()[:,Block.(Base.OneTo(M+1))] \ f₁₂).matrix
            F₂₁ = (ComplexZernike()[:,Block.(Base.OneTo(M+1))] \ f₂₁).matrix
            F₂₂ = (ComplexZernike()[:,Block.(Base.OneTo(M+1))] \ f₂₂).matrix

            # g[4k-3:4k] holds the k-th coefficients of α, δ in Jacobi(0,0) and of β, γ in Jacobi(0,2), in r²
            g = disk2diskmatrix(F₁₁, F₁₂, F₂₁, F₂₂)
            t, n = 𝐱'𝐱, length(g) ÷ 4
            α, δ, β, γ = (sum(g[4k-4+ν] * jacobip(k-1, 0, b, 2t-1) for k = 1:n) for (ν,b) in ((1,0), (2,0), (3,2), (4,2)))
            @test α*I + δ*ρ(π/2) + β*Σ(𝐱) + γ*ρ(π/2)*Σ(𝐱) ≈ A(𝐱)

            # the same from values sampled on a grid
            P = DiskMatrixPlan(M+1)
            𝐀 = A.(zernikegrid(M+1))
            @test P * 𝐀 ≈ g
            @test inv(P) * g ≈ 𝐀
        end
    end

    @testset "EquivariantDiskMatrix transform" begin
        E = EquivariantDiskMatrix()
        ρ = θ -> @SMatrix [cos(θ) -sin(θ); sin(θ) cos(θ)]
        Σ = 𝐱 -> @SMatrix [𝐱[1]^2-𝐱[2]^2 2𝐱[1]*𝐱[2]; 2𝐱[1]*𝐱[2] 𝐱[2]^2-𝐱[1]^2]
        A = 𝐱 -> (t = norm(𝐱)^2; (exp(t) + 2)*I + cos(3t)*ρ(π/2) + (sin(2t) + 1)*Σ(𝐱) + 1/(2+t)*ρ(π/2)*Σ(𝐱))
        𝐱 = SVector(0.3, -0.45)

        @testset "grid" begin
            @test grid(E, Block(5)) == zernikegrid(9)
            @test grid(E, 15) == grid(E, 18) == grid(E, Block(5))
            @test grid(EquivariantDiskMatrix{Float32}(), Block(3)) == zernikegrid(Float32, 5)
        end

        @testset "exact for Block.(1:N): N=$N" for N in 1:6
            n = last(axes(E,2)[Block(N)])
            𝐠, P = plan_grid_transform(E, Block(N))
            @test size(P) == (size(P,1),) == (n,)
            @test size(P,2) == 1
            for r in 1:n
                c = P * [E[𝐲,r] for 𝐲 in 𝐠]
                @test c isa Vector{Float64}
                @test c ≈ [zeros(r-1); 1; zeros(n-r)] atol=1e-12
            end
        end

        @testset "agrees with DiskMatrixPlan" begin
            g = DiskMatrixPlan(41) * [A(SVector(𝐲[1],𝐲[2])) for 𝐲 in zernikegrid(41)]
            @test plan_transform(E, Block(21)) * A.(grid(E, Block(21))) ≈ real(g[1:82])
            @test plan_transform(E, 80) * A.(grid(E, 80)) ≈ real(g[1:80])
        end

        @testset "complex data" begin
            P = plan_transform(E, Block(10))
            𝐀 = A.(grid(E, Block(10)))
            @test P * (im*𝐀) isa Vector{ComplexF64}
            @test P * (im*𝐀) ≈ im*(P * 𝐀)
        end

        @testset "ldiv, transform and expand" begin
            c = E \ A.(axes(E,1))
            @test eltype(c) == Float64
            @test (E * c)[𝐱] ≈ A(𝐱)
            @test transform(E, A)[1:30] ≈ c[1:30]
            @test expand(E, A)[𝐱] ≈ A(𝐱)
            @test E[:, 1:30] \ A.(axes(E,1)) == E[:, Block.(1:8)] \ A.(axes(E,1))
            @test E[:, Block.(1:20)] \ A.(axes(E,1)) ≈ c[1:78]
            # complex-valued functions promote the basis
            c̃ = E \ (𝐲 -> im*A(𝐲)).(axes(E,1))
            @test eltype(c̃) == ComplexF64
            @test c̃[1:30] ≈ im*c[1:30]
            # polynomials are recovered exactly
            c₀ = [cos(r) for r in 1:18]
            p = 𝐲 -> sum(E[𝐲,r]*c₀[r] for r in 1:18)
            @test E \ p.(axes(E,1)) ≈ [c₀; zeros(∞)]
        end
    end

    @testset "DiskVector plan_transform" begin
        𝐱 = SVector(0.3, -0.45)
        g = 𝐲 -> (t = norm(𝐲)^2; exp(t) * 𝐲 + cos(3t) * SVector(-𝐲[2], 𝐲[1])) # equivariant

        @testset "grid" begin
            # Block(N) of DiskVector(m) has degree 2N-1 for m = 0 and 2N+|m|-3 otherwise
            @test grid(DiskVector(0), Block(5)) == zernikegrid(10)
            @test grid(DiskVector(0), 9) == grid(DiskVector(0), 10) == grid(DiskVector(0), Block(5))
            @test grid(DiskVector(-2, (0,1)), Block(5)) == zernikegrid(10)
            @test grid(DiskVector(3), Block(5)) == zernikegrid(11)
            @test grid(DiskVector{Float32}(0), Block(3)) == zernikegrid(Float32, 6)
        end

        @testset "exact for Block.(1:N): m=$m, 𝐚=$𝐚, N=$N" for m in -2:2, 𝐚 in ((0,0), (1,1), (0,1)), N in 1:4
            P = DiskVector(m, 𝐚)
            n = last(axes(P,2)[Block(N)])
            𝐠, Pl = plan_grid_transform(P, Block(N))
            @test size(Pl) == (size(Pl,1),) == (n,)
            @test size(Pl,2) == 1
            @test eltype(Pl) == ComplexF64
            for r in 1:n
                @test Pl * [P[𝐲,r] for 𝐲 in 𝐠] ≈ [zeros(r-1); 1; zeros(n-r)] atol=1e-12
            end
            if n > 1 # a truncation within Block(N)
                @test plan_transform(P, n-1) * [P[𝐲,1] for 𝐲 in grid(P, n-1)] ≈ [1; zeros(n-2)] atol=1e-12
            end
        end

        @testset "other modes are discarded: m=$m" for m in -2:2
            P = DiskVector(m)
            𝐠, Pl = plan_grid_transform(P, Block(4))
            c = [cos(r) + im*sin(2r) for r in 1:size(Pl,1)]
            F = [sum(P[𝐲,r]*c[r] for r in eachindex(c)) + DiskVector(m+1)[𝐲,1] + 2DiskVector(m-1)[𝐲,2] for 𝐲 in 𝐠]
            @test Pl * F ≈ c
        end

        @testset "ldiv, transform and expand" begin
            P = DiskVector(0)
            c = P \ g.(axes(P,1))
            @test eltype(c) == ComplexF64
            @test (P * c)[𝐱] ≈ g(𝐱)
            @test transform(P, g)[1:20] ≈ c[1:20]
            @test expand(P, g)[𝐱] ≈ g(𝐱)
            @test P[:, 1:30] \ g.(axes(P,1)) == P[:, Block.(1:15)] \ g.(axes(P,1))
            # the values of 𝐲 -> 𝐲 are RadialCoordinate, which is allowed as DiskVector is not promoted
            @test convert(AbstractQuasiMatrix{StaticVector{2}}, P) ≡ convert(AbstractQuasiArray{SVector{2,Float64}}, P) ≡ P
            @test expand(P, 𝐲 -> 𝐲)[𝐱] ≈ 𝐱
            @test (P \ (𝐲 -> 𝐲).(axes(P,1)))[1:5] ≈ [1; zeros(4)]
            @test (P \ (𝐲 -> im*g(𝐲)).(axes(P,1)))[1:20] ≈ im*c[1:20]
            # other modes and weights
            for m in (-2, 1), 𝐚 in ((0,0), (0,1))
                Q = DiskVector(m, 𝐚)
                c₀ = [[cos(r) + im*sin(2r) for r in 1:7]; zeros(∞)]
                h = Q * c₀
                @test (Q \ (𝐲 -> h[𝐲]).(axes(Q,1)))[1:10] ≈ c₀[1:10]
                @test expand(Q, 𝐲 -> h[𝐲])[𝐱] ≈ h[𝐱]
            end
        end
    end
end
