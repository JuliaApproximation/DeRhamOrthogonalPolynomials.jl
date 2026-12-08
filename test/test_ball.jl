using DeRhamOrthogonalPolynomials, ClassicalOrthogonalPolynomials, DomainSets, StaticArrays, BlockArrays, LinearAlgebra, FastGaussQuadrature, Test
using ClassicalOrthogonalPolynomials: orthogonalityweight, grammatrix
using DeRhamOrthogonalPolynomials: zernike, vectorzernike, zernikegrad

"""
    ballquadrature(n)

returns the points and weights of the product rule on the unit ball that is Gauss–Legendre in `r` and `cos(θ)`
with `n` points and the trapezoidal rule in `φ` with `2n` points, which is exact for polynomials of degree `≤ 2n-3`.
"""
function ballquadrature(n)
    t, w = gausslegendre(n)
    r, wr = (t .+ 1) ./ 2, w ./ 2
    φ = (0:2n-1) * (π/n)
    𝐱 = [SVector(rₖ*sqrt(1-tⱼ^2)*cos(φᵢ), rₖ*sqrt(1-tⱼ^2)*sin(φᵢ), rₖ*tⱼ) for rₖ in r, tⱼ in t, φᵢ in φ]
    W = [wrₖ * rₖ^2 * wⱼ * π/n for (rₖ, wrₖ) in zip(r, wr), wⱼ in w, φᵢ in φ]
    vec(𝐱), vec(W)
end

@testset "Ball" begin
    𝐱 = SVector(0.1,0.2,0.3)
    @testset "BallBasis" begin
        @test BallBasis(2, 1) == BallBasis(2, 1, 0) == BallBasis{Float64}(2, 1)
        @test BallBasis(2, 1, 1) ≠ BallBasis(2, 1)
        @test BallBasis(2, 1) ≠ BallBasis(2, -1)
        @test BallBasis(2, 1) ≠ BallBasis(3, 1)

        # the weight is trivial when a = 0
        @test Weighted(BallBasis(2, 1, 0)) == BallBasis(2, 1, 0)
        @test BallBasis(2, 1, 0) == Weighted(BallBasis(2, 1, 0))
        @test Weighted(BallBasis(2, 1, 1)) ≠ BallBasis(2, 1, 1)
        @test BallBasis(2, 1, 1) ≠ Weighted(BallBasis(2, 1, 1))

        @test BallZernikeWeight(2)[𝐱] ≈ (1-norm(𝐱)^2)^2
        @test orthogonalityweight(BallBasis(2, 1, 2)) == BallZernikeWeight(2)
        @test axes(BallZernikeWeight(2), 1) == axes(BallBasis(2, 1, 2), 1)
        @test Weighted(BallBasis(2, 1, 2))[𝐱, 1:5] ≈ (1-norm(𝐱)^2)^2 * BallBasis(2, 1, 2)[𝐱, 1:5]

        # the matrix of ∫ conj(F[𝐱,k]) * G[𝐱,j] d𝐱 over the unit ball for k,j = 1:n
        𝐲, w = ballquadrature(20)
        ballgram(F, G, n) = sum(w[i] * conj(F[𝐲[i],1:n]) * transpose(G[𝐲[i],1:n]) for i in eachindex(𝐲, w))

        @testset "orthogonality" begin
            for ℓ = 0:3, m = -ℓ:ℓ, a in (0, 1, 2)
                P = BallBasis(ℓ, m, a)
                @test isapproxdiagonal(ballgram(Weighted(P), P, 5))
            end
        end

        @testset "grammatrix" begin
            for (ℓ, m) in ((0,0), (1,-1), (2,1), (3,3)), a in (-1, 0, 1, 2)
                P = BallBasis(ℓ, m, a)
                G = ballgram(P, P, 5)
                @test grammatrix(P)[1:5,1:5] ≈ G
                @test (P'P)[1:5,1:5] ≈ G
            end
            for (ℓ, m) in ((0,0), (1,-1), (2,1), (3,3)), b in (1, 2), a in (-1, 0, 1)
                W, P = Weighted(BallBasis(ℓ, m, b)), BallBasis(ℓ, m, a)
                @test grammatrix(W)[1:5,1:5] ≈ ballgram(W, W, 5)
                @test (W'P)[1:5,1:5] ≈ ballgram(W, P, 5)
            end
        end

        @testset "conversion" begin
            # entries are indexed one at a time as indexing some of the conversions by ranges hits a
            # method ambiguity of LazyArrays.arguments (as also happens for DiskBasis)
            for (ℓ, m) in ((0,0), (2,1), (3,-2)), a in (-1, 0, 1, 2)
                Q = BallBasis(ℓ, m, a)
                for b in (-1, 0, 1, 2)
                    P = BallBasis(ℓ, m, b)
                    R = Q \ P
                    @test transpose([R[k,j] for k=1:5, j=1:5]) * Q[𝐱,1:5] ≈ P[𝐱,1:5]
                end
                for b in (0, 1, 2)
                    W = Weighted(BallBasis(ℓ, m, b))
                    L = Q \ W
                    @test transpose([L[k,j] for k=1:5+b, j=1:5]) * Q[𝐱,1:5+b] ≈ W[𝐱,1:5]
                end
            end
        end

        @testset "evaluating several entries" begin
            for (ℓ, m) in ((0,0), (2,1), (3,-2)), a in (-1, 0, 2), 𝐲 in (𝐱, SVector(0.0,0.0,0.0), SVector(0.0,0.6,-0.8), SVector(0.0,0.0,1.0))
                P = BallBasis(ℓ, m, a)
                @test P[𝐲,1:20] ≈ [P[𝐲,j] for j in 1:20]
                @test P[𝐲,[3,1,7]] ≈ [P[𝐲,j] for j in (3,1,7)]
            end
            @test BallBasis(1, 0)[𝐱,1:5] isa Vector{ComplexF64}
            # continuity at the origin
            @test BallBasis(0, 0)[SVector(0.0,0.0,0.0),1:5] ≈ BallBasis(0, 0)[SVector(0.0,0.0,1E-12),1:5]
            @test_throws BoundsError BallBasis(1, 0)[SVector(1.0,1.0,1.0),1:5]
            @test_throws BoundsError BallBasis(1, 0)[𝐱,0:5]
        end
    end

    @testset "BallVector" begin
        for ℓ = 0:3, m = -ℓ:ℓ
            @test isapproxdiagonal([sum(sum(vectorzernike(+, ℓ, m, k, r*𝐱)'vectorzernike(+, ℓ, m, j, r*𝐱) for 𝐱 in UnitSphere()) * r^2 for r in 0.0..1) for k=0:3, j=0:3]) 
            @test isapproxdiagonal([sum(sum(vectorzernike(-, ℓ, m, k, r*𝐱)'vectorzernike(-, ℓ, m, j, r*𝐱) for 𝐱 in UnitSphere()) * r^2 for r in 0.0..1) for k=0:3, j=0:3]) 
            @test isapproxdiagonal([sum(sum(vectorzernike(×, ℓ, m, k, r*𝐱)'vectorzernike(×, ℓ, m, j, r*𝐱) for 𝐱 in UnitSphere()) * r^2 for r in 0.0..1) for k=0:3, j=0:3]) 
        end

        @test isapproxdiagonal([sum(sum(vectorzernike(+, ℓ, 0, 0, r*𝐱)'vectorzernike(+, ℓ2, 0, 0, r*𝐱) for 𝐱 in UnitSphere()) * r^2 for r in 0.0..1) for ℓ=0:3, ℓ2=0:3])
        @test isapproxdiagonal([sum(sum(vectorzernike(+, 2, m, 0, r*𝐱)'vectorzernike(+, 2, n, 0, r*𝐱) for 𝐱 in UnitSphere()) * r^2 for r in 0.0..1) for m=-2:2, n=-2:2])
        @test norm([sum(sum(vectorzernike(+, ℓ, 0, 0, r*𝐱)'vectorzernike(-, ℓ2, 0, 0, r*𝐱) for 𝐱 in UnitSphere()) * r^2 for r in 0.0..1) for ℓ=0:3, ℓ2=1:3]) ≤ 1E-13
        @test norm([sum(sum(vectorzernike(+, ℓ, 0, 0, r*𝐱)'vectorzernike(×, ℓ2, 0, 0, r*𝐱) for 𝐱 in UnitSphere()) * r^2 for r in 0.0..1) for ℓ=0:3, ℓ2=1:3]) ≤ 1E-13
        @test norm([sum(sum(vectorzernike(+, ℓ, 0, 0, r*𝐱)'vectorzernike(-, ℓ2, 0, 0, r*𝐱) for 𝐱 in UnitSphere()) * r^2 for r in 0.0..1) for ℓ=1:3, ℓ2=1:3]) ≤ 1E-13

        @testset "BallVector(ℓ, m)" begin
            @test BallVector(2, 1) == BallVector(2, 1, (0,0)) == BallVector{Float64}(2, 1)
            @test BallVector(2, 1) ≠ BallVector(2, 1, (0,1))
            @test BallVector(2, 1) ≠ BallVector(2, -1)
            @test BallVector(2, 1) ≠ BallVector(3, 1)

            # the weight is trivial when 𝐚 = (0,0)
            @test Weighted(BallVector(2, 1)) == BallVector(2, 1)
            @test BallVector(2, 1) == Weighted(BallVector(2, 1))
            @test Weighted(BallVector(2, 1, (1,0))) ≠ BallVector(2, 1, (1,0))
            @test BallVector(2, 1, (1,0)) ≠ Weighted(BallVector(2, 1, (1,0)))

            @test BallVectorWeight{Float64}()[𝐱] ≈ BallVectorWeight((0,0))[𝐱] ≈ I(3)
            @test BallVectorWeight((1,1))[𝐱] ≈ (I - 𝐱*𝐱') * ((1-norm(𝐱)^2)*I + 𝐱*𝐱')
            @test orthogonalityweight(BallVector(2, 1)) == BallVectorWeight()
            @test orthogonalityweight(BallVector(2, 1, (1,0))) == BallVectorWeight((1,0))
            @test axes(BallVectorWeight(), 1) == axes(BallVector(2, 1), 1)
            @test Weighted(BallVector(2, 1))[𝐱, 1:5] ≈ BallVector(2, 1)[𝐱, 1:5]

            @test blocklengths(axes(BallVector(0, 0), 2))[1:6] == [1,1,1,1,1,1]
            @test blocklengths(axes(BallVector(2, 1), 2))[1:6] == [1,1,2,1,2,1]

            θ = 0.1; ρ = [cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1] # rotation around the z-axis
            for ℓ = 0:3, m = -ℓ:ℓ
                P = BallVector(ℓ, m)
                # Z⁻_j, Zˣ_j, Z⁺_j for j = 0, 1, …, or only Z⁺_j if ℓ = 0
                Z = if iszero(ℓ)
                    [vectorzernike(+, 0, 0, j, 𝐱) for j = 0:7]
                else
                    [vectorzernike(-, ℓ, m, 0, 𝐱), vectorzernike(×, ℓ, m, 0, 𝐱),
                     vectorzernike(+, ℓ, m, 0, 𝐱), vectorzernike(-, ℓ, m, 1, 𝐱), vectorzernike(×, ℓ, m, 1, 𝐱),
                     vectorzernike(+, ℓ, m, 1, 𝐱), vectorzernike(-, ℓ, m, 2, 𝐱), vectorzernike(×, ℓ, m, 2, 𝐱)]
                end
                @test P[𝐱, 1:8] ≈ Z
                @test P[𝐱, Block(2)] ≈ Z[2:2]
                @test P[𝐱, Block(3)] ≈ (iszero(ℓ) ? Z[3:3] : Z[3:4]) # Z⁺_0, Z⁻_1 have the same degree
                @test P[𝐱, Block(3)[1]] ≈ Z[3]

                for k = 1:8
                    @test P[ρ * 𝐱, k] ≈ ρ * P[𝐱, k] * exp(im*m*θ)
                end
            end

            @testset "degrees" begin
                # the n-th forward difference with step h of t ↦ F(t*𝐲) at t = 0. If F is a polynomial of degree d
                # then it vanishes for n = d+1, and for n = d it does not for generic 𝐲.
                Δ(F, 𝐲, n, h) = sum((-1)^(n-i) * binomial(n, i) * F(i*h*𝐲) for i = 0:n)
                for ℓ = 0:3, m = -ℓ:ℓ
                    P = BallVector(ℓ, m)
                    for K = 1:5, k in axes(P,2)[Block(K)]
                        d = iszero(ℓ) ? 2K-1 : ℓ+K-2
                        h = 1/(d+1)
                        𝐲 = SVector(0.3,0.5,0.6)
                        @test norm(Δ(𝐳 -> P[𝐳,k], 𝐲, d+1, h)) ≤ 1E-10
                        @test norm(Δ(𝐳 -> P[𝐳,k], 𝐲, d, h)) ≥ 1E-6
                        # along the z-axis, which includes the origin
                        @test norm(Δ(𝐳 -> P[𝐳,k], SVector(0.0,0.0,1.0), d+1, h)) ≤ 1E-10
                    end
                end
            end
            @test_throws BoundsError BallVector(1, 0)[SVector(1.0,1.0,1.0), 1]
            @test_throws BoundsError BallVector(1, 0)[𝐱, 0]
            @test_throws ArgumentError BallVector(1, 0, (1,0))[𝐱, 1]
            @test_throws ArgumentError grammatrix(BallVector(1, 0, (1,0)))

            @testset "grammatrix" begin
                # the matrix of ∫ F[𝐱,k]' * G[𝐱,j] d𝐱 over the unit ball for k,j = 1:n
                𝐲, w = ballquadrature(20)
                ballvectorgram(F, G, n) = sum(w[i] * [f'g for f in F[𝐲[i],1:n], g in G[𝐲[i],1:n]] for i in eachindex(𝐲, w))
                for ℓ = 0:3, m = -ℓ:ℓ
                    P = BallVector(ℓ, m)
                    G = ballvectorgram(P, P, 8)
                    @test grammatrix(P) isa Diagonal
                    @test grammatrix(P)[1:8,1:8] ≈ G
                    @test (P'P)[1:8,1:8] ≈ G
                end
                # different modes are orthogonal
                for (ℓ, m, ℓ2, m2) in ((0,0,1,0), (1,0,2,0), (2,1,2,-1), (2,1,3,1))
                    @test norm(ballvectorgram(BallVector(ℓ, m), BallVector(ℓ2, m2), 8)) ≤ 1E-12
                end
            end
        end
    end

    @testset "BallNormal" begin
        for ℓ = 0:3, m = -ℓ:ℓ, j = 0:3
            @test gradient(𝐱 -> zernike(ℓ, m, j, -1, 𝐱), 𝐱) ≈ zernikegrad(ℓ, m, j, -1, 𝐱)
        end
    end
end