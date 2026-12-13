using MultivariateOrthogonalPolynomials, DeRhamOrthogonalPolynomials, ClassicalOrthogonalPolynomials, StaticArrays, BlockArrays, LinearAlgebra, ContinuumArrays, Test
using ContinuumArrays: basis, coefficients
using BlockArrays: block
using MultivariateOrthogonalPolynomials: zernikegrid
using DeRhamOrthogonalPolynomials: _complexzernikemode, _complexzernikecolumn, _diskvectordegree, _diskbasisdegree


@testset "PeriodicCylinder" begin
    @testset "scalar" begin
        (x,y,z) = 𝐱 = SVector(0.1,0.2,0.3)
        for m = -2:2, ω = -2:2
            P = PeriodicCylinderBasis(m, ω)
            Q = PeriodicCylinderBasis(m, ω, 1)
            W = Weighted(Q)

            @test P[𝐱, 1:5] ≈ DiskBasis(m)[SVector(x,y),1:5] * exp(im*ω*z) ≈ [P[𝐱, j] for j in 1:5]
            @test Q[𝐱, 2:20] ≈ [Q[𝐱, j] for j in 2:20]
            @test_throws BoundsError P[SVector(1.0,1.0,0.0), 1:5]
            @test @inferred(P[(x,y,z), 1:5]) == P[𝐱, 1:5]
            @test_throws BoundsError P[(1.0,1.0,0.0), 1:5]
            @test W[𝐱, 1:5] ≈ Weighted(DiskBasis(m,1))[SVector(x,y),1:5] * exp(im*ω*z)
            @test (P\W)[1:11,1:10]' * P[𝐱,1:11] ≈ W[𝐱,1:10]
            @test (Q\P)[1:11,1:10]' * Q[𝐱,1:11] ≈ P[𝐱,1:10]
            @test (P'P)[1:4,1:4] ≈ [sum(sum(P[SVector(x,y,z),k]'P[SVector(x,y,z),j] for (x,y) in UnitDisk()) for z in 0..2π) for k=1:4, j=1:4]
            @test (W'W)[1:4,1:4] ≈ [sum(sum(W[SVector(x,y,z),k]'W[SVector(x,y,z),j] for (x,y) in UnitDisk()) for z in 0..2π) for k=1:4, j=1:4]
        end
    end

    @testset "vector" begin
        (x,y,z) = 𝐱 = SVector(0.1,0.2,0.3)
        for m=-1:2, ω = -2:1
            P = PeriodicCylinderVector(m, ω)
            if iszero(m) # DiskBasis(0) comes first as it has degrees 0, 2, …, and DiskVector(0) has blocks of size 2 with degrees 1, 3, …
                @test P[𝐱,1] ≈ only(P[𝐱,Block(1)]) ≈ P[𝐱,Block(1)[1]] ≈ [0,0,DiskBasis(m)[SVector(x,y),1]]*exp(im*ω*z)
                @test P[𝐱,2:3] ≈ P[𝐱,Block(2)] ≈ [P[𝐱,Block(2)[1]],P[𝐱,Block(2)[2]]] ≈ [[DiskVector(m)[SVector(x,y),1]; 0]*exp(im*ω*z),[DiskVector(m)[SVector(x,y),2]; 0]*exp(im*ω*z)]
                @test P[𝐱,4] ≈ only(P[𝐱,Block(3)]) ≈ P[𝐱,Block(3)[1]] ≈ [0,0,DiskBasis(m)[SVector(x,y),2]]*exp(im*ω*z)
                @test P[𝐱,5:6] ≈ P[𝐱,Block(4)] ≈ [P[𝐱,Block(4)[1]],P[𝐱,Block(4)[2]]] ≈ [[DiskVector(m)[SVector(x,y),3]; 0]*exp(im*ω*z),[DiskVector(m)[SVector(x,y),4]; 0]*exp(im*ω*z)]
            else
                @test P[𝐱,1] ≈ only(P[𝐱,Block(1)]) ≈ P[𝐱,Block(1)[1]] ≈ [DiskVector(m)[SVector(x,y),1]; 0]*exp(im*ω*z)
                @test P[𝐱,2] ≈ only(P[𝐱,Block(2)]) ≈ P[𝐱,Block(2)[1]] ≈ [0,0,DiskBasis(m)[SVector(x,y),1]]*exp(im*ω*z)
                @test P[𝐱,3:4] ≈ P[𝐱,Block(3)] ≈ [P[𝐱,Block(3)[1]],P[𝐱,Block(3)[2]]] ≈ [[DiskVector(m)[SVector(x,y),2]; 0]*exp(im*ω*z),[DiskVector(m)[SVector(x,y),3]; 0]*exp(im*ω*z)]
            end
            @test (P'P)[1:4,1:4] ≈ [sum(sum(P[SVector(x,y,z),k]'P[SVector(x,y,z),j] for (x,y) in UnitDisk()) for z in 0..2π) for k=1:4, j=1:4]

            # the degrees increase, where the elements with vanishing z-component are in DiskVector(m), and the rest in DiskBasis(m)
            isvector = [iszero(P[𝐱,j][3]) for j in 1:20]
            degrees = [isvector[j] ? DeRhamOrthogonalPolynomials._diskvectordegree(m, count(isvector[1:j])) : abs(m) + 2(count(!, isvector[1:j])-1) for j in 1:20]
            @test issorted(degrees)
            @test degrees[1:6] == (iszero(m) ? [0,1,1,2,3,3] : abs(m) .+ [-1,0,1,1,2,3])
        end
    end

    @testset "normal" begin
        (x,y,z) = 𝐱 = SVector(0.1,0.2,0.3)
        for m=-1:2, ω = -2:1
            P = PeriodicCylinderVector(m, ω)
            Q = PeriodicCylinderVector(m, ω, (1,0,1))
            W = Weighted(Q)
            if iszero(m)
                @test Q[𝐱,1] ≈ only(Q[𝐱,Block(1)]) ≈ Q[𝐱,Block(1)[1]] ≈ [0,0,DiskBasis(m,1)[SVector(x,y),1]]*exp(im*ω*z)
                @test Q[𝐱,2:3] ≈ Q[𝐱,Block(2)] ≈ [Q[𝐱,Block(2)[1]],Q[𝐱,Block(2)[2]]] ≈ [[DiskVector(m,(0,1))[SVector(x,y),1]; 0],[DiskVector(m,(0,1))[SVector(x,y),2]; 0]]*exp(im*ω*z)
                @test W[𝐱,1] ≈ only(W[𝐱,Block(1)]) ≈ W[𝐱,Block(1)[1]] ≈ [0,0,Weighted(DiskBasis(m,1))[SVector(x,y),1]]*exp(im*ω*z)
                @test W[𝐱,2:3] ≈ W[𝐱,Block(2)] ≈ [W[𝐱,Block(2)[1]],W[𝐱,Block(2)[2]]] ≈ [[Weighted(DiskVector(m,(0,1)))[SVector(x,y),1]; 0],[Weighted(DiskVector(m,(0,1)))[SVector(x,y),2]; 0]]*exp(im*ω*z)
            else
                @test Q[𝐱,1] ≈ only(Q[𝐱,Block(1)]) ≈ Q[𝐱,Block(1)[1]] ≈ [DiskVector(m,(0,1))[SVector(x,y),1]; 0]*exp(im*ω*z)
                @test Q[𝐱,2] ≈ only(Q[𝐱,Block(2)]) ≈ Q[𝐱,Block(2)[1]] ≈ [0,0,DiskBasis(m,1)[SVector(x,y),1]]*exp(im*ω*z)
                @test Q[𝐱,3:4] ≈ Q[𝐱,Block(3)] ≈ [Q[𝐱,Block(3)[1]],Q[𝐱,Block(3)[2]]] ≈ [[DiskVector(m,(0,1))[SVector(x,y),2]; 0]*exp(im*ω*z),[DiskVector(m,(0,1))[SVector(x,y),3]; 0]*exp(im*ω*z)]
                @test W[𝐱,1] ≈ only(W[𝐱,Block(1)]) ≈ W[𝐱,Block(1)[1]] ≈ [Weighted(DiskVector(m,(0,1)))[SVector(x,y),1]; 0]*exp(im*ω*z)
                @test W[𝐱,2] ≈ only(W[𝐱,Block(2)]) ≈ W[𝐱,Block(2)[1]] ≈ [0,0,Weighted(DiskBasis(m,1))[SVector(x,y),1]]*exp(im*ω*z)
            end

            @test (Q \ P)[1:10,1:10]'Q[𝐱,1:10] ≈ P[𝐱,1:10]
            @test (P \ W)[1:13,1:10]'P[𝐱,1:13] ≈ W[𝐱,1:10]

            @test (W'W)[1:4,1:4] ≈ [sum(sum(W[SVector(x,y,z),k]'W[SVector(x,y,z),j] for (x,y) in UnitDisk()) for z in 0..2π) for k=1:4, j=1:4]
        end
    end

    @testset "grad m = $m, ω = $ω" for m = -1:2, ω = -2:3
        𝐱 = SVector(0.1,0.2,0.3)
        Q = PeriodicCylinderBasis(m, ω, -1)
        ∇ = grad(Q)
        for n = 1:10
            @test gradient(𝐱 -> PeriodicCylinderBasis{eltype(𝐱)}(m, ω, -1)[𝐱,n], 𝐱) ≈ ∇[𝐱,n]
        end
        @test (∇'∇)[1:3,1:3] ≈ [sum(sum(∇[[𝐱;z],k]'∇[[𝐱;z],j] for 𝐱 in UnitDisk()) for z in 0..2π) for k=1:3, j=1:3]
    end

    @testset "CurlFree" begin
        @test PeriodicCylinderCurlFree(1, 2) == PeriodicCylinderCurlFree{Float64}(1, 2, 0)
        @test PeriodicCylinderCurlFree(1, 2) ≠ PeriodicCylinderCurlFree(2, 2)
        @test PeriodicCylinderCurlFree(1, 2) ≠ PeriodicCylinderCurlFree(1, 3)
        @test PeriodicCylinderCurlFree(1, 2) ≠ PeriodicCylinderCurlFree(1, 2, 1)
        @test PeriodicCylinderCurlFree(1, 2) ≠ PeriodicCylinderVector(1, 2)
        @test PeriodicCylinderVector(1, 2) ≠ PeriodicCylinderCurlFree(1, 2)

        𝐱 = SVector(0.1,0.2,0.3)
        for a = -1:1, m = -2:2, ω = -2:2
            Q = PeriodicCylinderBasis(m, ω, a)
            C = PeriodicCylinderCurlFree(m, ω, a)
            ∇ = grad(Q)
            @test basis(∇) == C
            @test axes(C) == axes(Q)

            # the elements are the gradients of the elements of PeriodicCylinderBasis(m, ω, a), except when m = ω = 0
            # where the gradient of the constant vanishes, so the first element is [0,0,1] and the gradient doesn't use it
            @test ∇[𝐱,1:6] ≈ [gradient(𝐲 -> PeriodicCylinderBasis{eltype(𝐲)}(m, ω, a)[𝐲,n], 𝐱) for n=1:6]
            if iszero(m) && iszero(ω)
                @test C[𝐱,1] == [0,0,1]
                @test C[𝐱,2:6] ≈ ∇[𝐱,2:6]
                @test iszero(∇[𝐱,1])
            else
                @test ∇ == C
            end
            @test all(norm(fd_curl(𝐲 -> PeriodicCylinderCurlFree{eltype(𝐲)}(m, ω, a)[𝐲,n], 𝐱)) ≤ 1E-10 for n=1:6)

            # conversion to PeriodicCylinderVector(DiskBasis(m, a), DiskCurlFree(m, a), ω) is given by the coefficients of the gradient,
            # and to other PeriodicCylinderVector via that
            V = PeriodicCylinderVector(DiskBasis(m, a), DiskCurlFree(m, a), ω)
            @test PeriodicCylinderVector(C) == V
            for W in (V, PeriodicCylinderVector(m, ω, (a,a+1,a)), PeriodicCylinderVector(m, ω, (a+1,a+2,a+1)))
                @test transpose((W \ C)[1:40,1:10]) * W[𝐱,1:40] ≈ C[𝐱,1:10]
            end
            @test_throws AssertionError PeriodicCylinderVector(m, ω+1, (a,a+1,a)) \ C

            # expansions are converted without a transform
            f = Q * [1:8; zeros(∞)]
            @test (V * (V \ grad(f)))[𝐱] ≈ grad(f)[𝐱] ≈ gradient(𝐲 -> (PeriodicCylinderBasis{eltype(𝐲)}(m, ω, a)[:,1:8] * (1:8))[𝐲], 𝐱)

            # the integrands below are independent of z, so we only integrate over the disk: an adaptive integral in z
            # of the vanishing off-diagonal entries does not converge
            z = 0.3
            if a == -1
                @test (C'C)[1:20,1:20] ≈ ((V\C)' * grammatrix(V) * (V\C))[1:20,1:20]
                @test (C'C)[1:3,1:3] ≈ 2π*[sum(C[[𝐲;z],k]'C[[𝐲;z],j] for 𝐲 in UnitDisk()) for k=1:3, j=1:3]
                @test (∇'∇)[1:3,1:3] ≈ 2π*[sum(∇[[𝐲;z],k]'∇[[𝐲;z],j] for 𝐲 in UnitDisk()) for k=1:3, j=1:3]
            else # orthogonal wrt the weight of PeriodicCylinderVector(C)
                w = ClassicalOrthogonalPolynomials.orthogonalityweight(C)
                @test isapproxdiagonal([sum(C[[𝐲;z],k]'w[[𝐲;z]]*C[[𝐲;z],j] for 𝐲 in UnitDisk()) for k=1:4, j=1:4])
                @test_throws ArgumentError C'C
            end
        end
    end

    @testset "DivergenceFree" begin
        @test PeriodicCylinderDivergenceFree(1, 2) == PeriodicCylinderDivergenceFree{Float64}(1, 2, 0)
        @test PeriodicCylinderDivergenceFree(1, 2) ≠ PeriodicCylinderDivergenceFree(2, 2)
        @test PeriodicCylinderDivergenceFree(1, 2) ≠ PeriodicCylinderDivergenceFree(1, 3)
        @test PeriodicCylinderDivergenceFree(1, 2) ≠ PeriodicCylinderDivergenceFree(1, 2, 1)
        @test PeriodicCylinderDivergenceFree(1, 2) ≠ PeriodicCylinderVector(1, 2)
        @test PeriodicCylinderVector(1, 2) ≠ PeriodicCylinderDivergenceFree(1, 2)

        (x,y,z) = 𝐱 = SVector(0.1,0.2,0.3)
        𝐲 = SVector(x,y)
        for a = -1:1, m = -2:2, ω = -2:2
            D = PeriodicCylinderDivergenceFree(m, ω, a)
            V = PeriodicCylinderVector(m, ω, (a+1,a,a+1))
            @test PeriodicCylinderVector(D) == V
            @test axes(D) == (axes(V,1), axes(DiskVector(m),2))

            if iszero(ω)
                # the elements [R*∇p; 0] and [0; 0; q] are interlaced by degree
                R∇p = [[-∇p[2]; ∇p[1]; 0] for ∇p in DiskCurlFree(m, a)[𝐲,1:5]]
                q = [[0; 0; qⱼ] for qⱼ in DiskBasis(m, a+1)[𝐲,1:5]]
                @test D[𝐱,1:2:10] ≈ (iszero(m) ? q : R∇p)
                @test D[𝐱,2:2:10] ≈ (iszero(m) ? R∇p : q)
            else
                𝐔 = DiskVector(m, (a,a+1))
                @test D[𝐱,1:10] ≈ [[𝐔[𝐲,j]; im*divergence(𝐔)[𝐲,j]/ω] * exp(im*ω*z) for j=1:10]
            end
            @test all(abs(fd_div(𝐳 -> PeriodicCylinderDivergenceFree{eltype(𝐳)}(m, ω, a)[𝐳,n], 𝐱)) ≤ 1E-10 for n=1:10)

            # conversion to PeriodicCylinderVector(m, ω, (a+1,a,a+1)), and to other PeriodicCylinderVector via that
            for W in (V, PeriodicCylinderVector(m, ω, (a+2,a+1,a+2)))
                @test transpose((W \ D)[1:40,1:12]) * W[𝐱,1:40] ≈ D[𝐱,1:12]
            end
            @test_throws AssertionError PeriodicCylinderVector(m, ω+1, (a+1,a,a+1)) \ D

            # the curl of PeriodicCylinderVector(m, ω, (a,a+1,a)) is expanded in D, and expansions are converted without a transform
            P = PeriodicCylinderVector(m, ω, (a,a+1,a))
            @test basis(curl(P)) == D
            @test all(norm(fd_curl(𝐳 -> PeriodicCylinderVector{eltype(𝐳)}(m, ω, (a,a+1,a))[𝐳,n], 𝐱) - curl(P)[𝐱,n]) ≤ 1E-10 for n=1:10)
            f = P * [1:8; zeros(∞)]
            @test (V * (V \ curl(f)))[𝐱] ≈ curl(f)[𝐱] ≈ fd_curl(𝐳 -> (PeriodicCylinderVector{eltype(𝐳)}(m, ω, (a,a+1,a))[:,1:8] * (1:8))[𝐳], 𝐱)

            # the integrands below are independent of z, so we only integrate over the disk
            if a == -1
                @test (D'D)[1:3,1:3] ≈ 2π*[sum(D[[𝐲;z],k]'D[[𝐲;z],j] for 𝐲 in UnitDisk()) for k=1:3, j=1:3]
            else
                @test_throws ArgumentError D'D
            end
        end
    end

    @testset "curl" begin
        𝐱 = SVector(0.1,0.2,0.3)
        for m = -1:2, ω = -2:3
            V = PeriodicCylinderVector(m, ω, (-1,0,-1))
            C = curl(V)
            for n = 1:10
                @test fd_curl(𝐱 -> PeriodicCylinderVector{eltype(𝐱)}(m, ω, (-1,0,-1))[𝐱,n], 𝐱) ≈ C[𝐱,n] atol=1E-10
            end
            ∇ = grad(PeriodicCylinderBasis(m, ω, -1))
            @test norm((coefficients(C) * (V \ ∇))[1:20,1:10]) ≤ 1E-10 # curl ∘ grad == 0
            @test (C'C)[1:3,1:3] ≈ [sum(sum(C[[𝐱;z],k]'C[[𝐱;z],j] for 𝐱 in UnitDisk()) for z in 0..2π) for k=1:3, j=1:3]
        end
        @test_throws AssertionError curl(PeriodicCylinderVector(1, 1)) # 𝐮 must be in DiskVector(m, (a+1,a))
    end

    @testset "divergence" begin
        𝐱 = SVector(0.1,0.2,0.3)
        for m = -1:2, ω = -2:3
            W = PeriodicCylinderVector(m, ω, (0,-1,0))
            D = divergence(W)
            for n = 1:10
                @test fd_div(𝐱 -> PeriodicCylinderVector{eltype(𝐱)}(m, ω, (0,-1,0))[𝐱,n], 𝐱) ≈ D[𝐱,n] atol=1E-10
            end
            C = curl(PeriodicCylinderVector(m, ω, (-1,0,-1)))
            @test PeriodicCylinderVector(basis(C)) == W
            @test norm((coefficients(D) * (W \ basis(C)) * coefficients(C))[1:20,1:10]) ≤ 1E-10 # divergence ∘ curl == 0
            @test (D'D)[1:3,1:3] ≈ [sum(sum(D[[𝐱;z],k]'D[[𝐱;z],j] for 𝐱 in UnitDisk()) for z in 0..2π) for k=1:3, j=1:3]
        end
        @test_throws AssertionError divergence(PeriodicCylinderVector(1, 1)) # 𝐮 must be in DiskVector(m, (a,a+1))
    end

    @testset "expansions" begin
        @testset "grad" begin
            f = ((x,y), z) -> exp(cos(z)sin(x-y^2+1))
            M = 25 # total modes
            Z,L = ComplexZernike(),Laurent()
            gˣʸ, plˣʸ = ContinuumArrays.plan_grid_transform(Z, Block(M))
            gᶻ, plᶻ = ContinuumArrays.plan_grid_transform(L, Block(M))
            F = f.(gˣʸ, reshape(gᶻ, 1, 1, :))
            F̂ = similar(F, ComplexF64)
            for ℓ in axes(F,3)
                F̂[:,:,ℓ] = (plˣʸ*F[:,:,ℓ]).matrix
            end
            for k in axes(F,1), j in axes(F,2)
                F̂[k,j,:] = plᶻ * F̂[k,j,:]
            end

            evalcylinder(F̂, 𝐱, a=0) = sum(sum((m = (-1)^isodd(j) * (j ÷ 2);
                                          ω = (-1)^isodd(ℓ) * (ℓ ÷ 2);
                                          kr = 1:(size(F̂,1) - (abs(m)+3)÷2); # "triangle" of coefficients
                                          fₘ = PeriodicCylinderBasis(m,ω,a)[:,kr]F̂[kr,j,ℓ];
                                          fₘ[𝐱]) for j in axes(F̂, 2)) for ℓ in axes(F̂,3))

            function lowercylinder!(F̂, a=-1)
                for ℓ in axes(F̂, 3), j in axes(F̂, 2)
                    m = (-1)^isodd(j) * (j ÷ 2)
                    ω = (-1)^isodd(ℓ) * (ℓ ÷ 2)
                    kr = 1:(size(F̂,1) - (abs(m)+3)÷2)
                    R = ((PeriodicCylinderBasis(m,ω) \ PeriodicCylinderBasis(m,ω,a)))[kr,kr]
                    ldiv!(R, view(F̂, kr,j,ℓ))
                end
                F̂
            end
            lowercylinder(F̂, a...) = lowercylinder!(copy(F̂), a...)

            F₋ = lowercylinder(F̂)

            
            evalgradcylinder(F̂, 𝐱, a=0) = sum(sum((m = (-1)^isodd(j) * (j ÷ 2);
            ω = (-1)^isodd(ℓ) * (ℓ ÷ 2);
            kr = 1:(size(F̂,1) - (abs(m)+3)÷2); # "triangle" of coefficients
            fₘ = PeriodicCylinderBasis(m,ω,a)[:,kr]F̂[kr,j,ℓ];
            grad(fₘ)[𝐱]) for j in axes(F̂, 2)) for ℓ in axes(F̂,3))
            
            let 𝐱 = (x,y,z) = SVector(0.1,0.2,0.3)
                @test evalcylinder(F̂, 𝐱) ≈ evalcylinder(F₋, 𝐱, -1) ≈ f((x,y), z)
                @test evalgradcylinder(F₋, 𝐱, -1) ≈ evalgradcylinder(F̂, 𝐱) ≈ [exp(cos(z)sin(x-y^2+1))cos(x-y^2+1)cos(z),-2y*exp(cos(z)sin(x-y^2+1))cos(x-y^2+1)cos(z),-exp(cos(z)sin(x-y^2+1))sin(z)sin(x-y^2+1)]
            end
        end  
        
        @testset "curl" begin
            # Transforms not implemented yet
            for m = -3:3, ω = -3:3
                c = 1:8
                fₘ = PeriodicCylinderVector(m,ω, (-1,0,-1)) * [c; zeros(∞)]
                let 𝐱 = SVector(0.1,0.2,0.3)
                    @test curl(fₘ)[𝐱] ≈ fd_curl(𝐲 -> (PeriodicCylinderVector{eltype(𝐲)}(m, ω, (-1,0,-1))[:,axes(c,1)] * c)[𝐲], 𝐱)
                end
            end
        end

         @testset "divergence" begin
            # Transforms not implemented yet
            for m = -3:3, ω = -3:3
                c = 1:8
                fₘ = PeriodicCylinderVector(m,ω, (0,-1,0)) * [c; zeros(∞)]
                let 𝐱 = SVector(0.1,0.2,0.3)
                    @test divergence(fₘ)[𝐱] ≈ fd_div(𝐲 -> (PeriodicCylinderVector{eltype(𝐲)}(m, ω, (0,-1,0))[:,axes(c,1)] * c)[𝐲], 𝐱)
                end
            end
        end
    end

    @testset "CylindricalCoordinate" begin
        r, θ, z = 0.5, 0.3, 1.2
        𝐜, 𝐬 = CylindricalCoordinate(r, θ, z), SVector(r*cos(θ), r*sin(θ), z)
        @test 𝐜 isa StaticVector{3,Float64}
        @test (𝐜.r, 𝐜.θ, 𝐜.z) == (r, θ, z)
        @test 𝐜 == [𝐜[1], 𝐜[2], 𝐜[3]] ≈ 𝐬
        @test_throws BoundsError 𝐜[4]
        @test CylindricalCoordinate(𝐜) ≡ 𝐜
        @test CylindricalCoordinate(RadialCoordinate(r, θ), z) ≡ CylindricalCoordinate{Float64}(RadialCoordinate(r, θ), z) ≡ 𝐜
        @test CylindricalCoordinate(1, 0, 2) ≡ CylindricalCoordinate{Float64}(1, 0, 2) ≡ CylindricalCoordinate(1.0, 0.0, 2.0)
        @test CylindricalCoordinate{Float32}(𝐜) ≡ CylindricalCoordinate(Float32(r), Float32(θ), Float32(z))
        @test CylindricalCoordinate(𝐬) isa CylindricalCoordinate{Float64}
        @test CylindricalCoordinate(𝐬) ≈ 𝐜
        @test CylindricalCoordinate(SVector(1, 1, 0)) ≈ CylindricalCoordinate(sqrt(2), π/4, 0)
        @test 2𝐜 ≈ 𝐜 + 𝐬 ≈ 2𝐬

        # bases on the periodic cylinder use the polar coordinates for the disk part
        @test 𝐜 ∈ axes(PeriodicCylinderBasis(0, 1), 1)
        for (P, n) in ((PeriodicCylinderBasis(2, 1), 5), (PeriodicCylinderBasis(-1, 2, 1), 5), (PeriodicCylinderVector(1, -1), 7),
                       (PeriodicCylinderVector(0, 2, (1,0,1)), 7), (PeriodicCylinderCurlFree(1, 2), 5), (PeriodicCylinderCurlFree(0, 0), 5),
                       (PeriodicCylinderDivergenceFree(1, 2), 5), (PeriodicCylinderDivergenceFree(0, 0), 5))
            @test [P[𝐜, j] for j in 1:n] ≈ [P[𝐬, j] for j in 1:n]
            @test P[𝐜, 1:n] ≈ P[𝐬, 1:n]
        end
        w = ClassicalOrthogonalPolynomials.orthogonalityweight(PeriodicCylinderBasis(0, 1, 1))
        @test w[𝐜] ≈ w[𝐬]
        W = ClassicalOrthogonalPolynomials.orthogonalityweight(PeriodicCylinderVector(0, 1, (1,0,1)))
        @test W[𝐜] ≈ W[𝐬]
    end

    @testset "PeriodicCylinderVectorPlan" begin
        @testset "grid" begin
            𝐠, 𝐳 = periodiccylindergrid(7, 5), zernikegrid(7)
            @test size(𝐠) == (size(𝐳)..., 5)
            @test eltype(𝐠) == CylindricalCoordinate{Float64}
            @test (𝐠[2,3,4].r, 𝐠[2,3,4].θ) == (𝐳[2,3].r, 𝐳[2,3].θ)
            @test 𝐠[2,3,4] ≈ SVector(𝐳[2,3][1], 𝐳[2,3][2], 6π/5)
            @test eltype(periodiccylindergrid(Float32, 7, 5)) == CylindricalCoordinate{Float32}
        end

        @testset "recovers every basis field: 𝐚=$𝐚, N=$N, M=$M" for 𝐚 in ((0,0,0), (1,1,1), (-1,0,1)), (N,M) in ((7,5), (8,6))
            P = PeriodicCylinderVectorPlan(N, M, 𝐚)
            𝐠 = periodiccylindergrid(N, M)
            for l in 1:M, m in -N:N
                V = PeriodicCylinderVector(m, _complexzernikemode(l), 𝐚)
                isvector = [isodd(Int(block(findblockindex(axes(V,2), r)))) for r in 1:3N]
                for r in 1:3N
                    # the degree of the r-th element, which is in DiskVector(m) or DiskBasis(m)
                    d = isvector[r] ? _diskvectordegree(m, count(isvector[1:r])) : _diskbasisdegree(m, count(!, isvector[1:r]))
                    d ≤ N-1 || continue
                    G = P * [V[𝐲, r] for 𝐲 in 𝐠]
                    E = zeros(ComplexF64, size(G))
                    E[r, _complexzernikecolumn(m), l] = 1
                    @test G ≈ E atol=1e-12
                end
            end
        end

        @testset "smooth fields: 𝐚=$𝐚" for 𝐚 in ((0,0,0), (-1,0,1))
            𝐟 = ((x,y,z),) -> SVector(exp(x*sin(y+1)) * cos(z), cos(exp(x)*(y+2)-1) + sin(2z), x*y*exp(cos(z)))
            N, M = 25, 31
            P = PeriodicCylinderVectorPlan(N, M, 𝐚)
            𝐅 = 𝐟.(periodiccylindergrid(N, M))
            G = P * 𝐅
            𝐱 = SVector(0.1, 0.2, 0.3)
            kr = axes(G,1)
            @test sum(sum(PeriodicCylinderVector(_complexzernikemode(j), _complexzernikemode(l), 𝐚)[𝐱, kr] .* G[:,j,l]) for j in axes(G,2), l in axes(G,3)) ≈ 𝐟(𝐱)
            @test P * (im*𝐅) ≈ im*G
        end

        @testset "unsupported parameters" begin
            @test_throws ErrorException PeriodicCylinderVectorPlan(7, 5, (-2,0,0))
            @test_throws ErrorException PeriodicCylinderVectorPlan(7, 5, (0,2,0))
        end
    end
end