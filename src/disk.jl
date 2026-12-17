#####
# disk weights
#####

"""
    HyperZernikeWeight(a)

represents the weight (1-r^2)^α for r = norm(𝐱)
"""
struct HyperZernikeWeight{N,T} <: Weight{T}
    a::Int
end

HyperZernikeWeight{N}(a) where N = HyperZernikeWeight{N,Float64}(a)


axes(::HyperZernikeWeight{N,T}) where {N,T} = (Inclusion(EuclideanUnitBall{N,T}()),)
axes(::HyperZernikeWeight{2,T}) where T = (Inclusion(StaticUnitBall{RadialCoordinate{T}, :closed}()),)

Base.unsafe_getindex(w::HyperZernikeWeight{N,T}, 𝐱::StaticVector{N}) where {N,T} = (one(T) - LinearAlgebra.norm_sqr(𝐱)) ^ w.a
function getindex(P::HyperZernikeWeight{N,T}, 𝐱::StaticVector{N}) where {N,T}
    @boundscheck checkbounds(P, 𝐱)
    Base.unsafe_getindex(P, 𝐱)
end

"""
    HyperBallVectorWeight((a,b))

represents the weight `T^a * N^b` where `T = I - 𝐱*𝐱'` and `N = w*I + 𝐱*𝐱'` are the matrix-weights that impose being tangential, normal on the boundary.
"""

struct HyperBallVectorWeight{N,T,N²} <: Weight{SMatrix{N,N,T,N²}}
    𝐚::NTuple{2,Int}
end



axes(::HyperBallVectorWeight{N,T}) where {N,T} = (Inclusion(EuclideanUnitBall{N,T}()),)
axes(::HyperBallVectorWeight{2,T}) where T = (Inclusion(StaticUnitBall{RadialCoordinate{T}, :closed}()),)
function getindex(P::HyperBallVectorWeight{N,T}, 𝐱::StaticVector{N}) where {N,T}
    @boundscheck checkbounds(P, 𝐱)
    Base.unsafe_getindex(P, 𝐱)
end

function Base.unsafe_getindex(w::HyperBallVectorWeight{N,T}, 𝐱::StaticVector{N}) where {N,T}
    a,b = w.𝐚
    (I - 𝐱*𝐱')^a * ((1-norm_sqr(𝐱))*I + 𝐱*𝐱')^b
end


include("harmonicpolynomials.jl")


abstract type AbstractHyperZernike{N,T} <: Basis{Complex{T}} end

axes(P::AbstractHyperZernike{N,T}) where {N,T} = (Inclusion(EuclideanUnitBall{N,T}()), unitblocks(oneto(∞)))
function getindex(P::AbstractHyperZernike{N}, 𝐱::StaticVector{N}, j::Int) where N
    @boundscheck checkbounds(P, 𝐱, j)
    Base.unsafe_getindex(P, 𝐱, j)
end

abstract type AbstractHyperBallVector{N,T} <: Basis{SVector{N,Complex{T}}} end
abstract type HyperBallMatrix{N,T,N²} <: Basis{SMatrix{N,N,Complex{T},N²}} end


#####
# Disk
#####

const DiskZernikeWeight{T} = HyperZernikeWeight{2,T}

"""
    DiskVectorWeight((a,b))

represents

    [𝐞_r 𝐞_θ] * Diagonal([(1-r^2)^a, (1-r^2)^b])
"""
const DiskVectorWeight{T} = HyperBallVectorWeight{2,T,4}
DiskVectorWeight{T}() where T = DiskVectorWeight{T}((0,0))
DiskVectorWeight(𝐚...) = DiskVectorWeight{Float64}(𝐚...)

const AbstractDiskBasis{T} = AbstractHyperZernike{2,T}

axes(P::AbstractDiskBasis{T}) where {T} = (Inclusion(StaticUnitBall{RadialCoordinate{T}, :closed}()), unitblocks(oneto(∞)))


"""
    DiskBasis(m, a=0)

is orthogonal wrt to `(1-r^2)^a`.
"""
struct DiskBasis{T} <: AbstractDiskBasis{T}
    m::Int
    a::Int
end

DiskBasis{T}(m) where T = DiskBasis{T}(m, 0)
DiskBasis(m, a...) = DiskBasis{Float64}(m, a...)


==(A::DiskBasis, B::DiskBasis) = A.a == B.a && A.m == B.m
==(A::Weighted{<:Any, <:DiskBasis}, B::DiskBasis) = iszero(A.P.a) && A.P == B
==(B::DiskBasis, A::Weighted{<:Any, <:DiskBasis}) = A == B

function zernike(m, j::Int, λ, 𝐱::StaticVector{2})
    r² = LinearAlgebra.norm_sqr(𝐱)
    harmonicpolynomial(m, 𝐱) * jacobip(j, λ, abs(m), 2r²-1)
end

Base.unsafe_getindex(P::DiskBasis, 𝐱::StaticVector{2}, j::Int) = zernike(P.m, j-1, P.a, 𝐱)

# evaluates the radial parts together with the forward recurrence of the Jacobi polynomials,
# so that P[𝐱, 1:n] costs O(n) operations, instead of O(n) for each of the n entries
function getindex(P::DiskBasis, 𝐱::StaticVector{2}, jr::AbstractVector{Int})
    @boundscheck checkbounds(P, 𝐱, jr)
    z = 2norm_sqr(𝐱)-1
    J = Jacobi{polynomialtype(typeof(P.a), typeof(z))}(P.a, abs(P.m)) # the same Jacobi polynomials as jacobip in zernike
    harmonicpolynomial(P.m, 𝐱) *  Base.unsafe_getindex(J, z, jr)
end

# Points given as tuples are converted first (to a RadialCoordinate, as for a single entry), so that indexing
# by ranges uses the O(n) method above, instead of the generic fallback that evaluates entry-by-entry.
Base.@propagate_inbounds _getindex(::Type{Tuple{IND1,IND2}}, P::DiskBasis, (𝐱,J)::Tuple{Tuple,Any}) where {IND1<:StaticVector{2},IND2} =
    P[convert(IND1, 𝐱), J]

function grammatrix(P::DiskBasis{T}) where T
    if P.a == 0
        # unitblocks(convert(T,π) * weightedgrammatrix(Jacobi{T}(0, abs(P.m)))/convert(T,2)^(abs(P.m)+1))
        Diagonal(unitblocks(convert(T,π) ./ (2*(0:∞) .+ (abs(P.m)+1))))
    else
        Q = DiskBasis{T}(P.m)
        R = Q \ P
        R' * grammatrix(Q) * R
    end
end

orthogonalityweight(P::DiskBasis{T}) where {T} = DiskZernikeWeight{T}(P.a)



function \(P::DiskBasis, W::Weighted{<:Any, <:DiskBasis})
    m = P.m
    @assert m == W.P.m
    # (1-r^2)^b = ((1-z)/2)^b for z = 2r^2-1
    unitblocks((Jacobi(P.a, abs(m)) \ HalfWeighted{:a}(Jacobi(W.P.a, abs(m)))) / 2.0^W.P.a)
end

function \(Q::DiskBasis, P::DiskBasis)
    m = P.m
    @assert m == Q.m
    unitblocks(Jacobi(Q.a, abs(m)) \ Jacobi(P.a, abs(m)))
end


function grammatrix(W::Weighted{<:Any,<:DiskBasis{T}}) where T
    P = DiskBasis{T}(W.P.m)
    L = P\W
    L' * grammatrix(P) * L
end

@simplify function *(Wc::QuasiAdjoint{<:Any, <:Weighted{<:Any, <:DiskBasis}}, P::DiskBasis)
    W = parent(Wc)
    m = W.P.m
    @assert m == P.m
    T = real(promote_type(eltype(W), eltype(P)))
    Q = DiskBasis{T}(m)
    L = Q \ W
    R = Q \ P
    L' * grammatrix(Q) * R
end

# V = DiskBasis(0, b) * c is the radial function v(2r^2-1) for v = Jacobi(b, 0) * c, and DiskBasis(m, a) is
# h_m(𝐱) * P(2r^2-1) for P = Jacobi(a, |m|), so V .* DiskBasis(m, a) == DiskBasis(m, a) * v(X) for X = jacobimatrix(P),
# where v(X) is computed with operator-valued Clenshaw, as for v .* P in ClassicalOrthogonalPolynomials.
function Base.broadcasted(::LazyQuasiArrayStyle{2}, ::typeof(*), V::ApplyQuasiVector{<:Any,typeof(*),<:Tuple{DiskBasis,AbstractVector}}, P::DiskBasis{T}) where T
    Q, c = arguments(V)
    # otherwise V .* P is not in the span of P, so we keep the lazy broadcast
    iszero(Q.m) || return layout_broadcasted(map(MemoryLayout, (V, P)), *, V, P)
    axes(V,1) == axes(P,1) || throw(DimensionMismatch())
    # X is blocked so that v(X) has the axes of P (rather than wrapping v(X), which hides that it is a Clenshaw from its views)
    X = unitblocks(jacobimatrix(Jacobi{T}(P.a, abs(P.m))))
    P * Clenshaw(Vector(paddeddata(c)), recurrencecoefficients(Jacobi{T}(Q.a, 0))..., X)
end


struct DiskVector{T} <: AbstractHyperBallVector{2,T}
    m::Int
    𝐚::NTuple{2,Int}
end

DiskVector{T}(m) where T = DiskVector{T}(m, (0,0))
DiskVector(m, 𝐚...) = DiskVector{Float64}(m, 𝐚...)

axes(P::DiskVector{T}) where {T} = (Inclusion(StaticUnitBall{RadialCoordinate{T}, :closed}()), BlockedOneTo((1+iszero(P.m)):2:∞))

==(A::DiskVector, B::DiskVector) = A.m == B.m && A.𝐚 == B.𝐚
getindex(P::DiskVector, 𝐱::StaticVector{2}, j::Int) = P[𝐱, Block((j+1+!iszero(P.m))÷2)[min(j,mod(j-iszero(P.m),2)+1)]]
==(A::Weighted{<:Any,<:DiskVector}, B::DiskVector) = A.P.𝐚 == (0,0) && A.P == B
==(A::DiskVector, B::Weighted{<:Any,<:DiskVector}) = B == A

orthogonalityweight(P::DiskVector{T}) where {T} = DiskVectorWeight{T}(P.𝐚)

_angle(𝐱) = atan(reverse(𝐱)...)
_angle(𝐱::RadialCoordinate) = 𝐱.θ

function getindex(P::DiskVector, 𝐱::StaticVector{2}, Jk::BlockIndex)
    J,k = block(Jk), blockindex(Jk)
    m,(a,b) = P.m,P.𝐚
    n = Int(J)-1
    r,θ = norm(𝐱),_angle(𝐱)
    t = LinearAlgebra.norm_sqr(𝐱)
    x,y = 𝐱
    if iszero(m)
        isone(k) ? jacobip(n, a, 1, 2t-1) * SVector(x, y) : jacobip(n, b, 1, 2t-1) * SVector(-y, x)
    else
        𝐪 = vectorjacobip(n, k == 1 && Int(J) ≠ 1, (a,b), abs(m)-1, t)
        α = im*(1-2signbit(m))
        r^(abs(m)-1) * @SMatrix([cos(θ) -α*sin(θ); sin(θ) α*cos(θ)]) * 𝐪 * exp(im*m*θ)
    end
end

function grammatrix(P::DiskVector{T}) where T
    if P.m == 0
        if P.𝐚 == (0,0)
            Diagonal(BlockedVector(vec(Fill(convert(T,π)/4,2)*permutedims(weightedgrammatrix(Jacobi{T}(0,1)).diag)), (axes(P,2),)))
        else
            a,b = P.𝐚
            P_a,P_b = Jacobi{T}(a,1),Jacobi{T}(b,1)
            M_a,M_b = HalfWeighted{:b}(P_a)' * P_a, HalfWeighted{:b}(P_b)' * P_b
            convert(T,π)/4 * BlockBroadcastMatrix{T}(Diagonal, unitblocks(M_a), unitblocks(M_b))
        end
    else
        convert(T,π)*grammatrix(HalfWeighted{:b}(VectorJacobi{T}(P.𝐚, abs(P.m)-1)))
    end
end


function grammatrix(W::Weighted{<:Any,<:DiskVector{T}}) where T
    P = DiskVector{T}(W.P.m)
    L = P\W
    L' * grammatrix(P) * L
end

function \(P::DiskVector, W::Weighted{<:Any,<:DiskVector})
    m = P.m
    @assert m == W.P.m
    @assert P.𝐚 == (0,0) && W.P.𝐚 ∈ ((0,1), (1,0), (1,1))
    T = real(eltype(promote_type(eltype(P), eltype(W))))
    if iszero(m)
        # (1-)
        L = (Weighted(Jacobi{T}(0,1)) \  Weighted(Jacobi{T}(1,1)))/2
        BlockBroadcastMatrix{T}(Diagonal, unitblocks(iszero(W.P.𝐚[1]) ? Eye{T}(∞) : L), unitblocks(iszero(W.P.𝐚[2]) ? Eye{T}(∞) : L))
    else
        Weighted(VectorJacobi{T}((0,0), abs(m)-1)) \ Weighted(VectorJacobi{T}(W.P.𝐚, abs(m)-1))
    end
end

function \(Q::DiskVector, P::DiskVector)
    m = Q.m
    @assert m == P.m
    T = real(eltype(promote_type(eltype(P), eltype(Q))))
    if iszero(m)
        R_1 = Jacobi{T}(Q.𝐚[1],1)\Jacobi{T}(P.𝐚[1],1)
        R_2 = Jacobi{T}(Q.𝐚[2],1)\Jacobi{T}(P.𝐚[2],1)
        BlockBroadcastMatrix{T}(Diagonal, unitblocks(R_1), unitblocks(R_2))
    else
        VectorJacobi{T}(Q.𝐚, abs(Q.m)-1) \ VectorJacobi{T}(P.𝐚, abs(P.m)-1)
    end
end


"""
    DiskMatrix(m, λ=0)

is the basis of matrix Zernike polynomials `Z_{mj}^{(λ),ν}` with mode `m`, which are matrix symmetry-adapted, i.e.,
`Z[ρ*𝐱] * ρ == ρ * Z[𝐱] * exp(im*m*φ)` for a rotation `ρ` by `φ`, and orthogonal wrt `(1-r^2)^λ` and the Frobenius inner product:

    Z_{mj}^{(λ),1} = P_j^{(λ,|m|-2)}(2r^2-1) * Y_m
    Z_{mj}^{(λ),2} = P_{j-1}^{(λ,|m|)}(2r^2-1) * Σ * Y_m
    Z_{mj}^{(λ),3} = P_{j-1}^{(λ,|m|)}(2r^2-1) * Y_m * Σ
    Z_{mj}^{(λ),4} = P_{j-2}^{(λ,|m|+2)}(2r^2-1) * Σ * Y_m * Σ

for `Σ = [x^2-y^2 2x*y; 2x*y y^2-x^2]` and `Y_m = r^(|m|-2) * exp(im*(m-2s)*θ) * [1 im*s; im*s -1]`, `s = sign(m)` (`s = 1` if `m = 0`).

The blocks correspond to `j`, with each having degree `2j+|m|-2`, and contain those `ν = 1,…,4` (in order) that are polynomials:
`ν = 1` requires `j ≥ max(0, 2-|m|)`, `ν = 2,3` require `j ≥ 1` and `ν = 4` requires `j ≥ 2`. Thus the blocks start at `j = 0` if `|m| ≥ 2`
and at `j = 1` otherwise.
"""
struct DiskMatrix{T} <: HyperBallMatrix{2,T,4}
    m::Int
    λ::Int
end

DiskMatrix{T}(m) where T = DiskMatrix{T}(m, 0)
DiskMatrix(m, λ...) = DiskMatrix{Float64}(m, λ...)

# the last index of each block, which have sizes (1,3,4,4,…), (3,4,4,…) and (2,4,4,…) for |m| ≥ 2, |m| = 1 and m = 0
_diskmatrixblocklasts(m) = abs(m) ≥ 2 ? Vcat(1, 4:4:∞) : (3-iszero(m)):4:∞

axes(P::DiskMatrix{T}) where {T} = (Inclusion(StaticUnitBall{RadialCoordinate{T}, :closed}()), BlockedOneTo(_diskmatrixblocklasts(P.m)))

==(A::DiskMatrix, B::DiskMatrix) = A.m == B.m && A.λ == B.λ

orthogonalityweight(P::DiskMatrix{T}) where {T} = DiskZernikeWeight{T}(P.λ)

"""
    matrixzernike(m, j, ν, λ, 𝐱)

evaluates the matrix Zernike polynomial `Z_{mj}^{(λ),ν}`, see `DiskMatrix`.
"""
function matrixzernike(m, j::Int, ν::Int, λ, 𝐱::StaticVector{2})
    a = abs(m)
    @assert 1 ≤ ν ≤ 4 && j ≥ (ν == 1 ? max(0, 2-a) : ν == 4 ? 2 : 1)
    x,y = 𝐱
    τ = 2norm_sqr(𝐱)-1
    s = im*(1-2signbit(m))
    z = x + s*y
    if ν == 1
        C = @SMatrix([1 s; s -1])
        # Y_m = C * z^(a-2), where the negative powers of z cancel with the convention for P_j^(λ,-1) and P_j^(λ,-2)
        if a ≥ 2
            jacobip(j, λ, a-2, τ) * z^(a-2) * C
        elseif a == 1
            (j+λ)/j * jacobip(j-1, λ, 1, τ) * conj(z) * C
        else
            (j+λ-1)*(j+λ)/(j*(j-1)) * jacobip(j-2, λ, 2, τ) * conj(z)^2 * C
        end
    elseif ν == 2
        jacobip(j-1, λ, a, τ) * z^a * @SMatrix([1 s; -s 1])
    elseif ν == 3
        jacobip(j-1, λ, a, τ) * z^a * @SMatrix([1 -s; s 1])
    else
        jacobip(j-2, λ, a+2, τ) * z^(a+2) * @SMatrix([1 -s; -s -1])
    end
end

function getindex(P::DiskMatrix, 𝐱::StaticVector{2}, Jk::BlockIndex{1})
    J,k = Int(block(Jk)), blockindex(Jk)
    m = P.m
    j = J - (abs(m) ≥ 2) # blocks start at j = 0 if |m| ≥ 2 and j = 1 otherwise
    ν = k + (iszero(m) && isone(j)) # the first block for m = 0 is ν = 2,3
    matrixzernike(m, j, ν, P.λ, 𝐱)
end

getindex(P::DiskMatrix, 𝐱::StaticVector{2}, k::Int) = P[𝐱, findblockindex(axes(P,2), k)]


"""
    EquivariantDiskMatrix()

is the real basis of equivariant matrix polynomials, i.e., `A[ρ*𝐱] == ρ * A[𝐱] * ρ'` for all rotations `ρ`, given by

    P_k^{(0,0)}(2r^2-1) * I, P_k^{(0,0)}(2r^2-1) * ρ(π/2), P_k^{(0,2)}(2r^2-1) * Σ, P_k^{(0,2)}(2r^2-1) * ρ(π/2) * Σ

for `k = 0, 1, …`, where `Σ = [x^2-y^2 2x*y; 2x*y y^2-x^2]`, so that the `r`-th element is the term with coefficient `g[r]`
in `disk2diskmatrix`. It spans the same space as `DiskMatrix(0)`, is orthogonal wrt the Frobenius inner product, and has
the same blocks, of degree `0, 2, 4, …`, so the conversions with `DiskMatrix(0)` are block-diagonal.
"""
struct EquivariantDiskMatrix{T} <: Basis{SMatrix{2,2,T,4}} end
EquivariantDiskMatrix() = EquivariantDiskMatrix{Float64}()

# allows promotion when transforming complex-valued functions
AbstractQuasiArray{SMatrix{2,2,T,4}}(::EquivariantDiskMatrix) where T = EquivariantDiskMatrix{T}()
AbstractQuasiMatrix{SMatrix{2,2,T,4}}(::EquivariantDiskMatrix) where T = EquivariantDiskMatrix{T}()

axes(::EquivariantDiskMatrix{T}) where {T} = (Inclusion(StaticUnitBall{RadialCoordinate{real(T)}, :closed}()), BlockedOneTo(_diskmatrixblocklasts(0)))

==(::EquivariantDiskMatrix, ::EquivariantDiskMatrix) = true

orthogonalityweight(::EquivariantDiskMatrix{T}) where {T} = DiskZernikeWeight{real(T)}(0)

function getindex(P::EquivariantDiskMatrix{T}, 𝐱::StaticVector{2}, r::Int) where T
    @boundscheck checkbounds(P, 𝐱, r)
    k, ν = divrem(r-1, 4)
    x, y = 𝐱
    τ = 2norm_sqr(𝐱)-1
    u, v = x^2-y^2, 2x*y
    S = promote_type(T, eltype(𝐱))
    p = convert(S, jacobip(k, 0, 2(ν ≥ 2), τ))
    if ν == 0
        p * SMatrix{2,2,S}(1, 0, 0, 1)
    elseif ν == 1
        p * SMatrix{2,2,S}(0, 1, -1, 0) # ρ(π/2)
    elseif ν == 2
        p * SMatrix{2,2,S}(u, v, v, -u) # Σ
    else
        p * SMatrix{2,2,S}(-v, u, u, v) # ρ(π/2) * Σ
    end
end

# With Σ + im*ρ(π/2)*Σ == conj(z)^2 * [1 im; im -1] and I ∓ im*ρ(π/2) == [1 ±im; ∓im 1] for z = x + im*y, the elements of
# the first block of DiskMatrix(0) are E₁ - im*E₂, E₁ + im*E₂ and those of the j-th block, for E = EquivariantDiskMatrix(), are
#   E₄ⱼ₋₅ + im*E₄ⱼ₋₄, E₄ⱼ₋₃ - im*E₄ⱼ₋₂, E₄ⱼ₋₃ + im*E₄ⱼ₋₂, E₄ⱼ₋₅ - im*E₄ⱼ₋₄
function _equivariantdiskmatrixconversion(::Type{T}) where T
    M₁ = Complex{T}[1 1; -im im]
    M = Complex{T}[1 0 0 1; im 0 0 -im; 0 1 1 0; 0 -im im 0]
    M₁, M
end

_checkdiskmatrixequivariant(Z::DiskMatrix) =
    iszero(Z.m) && iszero(Z.λ) || throw(ArgumentError("conversion with EquivariantDiskMatrix requires DiskMatrix(0), got DiskMatrix($(Z.m), $(Z.λ))"))

function \(E::EquivariantDiskMatrix, Z::DiskMatrix)
    _checkdiskmatrixequivariant(Z)
    T = real(eltype(eltype(promote_type(eltype(E), eltype(Z)))))
    M₁, M = _equivariantdiskmatrixconversion(T)
    mortar(Diagonal(Vcat([M₁], Fill(M, ∞))))
end

function \(Z::DiskMatrix, E::EquivariantDiskMatrix)
    _checkdiskmatrixequivariant(Z)
    T = real(eltype(eltype(promote_type(eltype(E), eltype(Z)))))
    M₁, M = _equivariantdiskmatrixconversion(T)
    mortar(Diagonal(Vcat([inv(M₁)], Fill(inv(M), ∞))))
end






"""
    equivariantjacobimatrix(Val(1), P) / equivariantjacobimatrix(Val(2), P)

correspond to multiplication by r^2 * I or Σ, respectively
"""
function equivariantjacobimatrix(v::Val{k}, P::DiskVector{T}) where {T,k}
    m = P.m
    if iszero(m)
        # 2r^2 - 1 = τ => r^2 = (τ+1)/2
        X = unitblocks((jacobimatrix(Jacobi{T}(0,1)) + I)/2)
        BlockBroadcastMatrix{T}(Diagonal, X, (-1)^(k+1) * X)
    else
        jacobimatrix(v, VectorJacobi{T}((0,0), abs(m)-1))
    end
end


# c(X) for c the coefficients in jacobi(0, b, 0..1) and X, of bandwidth w, the multiplication by t = r^2. Clenshaw assumes w = 1,
# so we pad c to give the right bandwidth
function _equivariantclenshaw(c, b, X, w)
    T = eltype(c)
    Clenshaw([c; zeros(T, (w-1)*(length(c)-1))], recurrencecoefficients(jacobi(0, b, UnitInterval{real(T)}()))..., T.(X), one(T))
end

"""
    equivariantmultiplication(V::DiskVector, g)

is the operator `M` such that `A * V = V * M`, where `A` has coefficients `g` as in `disk2diskmatrix`.
"""
function equivariantmultiplication(V::DiskVector{T}, g::AbstractVector) where T
    @assert V.𝐚 == (0,0)
    m = V.m
    c = paddeddata(g)
    c = Complex{T}.(pad(c, 4max(1, cld(length(c), 4))))
    α, δ, β, γ = c[1:4:end], c[2:4:end], c[3:4:end], c[4:4:end]
    if iszero(m)
        # on (p*[x,y], p*[-y,x]), A acts as [α+t*β γ*t-δ; δ+t*γ α-t*β]
        X = (jacobimatrix(Jacobi{T}(0,1)) + I)/2
        A, D = _equivariantclenshaw(α, 0, X, 1), _equivariantclenshaw(δ, 0, X, 1)
        B, C = X*_equivariantclenshaw(β, 2, X, 1), X*_equivariantclenshaw(γ, 2, X, 1)
        BlockBroadcastMatrix{Complex{T}}(hvcat, 2, unitblocks(A+B), unitblocks(C-D), unitblocks(C+D), unitblocks(A-B))
    else
        # ρ(π/2) = [0 -1; 1 0] is -im*sign(m) on type-1 elements and im*sign(m) on type-2 elements
        X₁, X₂ = equivariantjacobimatrix(Val(1), V), equivariantjacobimatrix(Val(2), V)
        A, D = _equivariantclenshaw(α, 0, X₁, 2), _equivariantclenshaw(δ, 0, X₁, 2)
        B, C = _equivariantclenshaw(β, 2, X₁, 2), _equivariantclenshaw(γ, 2, X₁, 2)
        s = sign(m)*im*one(T)
        A + X₂*B + Diagonal(fourierblockinterlace(Fill(-s,∞), Fill(s,∞)))*(D + X₂*C)
    end
end


abstract type AbstractDiskHodge{T} <: Basis{SVector{2,Complex{T}}} end


struct DiskWeightedCurlFree{T} <: AbstractDiskHodge{T}
    m::Int
end

struct DiskCoWeightedCurlFree{T} <: AbstractDiskHodge{T}
    m::Int
end

DiskWeightedCurlFree(m) = DiskWeightedCurlFree{Float64}(m)
DiskCoWeightedCurlFree(m) = DiskCoWeightedCurlFree{Float64}(m)

axes(P::AbstractDiskHodge{T}) where T = (Inclusion(UnitDisk{T}()), unitblocks(oneto(∞)))
orthogonalityweight(::AbstractDiskHodge{T}) where {T} = DiskVectorWeight{T}((0,1))
==(A::DiskWeightedCurlFree, B::DiskWeightedCurlFree) = A.m == B.m
==(A::DiskCoWeightedCurlFree, B::DiskCoWeightedCurlFree) = A.m == B.m
# different subtypes of AbstractDiskHodge are never equal; each subtype defines == with itself
==(A::AbstractDiskHodge, B::AbstractDiskHodge) = false
==(A::AbstractDiskHodge, B::DiskVector) = false
==(A::DiskVector, B::AbstractDiskHodge) = false
==(A::Weighted{<:Any,<:AbstractDiskHodge}, B::DiskVector) = false
==(A::DiskVector, B::Weighted{<:Any,<:AbstractDiskHodge}) = false


getindex(P::DiskWeightedCurlFree{T}, 𝐱::SVector{2}, k::Int) where T = iszero(P.m) ? 2DiskVector{T}(P.m, (0,1))[𝐱,Block(k)[1]]  : sum(DiskVector{T}(P.m, (0,1))[𝐱,Block(k+1)])

function getindex(P::DiskCoWeightedCurlFree{T}, 𝐱::SVector{2}, k::Int) where T
    m = P.m
    Q = DiskVector{T}(m, (0,1))
    if iszero(m)
        2Q[𝐱,Block(k)[2]]
    elseif isone(k)
        -2abs(m)*Q[𝐱,1]
    else
        𝐪 = DiskVector{T}(m, (0,1))[𝐱,Block(k)]
        (k-1)*(2k+abs(m))/(2*(2k+abs(m)-1)) * 𝐪[1] - 2(k+abs(m)-1)*𝐪[2]
    end
end


"""
    DiskCurlFree(m, a)

is the basis of curl-free vector polynomials with mode `m` given by the gradients of the non-constant elements of `DiskBasis(m, a)`.
It is orthogonal wrt `DiskVectorWeight((a+1,a))` and its span is contained in that of `DiskVector(m, (a+1,a))`.
"""
struct DiskCurlFree{T} <: AbstractDiskHodge{T}
    m::Int
    a::Int
end

DiskCurlFree{T}(m) where T = DiskCurlFree{T}(m, 0)
DiskCurlFree(m, a...) = DiskCurlFree{Float64}(m, a...)

axes(P::DiskCurlFree{T}) where T = (Inclusion(StaticUnitBall{RadialCoordinate{T}, :closed}()), unitblocks(oneto(∞)))
orthogonalityweight(P::DiskCurlFree{T}) where T = DiskVectorWeight{T}((P.a+1,P.a))
==(A::DiskCurlFree, B::DiskCurlFree) = A.m == B.m && A.a == B.a


"""
    zernikegrad(m, j, λ, 𝐱)

is the gradient of `zernike(m, j, λ, 𝐱)`.
"""
function zernikegrad(m, j::Int, λ, 𝐱::StaticVector{2})
    b = abs(m)
    x,y = 𝐱
    τ = 2norm_sqr(𝐱)-1
    s = im*sign(m)
    z = x + s*y
    # ∇[z^b * p(2r^2-1)] = b*z^(b-1)*p(2r^2-1) * [1,s] + 4z^b * p'(2r^2-1) * 𝐱
    ret = (2*(j+λ+b+1)*(iszero(j) ? zero(τ) : jacobip(j-1, λ+1, b+1, τ))*z^b) * SVector(x, y)
    iszero(b) ? ret : ret + (b*jacobip(j, λ, b, τ)*z^(b-1)) * SVector(1, s)
end

getindex(P::DiskCurlFree, 𝐱::StaticVector{2}, k::Int) = zernikegrad(P.m, k-1+iszero(P.m), P.a, 𝐱)


function diskcurlfreetovectormatrix(::Type{T}, m, a) where T
    if iszero(m)
        #   ∇P_j^(a, 0)(2r²-1) = e_r  d/dr P_j^(a, 0)(2r²-1) = 4 r P_j^(a, 0)'(2r^2-1) = 
        #   = e_r * 2r * (j+a+1) * P_{j-1}^(a+1, 1)(2r²-1)
        #   = [x,y] * 2 * (j+a+1) * P_{j-1}^(a+1, 1)(2r²-1)
        _BandedBlockBandedMatrix(unitblocks((2*(convert(T,a+1) .+ (1:∞)))'), BlockedOneTo(2:2:∞), (0,0), (0,0))
    else
        laddergradmatrix(T, a, abs(m))
    end
end

function \(Q::DiskVector{T}, C::DiskCurlFree{V}) where {T,V}
    (; m, a) = C
    @assert m == Q.m
    TV = promote_type(T,V)
    P = DiskVector{TV}(C)
    (Q \ P) * diskcurlfreetovectormatrix(TV, m, a)
end

_block_lower_ones(T) = _BandedBlockBandedMatrix(
    Ones{T}((Base.OneTo(2), blockedrange(Ones{Int}(∞)))),
    BlockedOneTo(1:2:∞), (1,-1), (1,0))

_block_lower_firsttwo(T) = _BandedBlockBandedMatrix(
    Fill(convert(T,2), (Base.OneTo(1), blockedrange(Ones{Int}(∞)))),
    BlockedOneTo(2:2:∞), (0,0), (0,0))

function \(W::DiskVector{T}, P::DiskWeightedCurlFree{V}) where {T,V}
    @assert W.m == P.m && W.𝐚 == (0,1)
    if iszero(W.m)
        _block_lower_firsttwo(promote_type(T,V))
    else
        _block_lower_ones(promote_type(T,V))
    end
end


function \(W::DiskVector{T1}, P::DiskCoWeightedCurlFree{T2}) where {T1,T2}
    T = promote_type(T1,T2)
    j = 0:∞
    m = W.m
    @assert m == P.m && W.𝐚 == (0,1)
    if iszero(m)
        _BandedBlockBandedMatrix(Fill(convert(T,2), (oneto(1), BlockedOneTo(oneto(∞)))), (BlockedOneTo(2:2:∞), BlockedOneTo(oneto(∞))), (0,0), (1,-1))
    else
        _BandedBlockBandedMatrix(BlockedArray(
                Vcat(
                    Vcat(-2abs(m), ((j .+ 1) .* (2j .+ (abs(m)+4)) ./ (2*(2j .+ (abs(m)+3)))))',
                    -2*(j .+ abs(m))'),
                (Base.OneTo(2), blockedrange(Ones{Int}(∞)))), (BlockedOneTo(1:2:∞), BlockedOneTo(oneto(∞))), (0,0), (1,0))
    end
end

function \(A::DiskVector{V}, B::Weighted{<:Any,<:DiskWeightedCurlFree{T}}) where {T,V}
    @assert A.𝐚 == (0,0)
    DiskVector{V}(A.m, (0,1)) \ B.P # happens to be identical
end
\(A::Weighted{<:Any,<:DiskVector}, B::Weighted{<:Any,<:AbstractDiskHodge}) = A.P \ B.P
function \(A::DiskVector{V}, B::Weighted{<:Any,<:DiskCoWeightedCurlFree{T}}) where {T,V}
    N = Weighted(DiskVector{V}(A.m, (0,1)))
    (A\ N) * (N \ B)
end

function grammatrix(K::Weighted{<:Any,<:DiskWeightedCurlFree{T}}) where T
    if iszero(K.P.m)
        Diagonal(convert(T,π)*weightedgrammatrix(Jacobi{T}(0,1)).diag)
    else
        Diagonal(convert(T,π)*weightedgrammatrix(Jacobi(0,abs(K.P.m)-1)).diag[2:end] /convert(T,2)^(abs(K.P.m)-2))
    end
end

function weightedgrammatrix(K::DiskWeightedCurlFree{T}) where T
    a = abs(K.m)
    j = 0:∞
    convert(T,π)*Diagonal((2j .+ (a+2)) ./ ((j .+ (a+1)) .* (j .+ 1)))
end

function weightedgrammatrix(K::DiskCoWeightedCurlFree{T}) where T
    a = abs(K.m)
    iszero(a) && return convert(T,π)/2 * weightedgrammatrix(Jacobi{T}(1,1))
    j = 0:∞
    convert(T,π)*Diagonal((2j .+ a) .* (2j .+ (a+2)) ./ (2j .+ (a+1)))
end

function weightedgrammatrix(N::DiskVector{T}) where T
    @assert N.𝐚 == (0,1)
    a = convert(T,abs(N.m))
    if iszero(a)
         convert(T,π) * Diagonal(BlockBroadcastVector{T}(vcat, unitblocks(weightedgrammatrix(Jacobi{T}(0,1)).diag/4),
            unitblocks(weightedgrammatrix(Jacobi{T}(1,1)).diag/8)))
    else
        j = 0:∞
        convert(T,π) * Diagonal(fourierblockinterlace(
                 (2j .+ (a+2)) .* (2j .+ a) ./ ((j .+ a) .* 𝔯.(j, a-1)),
                16* (2j .+ (a+2)) .* (2j .+ (a+3)) ./ (4*(j .+ 1) .* 𝔯.(j .+ 1, a-1))))
    end
end

@simplify function *(Pc::QuasiAdjoint{<:Any, <:DiskBasis}, Q::DiskBasis)
    P = parent(Pc)
    m = P.m
    @assert m == Q.m

    N = DiskBasis{real(promote_type(eltype(P), eltype(Q)))}(m)
    (N\P)' * grammatrix(N) * (N\Q)
end

@simplify function *(Nc::QuasiAdjoint{<:Any, <:Weighted{<:Any, <:DiskVector}}, K::Weighted{<:Any, <:AbstractDiskHodge})
    N = parent(Nc)
    (Nc*N) * (N \ K)
end

@simplify function *(Nc::QuasiAdjoint{<:Any, <:Weighted{<:Any, <:Union{DiskVector,AbstractDiskHodge}}}, K::Union{DiskVector,AbstractDiskHodge})
    if Nc'.P == K
        weightedgrammatrix(K)
    else
        error("implement")
    end
end

@simplify function *(Pc::QuasiAdjoint{<:Any, <:DiskVector}, Q::DiskVector)
    P = parent(Pc)
    m = P.m
    @assert m == Q.m
    P == Q && return grammatrix(P)
    T = real(eltype(promote_type(eltype(P), eltype(Q))))
    V = DiskVector{T}(m)
    (V\P)' * grammatrix(V) * (V\Q)
end

@simplify function *(Nc::QuasiAdjoint{<:Any, <:Weighted{<:Any, <:DiskVector}}, Q::DiskVector)
    N = parent(Nc)
    m = Q.m
    @assert m == N.P.m
    N.P == Q && return weightedgrammatrix(Q)
    T = real(eltype(promote_type(eltype(N), eltype(Q))))
    V = DiskVector{T}(m)
    (V\N)' * grammatrix(V) * (V\Q)
end

# inner products of DiskCurlFree are computed via the conversion to DiskVector
DiskVector{T}(C::DiskCurlFree) where T = DiskVector{T}(C.m, (C.a+1,C.a))
DiskVector(C::DiskCurlFree{T}) where T = DiskVector{T}(C)

@simplify function *(Cc::QuasiAdjoint{<:Any, <:DiskCurlFree}, D::DiskCurlFree)
    C = parent(Cc)
    C == D && return grammatrix(C)
    P,Q = DiskVector(C),DiskVector(D)
    (P\C)' * (P'Q) * (Q\D)
end

@simplify function *(Qc::QuasiAdjoint{<:Any, <:Union{DiskVector, Weighted{<:Any,<:DiskVector}}}, C::DiskCurlFree)
    P = DiskVector(C)
    (Qc*P) * (P\C)
end

"""
    grammatrix(C::DiskCurlFree)

is the (unweighted) Gram matrix of `C = DiskCurlFree(m, -1)`, which is diagonal: for `j ≥ 1` the
gradients are of polynomials vanishing on the boundary, so `⟨∇u, ∇v⟩ = -⟨u, Δv⟩` (and the `j = 0` term `zᵇ` is harmonic).
Other values of `a` are not supported.
"""
function grammatrix(C::DiskCurlFree{T}) where T
    (; m, a) = C
    a == -1 || throw(ArgumentError("grammatrix(::DiskCurlFree) is only supported for a = -1, got a = $a"))
    b = abs(m)
    # column k is ∇ of the degree j = k-1+iszero(m) element of DiskBasis(m, -1)
    Diagonal(unitblocks(_diskcurlfree_normsqr.(T, Int(iszero(b)):∞, b)))
end

# squared norm of ∇ of the degree j element of DiskBasis(m, -1), b = |m|: 4π(j+b)^2/(2j+b) for j ≥ 1, and 2πb for j = 0
_diskcurlfree_normsqr(::Type{T}, j, b) where T = convert(T,π) * (iszero(j) ? 2b : 4(j+b)^2/convert(T,2j+b))

# a column of a basis is expanded exactly, avoiding a transform. This means
# inner products of columns, e.g. C[:,k]'C[:,j], are computed via the Gram matrix.
const _DiskVectorBases = Union{DiskVector, DiskCurlFree}
function \(P::_DiskVectorBases, v::SubQuasiArray{<:Any,1,<:_DiskVectorBases,<:Tuple{Inclusion,Int}})
    Q = parent(v)
    k = parentindices(v)[2]
    ax = axes(Q,2)
    T = promote_type(eltype(eltype(P)), eltype(eltype(Q)))
    e = pad([zeros(T, k-1); one(T)], ax)
    P == Q ? e : (P \ Q) * e
end

function grammatrix(D::Weighted{<:Any,<:DiskCoWeightedCurlFree{T}}) where T
    V = DiskVector(D.P.m)
    (V\D)' * grammatrix(V) * (V\D)
end


    
####
# calculus
####

grad(f::AbstractQuasiArray) = grad_layout(MemoryLayout(f), f)
grad_layout(::ExpansionLayout, f) = grad(basis(f)) * coefficients(f)
curl(f::AbstractQuasiArray) = curl_layout(MemoryLayout(f), f)
curl_layout(::ExpansionLayout, f) = curl(basis(f)) * coefficients(f)
divergence(f::AbstractQuasiArray) = divergence_layout(MemoryLayout(f), f)
divergence_layout(::ExpansionLayout, f) = divergence(basis(f)) * coefficients(f)
function grad(W::Weighted{<:Any,<:DiskBasis{T}}) where {T}
    @assert W.P.a == 1
    Weighted(DiskWeightedCurlFree{T}(W.P.m)) * Diagonal(unitblocks(-(one(T):∞)))
end

"""
    grad(Z::DiskBasis)

represents the gradient of `Z = DiskBasis(m, a)`, expanded in `DiskCurlFree(m, (a+1,a))`.
"""
function grad(Z::DiskBasis{T}) where {T}
    (; a, m) = Z
    # the identity, shifted when m = 0 as the gradient of the constant vanishes
    G = DiskCurlFree{T}(m, a)
    if iszero(m)
        ApplyQuasiArray(*, G, unitblocks(OffDiagonal(Ones{T}(∞), 1)))
    else
        G
    end
end

function disknormalcurlmatrix(T, m)
    j = 0:∞
    if iszero(m)
        transpose(_BandedBlockBandedMatrix(unitblocks(-convert(T,2)*j)', (BlockedOneTo(2:2:∞), BlockedOneTo(oneto(∞))), (-1,1), (1,-1)))
    else
        d = -2*(2j .+ abs(m)) .* (2j .+ (abs(m)+1)) .* (2j .+ (abs(m)+2)) ./ 𝔯.(j,abs(m)-1) .* (im*sign(m))
        transpose(_BandedBlockBandedMatrix(BlockedArray(
                        Vcat(transpose(Vcat(d[1],-d[2:end])), transpose(d)),
                        (Base.OneTo(2), blockedrange(Ones{Int}(∞)))), 
                        (BlockedOneTo(1:2:∞), BlockedOneTo(oneto(∞))), (0,0), (1,0)))
    end
end


function curl(W::Weighted{<:Any,<:DiskVector{T}}) where T
    @assert W.P.𝐚 == (0,1)
    ApplyQuasiArray(*, DiskBasis{T}(W.P.m), disknormalcurlmatrix(T, W.P.m))
end
function curl(W::Weighted{<:Any,<:DiskCoWeightedCurlFree{T}}) where T
    j = 0:∞
    m = W.P.m
    if iszero(m)
        ApplyQuasiArray(*, DiskBasis{T}(m), 
            _BandedMatrix(convert(T,-4) * (1:∞)', ∞, 1, -1))
    else
        ApplyQuasiArray(*, DiskBasis{T}(m), 
            Diagonal((convert(T,2)j .+ abs(m)) .* (convert(T,2)j .+ (abs(m)+2)) * (im*sign(m))))
    end
end

function curl(𝐏::DiskVector{T}) where {T}
    m,(a₁,a) = 𝐏.m, 𝐏.𝐚
    @assert a₁ == a+1
    P = DiskBasis{T}(m, a+1)
    if iszero(m)
        P * _BandedBlockBandedMatrix(unitblocks(convert(T,2):2:∞)', axes(𝐏,2), (0,0), (1,-1))'
    else
        P * ((sign(m)im) * laddercurlmatrix(T, a, abs(m)-1))
    end
end


rotgrad(P::DiskBasis{T}) where T = DiskCoWeightedCurlFree{T}(P.m) * (iszero(P.m) ? _BandedMatrix((1:∞)', ∞, -1, 1) : im*sign(P.m)*Eye{T}(∞))

"""
    diskrotmatrix(T, m)

gives the coefficients of rotating by 90°, that is,
`[0 -1; 1 0] * DiskVector(m, (a+1,a)) == DiskVector(m, (a,a+1)) * diskrotmatrix(T, m)`.
"""
function diskrotmatrix(::Type{T}, m) where T
    ax = axes(DiskVector{T}(m), 2)
    if iszero(m)
        # [x,y] ↦ [-y,x] and [-y,x] ↦ -[x,y], i.e., each block is [0 -1; 1 0]
        z, o = Zeros{T}(1,∞), Ones{T}(1,∞)
        _BandedBlockBandedMatrix(BlockedMatrix(Vcat(vec(Vcat(z, -o))', z, vec(Vcat(o, z))'), (OneTo(3), ax)), ax, (0,0), (1,1))
    else
        # 𝐞_r ↦ 𝐞_θ and 𝐞_θ ↦ -𝐞_r swaps the components, matching swapping 𝐚 in vectorjacobip
        Diagonal(Fill(-im*sign(m)*one(T), (ax,)))
    end
end

"""
    divergence(𝐏::DiskVector)

represents the divergence of `𝐏 = DiskVector(m, (a,a+1))`, expanded in `DiskBasis(m, a+1)`.
"""
function divergence(𝐏::DiskVector{T}) where T
    m,(a,a₂) = 𝐏.m, 𝐏.𝐚
    @assert a₂ == a+1
    # R*𝐐 == 𝐏*diskrotmatrix(T, m) for R = [0 -1; 1 0] and 𝐐 = DiskVector(m, (a+1,a)), where R^2 == -I means
    # inv(diskrotmatrix(T, m)) == -diskrotmatrix(T, m). Hence as div(R*𝐮) == -curl(𝐮) we have
    # div(𝐏) == div(R*𝐐) * inv(diskrotmatrix(T, m)) == curl(𝐐) * diskrotmatrix(T, m)
    C = curl(DiskVector{T}(m, (a+1,a)))
    basis(C) * (coefficients(C) * diskrotmatrix(T, m))
end

"""
    diskdivergencematrix(T, m, a)

gives the coefficients of the divergence of `DiskVector(m, (a,a+1))` in `DiskBasis(m, a+1)`, that is,
the same matrix as `coefficients(divergence(DiskVector(m, (a,a+1))))` but as a block-banded matrix.
Block `J` of `DiskVector(m, (a,a+1))` has divergence a multiple of the element `J-1` of `DiskBasis(m, a+1)` when `m ≠ 0`
and of the element `J` when `m == 0`.
"""
function diskdivergencematrix(::Type{T}, m, a) where T
    if iszero(m)
        # div([x,y] * P_j^(a,1)(2r²-1)) = 2(j+1) * P_j^(a+1,0)(2r²-1) and [-y,x] * P_j^(a+1,1)(2r²-1) is divergence-free
        transpose(_BandedBlockBandedMatrix(unitblocks(convert(T,2):2:∞)', BlockedOneTo(2:2:∞), (0,0), (0,0)))
    else
        # as in divergence(::DiskVector), with (sign(m)*im) * (-im*sign(m)) == 1
        laddercurlmatrix(T, a, abs(m)-1)
    end
end


#####
# dot
#####

"""
    equivariantdotmatrix(V::DiskVector, c)

Return the block-banded coefficient operator `M` such that, for
`b = DiskVector(0) * c`, column `j` of `DiskBasis(V.m) * M` is the
pointwise dot product of `b` with column `j` of `V`. The coefficients
`c` must have finite support and `V` must be unweighted.
"""
function equivariantdotmatrix(V::DiskVector{T}, c::AbstractVector) where T
    @assert V.𝐚 == (0,0)
    k = abs(V.m)
    S = promote_type(T, real(eltype(c)))
    J = Jacobi{S}(0, k)
    # X and R± are blocked so that the products have the axes of DiskBasis(V.m) and V: wrapping the
    # products in unitblocks is lost when they are multiplied by E, as the multiplication flattens them
    X = unitblocks((jacobimatrix(J) + I)/2)
    p, q = _equivariantdotcoefficients(S, c)
    clenshaw(f) = _equivariantclenshaw(f, 1, X, 1)

    # Multiplication by t = r² shifts the right Jacobi weight by one.
    R⁻ = unitblocks((Weighted(J) \ Weighted(Jacobi{S}(0, k+1)))/2)
    ax = axes(V, 2)
    rows = axes(DiskBasis{S}(V.m), 2)
    onesrow = Ones{S}((Base.OneTo(1), rows))
    if iszero(k)
        # Each block contains x and x-perp times the same radial polynomial.
        Eᵣ = _BandedBlockBandedMatrix(onesrow, ax, (0,0), (0,0))'
        Eθ = _BandedBlockBandedMatrix(onesrow, ax, (0,0), (1,-1))'
        return clenshaw(p)*R⁻*Eᵣ + clenshaw(q)*R⁻*Eθ
    end

    # Odd columns are the (1,1) family. Even columns start one block later.
    R⁺ = unitblocks(J \ Jacobi{S}(0, k-1))
    first = Vcat(one(S), Zeros{S}(∞))
    rest = Vcat(zero(S), Ones{S}(∞))
    selectors = BlockedArray(Vcat(first', rest'), (Base.OneTo(2), rows))
    E⁺ = _BandedBlockBandedMatrix(selectors, ax, (0,0), (1,0))'
    E⁻ = _BandedBlockBandedMatrix(onesrow, ax, (1,-1), (0,0))'
    s = im*sign(V.m)
    clenshaw(p + s*q)*R⁺*E⁺ + clenshaw(p - s*q)*R⁻*E⁻
end

# b = DiskVector(0) * c is p(r²)𝐱 + q(r²)𝐱⊥, for p and q with coefficients c[1:2:end] and c[2:2:end] in jacobi(0, 1, 0..1).
# These are conjugated, as dot conjugates b.
function _equivariantdotcoefficients(::Type{S}, c::AbstractVector) where S
    data = paddeddata(c)
    coeffs = conj.(Complex{S}.(pad(data, 2max(1, cld(length(data), 2)))))
    coeffs[1:2:end], coeffs[2:2:end]
end

"""
    equivariantdotmatrix(V::DiskCurlFree, c)

Return the banded coefficient operator `M` such that, for
`b = DiskVector(0) * c`, column `j` of `DiskBasis(V.m) * M` is the
pointwise dot product of `b` with column `j` of `V = DiskCurlFree(m, -1)`.
The coefficients `c` must have finite support. Other values of `a` are not supported.
"""
function equivariantdotmatrix(V::DiskCurlFree{T}, c::AbstractVector) where T
    (; m, a) = V
    a == -1 || throw(ArgumentError("equivariantdotmatrix(::DiskCurlFree, c) is only supported for a = -1, got a = $a"))
    k = abs(m)
    S = promote_type(T, real(eltype(c)))
    J = Jacobi{S}(0, k)
    # each factor is blocked so that the products have the axes of DiskBasis(m) and V: wrapping a
    # product in unitblocks is lost when it is multiplied, as the multiplication flattens it
    X = unitblocks((jacobimatrix(J) + I)/2)
    p, q = _equivariantdotcoefficients(S, c)
    clenshaw(f) = _equivariantclenshaw(f, 1, X, 1)

    # Column j of V is ∇(zᵏ f(x)) for f = P_j^(-1,k) and x = 2r²-1, and b = p(r²)𝐱 + q(r²)𝐱⊥, so
    # b ⋅ ∇(zᵏ f) = zᵏ (p̄ (k f + 2(1+x) f′) + q̄ s k f), as 𝐱 ⋅ ∇ is r∂ᵣ and 𝐱⊥ ⋅ ∇ is ∂θ.
    # W is multiplication by 1+x, from Jacobi(0, k+1) to Jacobi(0, k).
    W = Weighted(J) \ Weighted(Jacobi{S}(0, k+1))
    if iszero(k)
        # 2(1+x) f′ = j (1+x) P_{j-1}^(0,1), and DiskCurlFree(0, -1) omits the constant, so starts at j = 1
        return clenshaw(p) * unitblocks(W) * unitblocks(Diagonal(one(S):∞))
    end
    C = J \ Jacobi{S}(-1, k)
    D = Jacobi{S}(0, k+1) \ diff(Jacobi{S}(-1, k))
    s = im*sign(m)
    clenshaw(p) * unitblocks(k*C + 2W*D) + clenshaw(s*k*q) * unitblocks(C)
end

# the coefficients of dot.(DiskVector(0) * c, V) in DiskBasis(V.m), computed via P = DiskVector(V.m)
_equivariantdotmatrix(P, V, c) = equivariantdotmatrix(P, c) * (P \ V)
# unless V = DiskCurlFree(m, -1), for which they are banded
_equivariantdotmatrix(::DiskVector, V::DiskCurlFree, c) = equivariantdotmatrix(V, c)

# whether _equivariantdotmatrix supports V: P \ V is not implemented for the other AbstractDiskHodge
_hasequivariantdotmatrix(::DiskVector) = true
_hasequivariantdotmatrix(V::DiskCurlFree) = V.a == -1
_hasequivariantdotmatrix(::AbstractDiskHodge) = false

# 𝐛 = DiskVector(0) * c is equivariant, so dot.(𝐛, V) for V = DiskVector(m) is in the span of DiskBasis(m)
function Base.broadcasted(::LazyQuasiArrayStyle{2}, ::typeof(dot), 𝐛::ApplyQuasiVector{<:Any,typeof(*),<:Tuple{DiskVector,AbstractVector}}, V::Union{DiskVector,AbstractDiskHodge})
    # otherwise 𝐛 is not equivariant, so dot.(𝐛, V) is not in the span of DiskBasis(V.m), or we cannot expand it: keep the lazy broadcast
    iszero(first(arguments(𝐛)).m) && _hasequivariantdotmatrix(V) || return layout_broadcasted(map(MemoryLayout, (𝐛, V)), dot, 𝐛, V)
    axes(𝐛,1) == axes(V,1) || throw(DimensionMismatch())
    P = DiskVector{real(eltype(eltype(𝐛)))}(V.m)
    M = _equivariantdotmatrix(P, V, DiskVector{real(eltype(eltype(𝐛)))}(0) \ 𝐛)
    # P * M would distribute over the sum in M, giving a sum of expansions rather than a single expansion in P
    ApplyQuasiMatrix(*, DiskBasis{real(eltype(M))}(V.m), M)
end