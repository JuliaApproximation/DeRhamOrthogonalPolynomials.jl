"""
    BallZernikeWeight(a)

represents the weight `(1-r^2)^a` on the unit ball, for `r = norm(𝐱)`.
"""
const BallZernikeWeight{T} = HyperZernikeWeight{3,T}
BallZernikeWeight(a) = BallZernikeWeight{Float64}(a)

"""
    BallVectorWeight((a,b))

represents the matrix weight `T^a * N^b` on the unit ball, where `T = I - 𝐱*𝐱'` and `N = (1-r^2)*I + 𝐱*𝐱'`.
"""
const BallVectorWeight{T} = HyperBallVectorWeight{3,T,9}
BallVectorWeight{T}() where T = BallVectorWeight{T}((0,0))
BallVectorWeight(𝐚...) = BallVectorWeight{Float64}(𝐚...)


const AbstractBallBasis{T} = AbstractHyperZernike{3,T}


"""
    BallBasis(ℓ, m, a=0)

is orthogonal wrt `(1-r^2)^a` on the unit ball. Its `j`-th element is

    r^ℓ * Y_ℓ^m(𝐱/r) * P_{j-1}^{(a,ℓ+1/2)}(2r^2-1)

where `Y_ℓ^m` is the orthonormal spherical harmonic and `P_n^{(a,b)}` is a Jacobi polynomial.
"""
struct BallBasis{T} <: AbstractBallBasis{T}
    ℓ::Int
    m::Int
    a::Int
end

BallBasis{T}(ℓ, m) where T = BallBasis{T}(ℓ, m, 0)
BallBasis(ℓ, m, a...) = BallBasis{Float64}(ℓ, m, a...)


==(A::BallBasis, B::BallBasis) = A.a == B.a && A.ℓ == B.ℓ && A.m == B.m
==(A::Weighted{<:Any, <:BallBasis}, B::BallBasis) = iszero(A.P.a) && A.P == B
==(B::BallBasis, A::Weighted{<:Any, <:BallBasis}) = A == B

function zernike(ℓ, m, j::Int, λ, 𝐱::StaticVector{3,T}) where T
    r² = LinearAlgebra.norm_sqr(𝐱)
    harmonicpolynomial(ℓ, m, 𝐱) * jacobip(j, λ, ℓ+one(real(T))/2, 2r²-1)
end

Base.unsafe_getindex(P::BallBasis, 𝐱::StaticVector{3}, j::Int) = zernike(P.ℓ, P.m, j-1, P.a, 𝐱)

# evaluates the radial parts together with the forward recurrence of the Jacobi polynomials,
# so that P[𝐱, 1:n] costs O(n) operations, instead of O(n) for each of the n entries
function getindex(P::BallBasis, 𝐱::StaticVector{3}, jr::AbstractVector{Int})
    @boundscheck checkbounds(P, 𝐱, jr)
    z = 2norm_sqr(𝐱)-1
    S = polynomialtype(typeof(P.a), typeof(z))
    J = Jacobi{S}(P.a, P.ℓ+one(S)/2) # the same Jacobi polynomials as jacobip in zernike
    harmonicpolynomial(P.ℓ, P.m, 𝐱) * Base.unsafe_getindex(J, z, jr)
end

# the radial parts of BallBasis(ℓ, m, a) are Jacobi(a, ℓ+1/2) in z = 2r^2-1
_balljacobi(::Type{T}, P::BallBasis) where T = Jacobi{T}(P.a, P.ℓ+one(T)/2)

function grammatrix(P::BallBasis{T}) where T
    if P.a == 0
        # Y_ℓ^m are orthonormal on the sphere and ∫_0^1 r^(2ℓ+2) P_j^{(0,ℓ+1/2)}(2r^2-1)^2 dr = 1/(4j+2ℓ+3)
        Diagonal(unitblocks(one(T) ./ (4*(0:∞) .+ (2P.ℓ+3))))
    else
        Q = BallBasis{T}(P.ℓ, P.m)
        R = Q \ P
        R' * grammatrix(Q) * R
    end
end

orthogonalityweight(P::BallBasis{T}) where {T} = BallZernikeWeight{T}(P.a)


function \(P::BallBasis{T}, W::Weighted{<:Any, <:BallBasis{V}}) where {T,V}
    @assert P.ℓ == W.P.ℓ && P.m == W.P.m
    S = promote_type(T, V)
    b = W.P.a
    # (1-r^2)^b = ((1-z)/2)^b for z = 2r^2-1
    unitblocks((_balljacobi(S, P) \ HalfWeighted{:a}(_balljacobi(S, W.P))) / convert(S,2)^b)
end

function \(Q::BallBasis{T}, P::BallBasis{V}) where {T,V}
    @assert Q.ℓ == P.ℓ && Q.m == P.m
    S = promote_type(T, V)
    unitblocks(_balljacobi(S, Q) \ _balljacobi(S, P))
end


function grammatrix(W::Weighted{<:Any,<:BallBasis{T}}) where T
    P = BallBasis{T}(W.P.ℓ, W.P.m)
    L = P\W
    L' * grammatrix(P) * L
end

@simplify function *(Wc::QuasiAdjoint{<:Any, <:Weighted{<:Any, <:BallBasis}}, P::BallBasis)
    W = parent(Wc)
    @assert W.P.ℓ == P.ℓ && W.P.m == P.m
    T = real(promote_type(eltype(W), eltype(P)))
    Q = BallBasis{T}(P.ℓ, P.m)
    L = Q \ W
    R = Q \ P
    L' * grammatrix(Q) * R
end

@simplify function *(Pc::QuasiAdjoint{<:Any, <:BallBasis}, Q::BallBasis)
    P = parent(Pc)
    @assert P.ℓ == Q.ℓ && P.m == Q.m
    N = BallBasis{real(promote_type(eltype(P), eltype(Q)))}(P.ℓ, P.m)
    (N\P)' * grammatrix(N) * (N\Q)
end

function vectorzernike(::typeof(+), ℓ, m, j, 𝐱::StaticVector{3})
    r² = LinearAlgebra.norm_sqr(𝐱) # = s
    jacobip(j, 0, ℓ+3/2, 2r²-1) * vectorharmonicpolynomialu(ℓ, m, 𝐱)
end

function vectorzernike(::typeof(-), ℓ, m, j, 𝐱::StaticVector{3})
    r² = LinearAlgebra.norm_sqr(𝐱) # = s
    jacobip(j, 0, ℓ-1/2, 2r²-1) * vectorharmonicpolynomials(ℓ, m, 𝐱)
end

function vectorzernike(::typeof(×), ℓ, m, j, 𝐱::StaticVector{3})
    r² = LinearAlgebra.norm_sqr(𝐱) # = s
    jacobip(j, 0, ℓ+1/2, 2r²-1) * vectorharmonicpolynomialx(ℓ, m, 𝐱)
end


"""
    BallVector(ℓ, m, 𝐚=(0,0))

is a basis of vector-valued polynomials on the unit ball with spherical harmonic mode `(ℓ, m)` that is orthogonal wrt
`BallVectorWeight(𝐚)`. Only `𝐚 = (0,0)` is implemented, in which case it consists of the ordinary vector Zernike
polynomials (see `vectorzernike`)

    Z⁺_j = P_j^{(0,ℓ+3/2)}(2r^2-1) * 𝐔_ℓ^m(𝐱)    of degree ℓ+1+2j,
    Z⁻_j = P_j^{(0,ℓ-1/2)}(2r^2-1) * 𝐒_ℓ^m(𝐱)    of degree ℓ-1+2j, for ℓ ≥ 1,
    Zˣ_j = P_j^{(0,ℓ+1/2)}(2r^2-1) * 𝐗_ℓ^m(𝐱)    of degree ℓ+2j,   for ℓ ≥ 1,

where `𝐒_ℓ^m = ∇(r^ℓ * Y_ℓ^m)`, `𝐗_ℓ^m = 𝐱 × 𝐒_ℓ^m` and `𝐔_ℓ^m = r^ℓ * Y_ℓ^m * 𝐱 - r^2/(2ℓ+1) * 𝐒_ℓ^m`.

Each block contains the polynomials of a single degree, and blocks that would be empty are omitted.
For `ℓ ≥ 1` the `K`-th block has degree `ℓ+K-2` and is `Z⁺_{i-1}, Z⁻_i` for `K = 2i+1` (just `Z⁻_0` for `K = 1`)
and `Zˣ_i` for `K = 2i+2`, so that the blocks have sizes `1, 1, 2, 1, 2, …` and the `k`-th entry is
`Z⁻_i, Zˣ_i, Z⁺_i` for `k = 3i+1, 3i+2, 3i+3`. For `ℓ = 0` only `Z⁺` is present and the `K`-th block is `Z⁺_{K-1}`,
of degree `2K-1`.
"""
struct BallVector{T} <: AbstractHyperBallVector{3,T}
    ℓ::Int
    m::Int
    𝐚::NTuple{2,Int}
end

BallVector{T}(ℓ, m) where T = BallVector{T}(ℓ, m, (0,0))
BallVector(ℓ, m, 𝐚...) = BallVector{Float64}(ℓ, m, 𝐚...)

# the last index of each block, K for ℓ = 0 (sizes 1,1,1,…) and (3K-1)÷2 for ℓ ≥ 1 (sizes 1,1,2,1,2,…)
_ballvectorblocklasts(ℓ) = (2:(iszero(ℓ) ? 2 : 3):∞) .÷ 2

axes(P::BallVector{T}) where T = (Inclusion(EuclideanUnitBall{3,T}()), BlockedOneTo(_ballvectorblocklasts(P.ℓ)))

==(A::BallVector, B::BallVector) = A.ℓ == B.ℓ && A.m == B.m && A.𝐚 == B.𝐚
==(A::Weighted{<:Any,<:BallVector}, B::BallVector) = A.P.𝐚 == (0,0) && A.P == B
==(A::BallVector, B::Weighted{<:Any,<:BallVector}) = B == A

orthogonalityweight(P::BallVector{T}) where T = BallVectorWeight{T}(P.𝐚)

_checkballvectorweight(P::BallVector) =
    P.𝐚 == (0,0) || throw(ArgumentError("BallVector is only implemented for 𝐚 = (0,0), got $(P.𝐚)"))

function Base.unsafe_getindex(P::BallVector, 𝐱::StaticVector{3}, k::Int)
    _checkballvectorweight(P)
    ℓ,m = P.ℓ,P.m
    iszero(ℓ) && return vectorzernike(+, ℓ, m, k-1, 𝐱)
    i,r = divrem(k-1, 3) # the entries are Z⁻_0, Zˣ_0, Z⁺_0, Z⁻_1, Zˣ_1, Z⁺_1, …
    if r == 0
        vectorzernike(-, ℓ, m, i, 𝐱)
    elseif r == 1
        vectorzernike(×, ℓ, m, i, 𝐱)
    else
        vectorzernike(+, ℓ, m, i, 𝐱)
    end
end

function getindex(P::BallVector, 𝐱::StaticVector{3}, k::Int)
    @boundscheck checkbounds(P, 𝐱, k)
    Base.unsafe_getindex(P, 𝐱, k)
end

getindex(P::BallVector, 𝐱::StaticVector{3}, Kk::BlockIndex{1}) = P[𝐱, axes(P,2)[Kk]]

function grammatrix(P::BallVector{T}) where T
    _checkballvectorweight(P)
    ℓ = P.ℓ
    # For p_j = P_j^{(0,β)}(2s-1) and 𝐕 homogeneous of degree β-1/2 we have ∫_B |p_j(r^2) 𝐕(𝐱)|^2 d𝐱 = c/(4j+2β+2)
    # where c = ∫_S^2 |𝐕|^2 dσ = (ℓ+1)/(2ℓ+1), ℓ(2ℓ+1), ℓ(ℓ+1) for 𝐔, 𝐒, 𝐗.
    j = 0:∞
    d = if iszero(ℓ)
        one(T) ./ (4j .+ 5)
    else
        # the entries are Z⁻_j, Zˣ_j, Z⁺_j for j = 0, 1, …
        BlockBroadcastVector{T}(vcat,
            unitblocks(convert(T,ℓ*(2ℓ+1)) ./ (4j .+ (2ℓ+1))),
            unitblocks(convert(T,ℓ*(ℓ+1)) ./ (4j .+ (2ℓ+3))),
            unitblocks(convert(T,ℓ+1)/(2ℓ+1) ./ (4j .+ (2ℓ+5))))
    end
    Diagonal(BlockedVector(d, (axes(P,2),)))
end

@simplify function *(Pc::QuasiAdjoint{<:Any, <:BallVector}, Q::BallVector)
    P = parent(Pc)
    @assert P.ℓ == Q.ℓ && P.m == Q.m
    P == Q || error("implement")
    grammatrix(P)
end


function zernikegrad(ℓ, m, j::Int, λ, 𝐱::StaticVector{3,T}) where T
    m == ℓ == j == 0 && return zero(complex(T))*𝐱
    r² = LinearAlgebra.norm_sqr(𝐱)
    vectorharmonicpolynomials(ℓ, m, 𝐱) * jacobip(j, λ, ℓ+one(real(T))/2, 2r²-1) + (iszero(j) ? 0 : 2 * (j+λ+ℓ+T(3)/2) * jacobip(j-1, λ+1, ℓ+real(T(3))/2, 2r²-1) * harmonicpolynomial(ℓ, m, 𝐱)) * 𝐱
end