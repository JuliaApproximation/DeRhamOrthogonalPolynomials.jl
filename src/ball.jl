"""
    BallZernikeWeight(a)

represents the weight `(1-r^2)^a` on the unit ball, for `r = norm(𝐱)`.
"""
const BallZernikeWeight{T} = HyperZernikeWeight{3,T}
BallZernikeWeight(a) = BallZernikeWeight{Float64}(a)

const BallVectorWeight{T} = HyperBallVectorWeight{3,T,9}
BallVectorWeight() = BallVectorWeight{Float64}()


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


function zernikegrad(ℓ, m, j::Int, λ, 𝐱::StaticVector{3,T}) where T
    m == ℓ == j == 0 && return zero(complex(T))*𝐱
    r² = LinearAlgebra.norm_sqr(𝐱)
    vectorharmonicpolynomials(ℓ, m, 𝐱) * jacobip(j, λ, ℓ+one(real(T))/2, 2r²-1) + (iszero(j) ? 0 : 2 * (j+λ+ℓ+T(3)/2) * jacobip(j-1, λ+1, ℓ+real(T(3))/2, 2r²-1) * harmonicpolynomial(ℓ, m, 𝐱)) * 𝐱
end