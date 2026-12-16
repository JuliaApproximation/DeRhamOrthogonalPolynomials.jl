periodiccylinder(::Type{T}) where T = cartesianproduct(UnitDisk{T}(), FullSpace{T}())

"""
    CylindricalCoordinate(r, θ, z)

represents the 3-vector `[r*cos(θ), r*sin(θ), z]`. Bases on the periodic cylinder evaluate their disk part at
`RadialCoordinate(r, θ)`, so use `r` and `θ` directly instead of recovering them from `x` and `y`.
"""
struct CylindricalCoordinate{T<:Real} <: StaticVector{3,T}
    r::T
    θ::T
    z::T
    CylindricalCoordinate{T}(r::T, θ::T, z::T) where T = new{T}(r, θ, z)
end

CylindricalCoordinate{T}(r, θ, z) where T = CylindricalCoordinate{T}(convert(T,r), convert(T,θ), convert(T,z))
CylindricalCoordinate(r::Real, θ::Real, z::Real) = CylindricalCoordinate{float(promote_type(typeof(r), typeof(θ), typeof(z)))}(r, θ, z)
CylindricalCoordinate{T}(𝐫::RadialCoordinate, z) where T = CylindricalCoordinate{T}(𝐫.r, 𝐫.θ, z)
CylindricalCoordinate(𝐫::RadialCoordinate, z::Real) = CylindricalCoordinate(𝐫.r, 𝐫.θ, z)

CylindricalCoordinate(𝐱::CylindricalCoordinate) = 𝐱
CylindricalCoordinate{T}(𝐱::CylindricalCoordinate) where T<:Real = CylindricalCoordinate{T}(𝐱.r, 𝐱.θ, 𝐱.z)
function CylindricalCoordinate{T}(𝐱::StaticVector{3,<:Real}) where T<:Real
    x,y,z = 𝐱
    CylindricalCoordinate{T}(hypot(x,y), atan(y,x), z)
end
CylindricalCoordinate(𝐱::StaticVector{3,T}) where T<:Real = CylindricalCoordinate{float(T)}(𝐱)

function getindex(𝐱::CylindricalCoordinate, k::Int)
    k == 1 && return 𝐱.r * cos(𝐱.θ)
    k == 2 && return 𝐱.r * sin(𝐱.θ)
    k == 3 && return 𝐱.z
    throw(BoundsError(𝐱, k))
end

# the projection of 𝐱 onto the disk, keeping the polar coordinates of a CylindricalCoordinate
_diskpoint(𝐱::StaticVector{3}) = SVector(𝐱[1], 𝐱[2])
_diskpoint(𝐱::CylindricalCoordinate) = RadialCoordinate(𝐱.r, 𝐱.θ)


struct PeriodicCylinderWeight{T,WEIGHT} <: Weight{T}
    disk::WEIGHT
end

PeriodicCylinderWeight{T}(diskweight) where T = PeriodicCylinderWeight{T,typeof(diskweight)}(diskweight)
PeriodicCylinderWeight(diskweight) = PeriodicCylinderWeight{eltype(diskweight)}(diskweight)
axes(::PeriodicCylinderWeight{T}) where T = (Inclusion(periodiccylinder(T)),)

Base.unsafe_getindex(w::PeriodicCylinderWeight{T}, 𝐱::StaticVector{3}) where T = w.disk[_diskpoint(𝐱)]
function getindex(P::PeriodicCylinderWeight{T}, 𝐱::StaticVector{3}) where {T}
    @boundscheck checkbounds(P, 𝐱)
    Base.unsafe_getindex(P, 𝐱)
end

struct PeriodicCylinderMatrixWeight{T,VECTOR,SCALAR} <: Weight{SMatrix{3,3,T,9}}
    vector::VECTOR
    scalar::SCALAR
end

PeriodicCylinderMatrixWeight{T}(vector, scalar) where T = PeriodicCylinderMatrixWeight{T,typeof(vector), typeof(scalar)}(vector, scalar)
PeriodicCylinderMatrixWeight(vector, scalar) = PeriodicCylinderMatrixWeight{promote_type(eltype(eltype(vector)), eltype(scalar))}(vector, scalar)
axes(::PeriodicCylinderMatrixWeight{T}) where T = (Inclusion(periodiccylinder(T)),)

function Base.unsafe_getindex(w::PeriodicCylinderMatrixWeight{T}, 𝐱::StaticVector{3}) where T
    𝐲 = _diskpoint(𝐱)
    [[w.vector[𝐲]; SVector(zero(T),zero(T))'] SVector(zero(T),zero(T), w.scalar[𝐲])]
end
function getindex(P::PeriodicCylinderMatrixWeight{T}, 𝐱::StaticVector{3}) where {T}
    @boundscheck checkbounds(P, 𝐱)
    Base.unsafe_getindex(P, 𝐱)
end


struct PeriodicCylinderBasis{T, DISK} <: Basis{Complex{T}}
    disk::DISK
    k::Int
end
PeriodicCylinderBasis{T}(basis::AbstractQuasiMatrix, k::Integer) where T = PeriodicCylinderBasis{T, typeof(basis)}(basis, k)
PeriodicCylinderBasis(basis::AbstractQuasiMatrix, k::Integer) = PeriodicCylinderBasis{real(eltype(basis))}(basis, k)
PeriodicCylinderBasis(m::Integer, k::Integer, a...) = PeriodicCylinderBasis(DiskBasis(m, a...), k)
PeriodicCylinderBasis{T}(m::Integer, k::Integer, a...) where T = PeriodicCylinderBasis{T}(DiskBasis{T}(m, a...), k)

axes(P::PeriodicCylinderBasis{T}) where T = (Inclusion(periodiccylinder(T)), axes(P.disk,2))

function getindex(P::PeriodicCylinderBasis, 𝐱::StaticVector{3}, j::Int)
    @boundscheck checkbounds(P, 𝐱, j)
    Base.unsafe_getindex(P, 𝐱, j)
end


==(A::PeriodicCylinderBasis, B::PeriodicCylinderBasis) = A.disk == B.disk && A.k == B.k

diskbasis(P::PeriodicCylinderBasis) = P.disk
Base.unsafe_getindex(P::PeriodicCylinderBasis{T}, 𝐱::StaticVector{3}, j::Int) where T = exp(im*P.k*𝐱[3]) * diskbasis(P)[_diskpoint(𝐱), j]

# evaluates the disk basis together, eg, P[𝐱, 1:n] costs O(n) for DiskBasis
function getindex(P::PeriodicCylinderBasis, 𝐱::StaticVector{3}, jr::AbstractVector{Int})
    @boundscheck checkbounds(P, 𝐱, jr)
    exp(im*P.k*𝐱[3]) * diskbasis(P)[_diskpoint(𝐱), jr]
end

# Points given as tuples are converted first, so that indexing by ranges uses the method above,
# instead of the generic fallback that evaluates entry-by-entry.
Base.@propagate_inbounds _getindex(::Type{Tuple{IND1,IND2}}, P::PeriodicCylinderBasis, (𝐱,J)::Tuple{Tuple,Any}) where {IND1<:StaticVector{3},IND2} =
    P[convert(IND1, 𝐱), J]


grammatrix(P::PeriodicCylinderBasis{T}) where T = 2convert(T,π) * grammatrix(diskbasis(P))
grammatrix(W::Weighted{<:Any, <:PeriodicCylinderBasis{T}}) where T = 2convert(T,π) * grammatrix(Weighted(diskbasis(W.P)))

orthogonalityweight(P::PeriodicCylinderBasis) = PeriodicCylinderWeight(orthogonalityweight(P.disk))

function \(P::PeriodicCylinderBasis, W::Weighted{<:Any, <:PeriodicCylinderBasis})
    @assert P.k == W.P.k
    diskbasis(P) \ Weighted(diskbasis(W.P))
end

function \(Q::PeriodicCylinderBasis, P::PeriodicCylinderBasis)
    @assert Q.k == P.k
    diskbasis(Q) \ diskbasis(P)
end


######
# Vector
######

"""
    PeriodicCylinderVector(m, k, (a,b,c)=(0,0,0))

is the basis of vector fields `[𝐮; 0] * exp(im*k*z)` for `𝐮` in `DiskVector(m, (b,c))` and `[0; 0; p] * exp(im*k*z)`
for `p` in `DiskBasis(m, a)`, with the blocks interlaced so that the degrees increase: when `m ≠ 0` these have degrees
`|m|-1, |m|+1, |m|+3, …` and `|m|, |m|+2, …` so the first block is in `DiskVector(m, (b,c))`, and when `m == 0` they
have degrees `1, 3, 5, …` and `0, 2, 4, …` so the first block is in `DiskBasis(m, a)`.
"""
struct PeriodicCylinderVector{T, DISKBas, DISKVec}  <: Basis{SVector{3,Complex{T}}}
    scalar::DISKBas
    vector::DISKVec
    k::Int
    function PeriodicCylinderVector{T, DISKBas, DISKVec}(scalar, vector, k) where {T, DISKBas, DISKVec}
        @assert scalar.m == vector.m
        new{T,DISKBas,DISKVec}(scalar, vector, k)
    end
end


PeriodicCylinderVector{T}(scalar::AbstractQuasiMatrix, vector::AbstractQuasiMatrix, k) where T = PeriodicCylinderVector{T, typeof(scalar), typeof(vector)}(scalar, vector, k)
PeriodicCylinderVector(scalar::AbstractQuasiMatrix, vector::AbstractQuasiMatrix, k) = PeriodicCylinderVector{promote_type(real(eltype(scalar)),real(eltype(eltype(vector))))}(scalar, vector, k)
PeriodicCylinderVector(m, k, (a,b,c)=(0,0,0)) = PeriodicCylinderVector(DiskBasis(m, a), DiskVector(m, (b,c)), k)
PeriodicCylinderVector{T}(m::Integer, k::Integer, (a,b,c)=(0,0,0)) where T = PeriodicCylinderVector{T}(DiskBasis{T}(m, a), DiskVector{T}(m, (b,c)), k)

diskvector(P::PeriodicCylinderVector) = P.vector
diskbasis(P::PeriodicCylinderVector) = P.scalar

orthogonalityweight(P::PeriodicCylinderVector) = PeriodicCylinderMatrixWeight(orthogonalityweight(P.vector), orthogonalityweight(P.scalar))

# Interlaces the blocks of 𝐮, for the (x,y) components in DiskVector(m), with those of p, for the z component in DiskBasis(m),
# in the order of PeriodicCylinderVector(m, k), so that the degrees increase: p comes first when m == 0, and 𝐮 otherwise.
cylinderinterlace(m, 𝐮, p; kwds...) = iszero(m) ? blockinterlace(p, 𝐮; kwds...) : blockinterlace(𝐮, p; kwds...)
cylinderinterlace_axes(m, 𝐮, p) = iszero(m) ? _blockinterlace_axes(p, 𝐮) : _blockinterlace_axes(𝐮, p)
# whether Block(J) of PeriodicCylinderVector(m, k) is in DiskVector(m), rather than DiskBasis(m)
_isvectorblock(m, J) = isodd(J) ≠ iszero(m)

twoblocks(m, v) = BlockedVector(v, iszero(m) ? Fill(2,length(v)÷2) : Vcat(1, Fill(2,length(v)÷2)))
function cylindervectorcolumn(C1, C2, j, ℓ)
    N = size(C1,1)-1
    @assert size(C1,1) == 2size(C2,1)
    m,k = laurentmode(j),laurentmode(ℓ)
    kr2 = disk_colsupport(N-1,j)
    𝐯 = twoblocks(m, C1[diskvector_colsupport(N-1,j),j,ℓ])
    v = isempty(kr2) ? 𝐯 : cylinderinterlace(m, 𝐯, unitblocks(C2[kr2,j,ℓ]))
end

axes(P::PeriodicCylinderVector{T}) where {T} = (Inclusion(periodiccylinder(real(T))), cylinderinterlace_axes(P.scalar.m, axes(P.vector,2), axes(P.scalar, 2)))

==(A::PeriodicCylinderVector, B::PeriodicCylinderVector) = A.scalar == B.scalar && A.vector == B.vector && A.k == B.k
getindex(P::PeriodicCylinderVector, 𝐱::StaticVector{3}, j::Int) = P[𝐱, findblockindex(axes(P,2), j)]

function getindex(P::PeriodicCylinderVector, 𝐱::StaticVector{3}, Jk::BlockIndex)
    𝐲 = _diskpoint(𝐱)
    J,k = Int(block(Jk)), blockindex(Jk)
    K = (J+1) ÷ 2 # the block of DiskVector(m) or DiskBasis(m)
    if _isvectorblock(diskbasis(P).m, J)
        SVector(diskvector(P)[𝐲,Block(K)[k]]..., 0)
    else
        SVector(0,0, diskbasis(P)[𝐲,K])
    end * exp(im*P.k*𝐱[3])
end



grammatrix(P::PeriodicCylinderVector{T}) where T = 2convert(T,π) * cylinderinterlace(diskbasis(P).m, grammatrix(diskvector(P)), unitblocks(grammatrix(diskbasis(P))))
grammatrix(W::Weighted{<:Any,<:PeriodicCylinderVector{T}}) where T = 2convert(T,π) * cylinderinterlace(diskbasis(W.P).m, grammatrix(Weighted(diskvector(W.P))), unitblocks(grammatrix(Weighted(diskbasis(W.P)))))


function \(A::PeriodicCylinderVector, B::PeriodicCylinderVector)
    R_s = diskbasis(A) \ diskbasis(B)
    R_v = diskvector(A) \ diskvector(B)
    cylinderinterlace(diskbasis(A).m, R_v, unitblocks(R_s))
end

function \(A::PeriodicCylinderVector, W::Weighted{<:Any,<:PeriodicCylinderVector})
    B = W.P
    L_s = diskbasis(A) \ Weighted(diskbasis(B))
    L_v = diskvector(A) \ Weighted(diskvector(B))
    cylinderinterlace(diskbasis(A).m, L_v, unitblocks(L_s))
end


######
# CurlFree
######

"""
    PeriodicCylinderCurlFree(m, k, a=0)

is the basis of curl-free vector fields on the periodic cylinder given by the gradients of the elements of
`PeriodicCylinderBasis(m, k, a)`, that is, `[∇p; im*k*p] * exp(im*k*z)` for `p` in `DiskBasis(m, a)`.
Its span is contained in that of `PeriodicCylinderVector(DiskBasis(m, a), DiskCurlFree(m, a), k)`.
When `m == k == 0` the gradient of the constant vanishes, so the first element is instead `[0,0,1]`,
which is curl-free but not the gradient of a periodic function.
"""
struct PeriodicCylinderCurlFree{T} <: Basis{SVector{3,Complex{T}}}
    m::Int
    k::Int
    a::Int
end

PeriodicCylinderCurlFree{T}(m::Integer, k::Integer) where T = PeriodicCylinderCurlFree{T}(m, k, 0)
PeriodicCylinderCurlFree(m::Integer, k::Integer, a...) = PeriodicCylinderCurlFree{Float64}(m, k, a...)

diskbasis(C::PeriodicCylinderCurlFree{T}) where T = DiskBasis{T}(C.m, C.a)
diskvector(C::PeriodicCylinderCurlFree{T}) where T = DiskCurlFree{T}(C.m, C.a)

PeriodicCylinderVector{T}(C::PeriodicCylinderCurlFree) where T = PeriodicCylinderVector{T}(DiskBasis{T}(C.m, C.a), DiskCurlFree{T}(C.m, C.a), C.k)
PeriodicCylinderVector(C::PeriodicCylinderCurlFree{T}) where T = PeriodicCylinderVector{T}(C)

axes(C::PeriodicCylinderCurlFree{T}) where T = (Inclusion(periodiccylinder(T)), axes(diskbasis(C),2))
==(A::PeriodicCylinderCurlFree, B::PeriodicCylinderCurlFree) = A.m == B.m && A.k == B.k && A.a == B.a
# methods returning a constant are compiled without running their body, so are never counted as covered
==(::PeriodicCylinderCurlFree, ::PeriodicCylinderVector) = false # COV_EXCL_LINE
==(::PeriodicCylinderVector, ::PeriodicCylinderCurlFree) = false # COV_EXCL_LINE
orthogonalityweight(C::PeriodicCylinderCurlFree) = orthogonalityweight(PeriodicCylinderVector(C))

function getindex(C::PeriodicCylinderCurlFree, 𝐱::StaticVector{3}, j::Int)
    @boundscheck checkbounds(C, 𝐱, j)
    Base.unsafe_getindex(C, 𝐱, j)
end

# when m = k = 0 the first element is [0,0,1] instead of the gradient of the constant, which vanishes
_hasconstantfield(C::PeriodicCylinderCurlFree) = iszero(C.m) && iszero(C.k)

# ∇[p * exp(im*k*z)] = [∇p; im*k*p] * exp(im*k*z) for p = DiskBasis(m, a)[:,j]
function Base.unsafe_getindex(C::PeriodicCylinderCurlFree{T}, 𝐱::StaticVector{3}, j::Int) where T
    (; m, k, a) = C
    _hasconstantfield(C) && isone(j) && return SVector{3,Complex{T}}(0, 0, 1)
    𝐲 = _diskpoint(𝐱)
    SVector(zernikegrad(m, j-1, a, 𝐲)..., im*k*zernike(m, j-1, a, 𝐲)) * exp(im*k*𝐱[3])
end

function \(V::PeriodicCylinderVector, C::PeriodicCylinderCurlFree{T}) where T
    @assert V.k == C.k
    W = PeriodicCylinderVector(C)
    V == W || return (V \ W) * (W \ C)
    # the gradient of DiskBasis(m, a) is expanded in DiskCurlFree(m, a), shifted when m = 0 as the gradient of the constant vanishes
    disk = diskbasis(C)
    # the z-components are im*k*p, except for [0,0,1] when m = k = 0, as the first element of DiskBasis(0, a) is 1
    Z = _hasconstantfield(C) ? Diagonal(unitblocks(Vcat(one(T), Zeros{T}(∞)))) : im*C.k*Eye{T}((axes(disk,2),))
    cylinderinterlace(C.m, diskvector(C) \ grad(disk), Z; dims=1)
end

# the conversion is exact, so V \ (C * c) is simplified to (V \ C) * c instead of computed via a transform
LazyArrays.simplifiable(::typeof(\), ::PeriodicCylinderVector, ::PeriodicCylinderCurlFree) = Val(true)

# ⟨∇[p * exp(im*k*z)], ∇[q * exp(im*k*z)]⟩ = 2π * (⟨∇p, ∇q⟩ + k^2 * ⟨p, q⟩)
function grammatrix(C::PeriodicCylinderCurlFree{T}) where T
    disk = diskbasis(C)
    ∇p = grad(disk)
    G = grammatrix(disk)
    # when m = k = 0, [0,0,1] is orthogonal to the other elements, which have vanishing z-components
    Gz = _hasconstantfield(C) ? Diagonal(unitblocks(Vcat(G[1,1], Zeros{T}(∞)))) : abs2(C.k) * G
    2convert(T,π) * (∇p'∇p + Gz)
end


######
# DivergenceFree
######

"""
    PeriodicCylinderDivergenceFree(m, k, a=0)

is a basis of the divergence-free vector fields on the periodic cylinder in the span of `PeriodicCylinderVector(m, k, (a+1,a,a+1))`,
which includes the curl of `PeriodicCylinderVector(m, k, (a,a+1,a))`. When `k ≠ 0` the elements are
`[𝐮; im*divergence(𝐮)/k] * exp(im*k*z)`, that is, the curl of `[R'𝐮/(im*k); 0] * exp(im*k*z)`, for `𝐮` in `DiskVector(m, (a,a+1))`,
where `R = [0 -1; 1 0]`. When `k == 0` the divergence of `𝐮` must vanish, so the elements are instead `[R*∇p; 0]` for `∇p`
in `DiskCurlFree(m, a)` and `[0; 0; q]` for `q` in `DiskBasis(m, a+1)`, interlaced so that the degrees match the blocks of
`DiskVector(m)`: when `m ≠ 0` the first element is `[R*∇p; 0]`, and when `m == 0` it is `[0; 0; q]`.
"""
struct PeriodicCylinderDivergenceFree{T} <: Basis{SVector{3,Complex{T}}}
    m::Int
    k::Int
    a::Int
end

PeriodicCylinderDivergenceFree{T}(m::Integer, k::Integer) where T = PeriodicCylinderDivergenceFree{T}(m, k, 0)
PeriodicCylinderDivergenceFree(m::Integer, k::Integer, a...) = PeriodicCylinderDivergenceFree{Float64}(m, k, a...)

diskvector(D::PeriodicCylinderDivergenceFree{T}) where T = DiskVector{T}(D.m, (D.a,D.a+1))

PeriodicCylinderVector{T}(D::PeriodicCylinderDivergenceFree) where T = PeriodicCylinderVector{T}(D.m, D.k, (D.a+1,D.a,D.a+1))
PeriodicCylinderVector(D::PeriodicCylinderDivergenceFree{T}) where T = PeriodicCylinderVector{T}(D)

axes(D::PeriodicCylinderDivergenceFree{T}) where T = (Inclusion(periodiccylinder(T)), axes(diskvector(D),2))
==(A::PeriodicCylinderDivergenceFree, B::PeriodicCylinderDivergenceFree) = A.m == B.m && A.k == B.k && A.a == B.a
# methods returning a constant are compiled without running their body, so are never counted as covered
==(::PeriodicCylinderDivergenceFree, ::PeriodicCylinderVector) = false # COV_EXCL_LINE
==(::PeriodicCylinderVector, ::PeriodicCylinderDivergenceFree) = false # COV_EXCL_LINE

function getindex(D::PeriodicCylinderDivergenceFree, 𝐱::StaticVector{3}, j::Int)
    @boundscheck checkbounds(D, 𝐱, j)
    Base.unsafe_getindex(D, 𝐱, j)
end

function Base.unsafe_getindex(D::PeriodicCylinderDivergenceFree{T}, 𝐱::StaticVector{3}, j::Int) where T
    (; m, k, a) = D
    𝐲 = _diskpoint(𝐱)
    if iszero(k)
        # when m ≠ 0 the odd elements are [R*∇p; 0] and the even elements are [0; 0; q], and vice versa when m == 0
        J = (j+1)÷2 # the index within the [R*∇p; 0] or [0; 0; q] elements
        if isodd(j) == iszero(m)
            SVector(0, 0, zernike(m, J-1, a+1, 𝐲)) # DiskBasis(m, a+1)[𝐲, J]
        else
            ∇p = zernikegrad(m, J-!iszero(m), a, 𝐲) # DiskCurlFree(m, a)[𝐲, J]
            SVector(-∇p[2], ∇p[1], 0)
        end
    else
        Jj = findblockindex(axes(D,2), j)
        𝐮 = diskvector(D)[𝐲, Jj]
        # divergence(𝐮) is a multiple of the element K of DiskBasis(m, a+1), and vanishes when K == 0
        K = Int(block(Jj)) - !iszero(m)
        divu = iszero(K) ? zero(eltype(𝐮)) : diskdivergencematrix(T, m, a)[K, j] * zernike(m, K-1, a+1, 𝐲)
        SVector(𝐮..., im*divu/k)
    end * exp(im*k*𝐱[3])
end

# When k == 0, (E_h, E_q) map the coefficients in PeriodicCylinderDivergenceFree(m, 0, a) to those of
# the [R*∇p; 0] elements, that is, in R*DiskCurlFree(m, a), and of the [0; 0; q] elements, that is, in DiskBasis(m, a+1).
function _divergencefreeselection(::Type{T}, m) where T
    ax = axes(DiskVector{T}(m), 2)
    sz = (unitblocks(oneto(∞)), ax)
    data(row...) = BlockedMatrix(Vcat(row...), (OneTo(length(row)), ax))
    if iszero(m)
        # block J is ([0; 0; q_J], [R*∇p_J; 0])
        E_h = _BandedBlockBandedMatrix(data(Ones{T}(1,∞)), sz, (0,0), (-1,1))
        E_q = _BandedBlockBandedMatrix(data(Ones{T}(1,∞)), sz, (0,0), (0,0))
    else
        # block 1 is [R*∇p_1; 0] and block J ≥ 2 is ([0; 0; q_{J-1}], [R*∇p_J; 0])
        E_h = _BandedBlockBandedMatrix(data(Ones{T}(1,∞), Vcat(one(T), Zeros{T}(∞))'), sz, (0,0), (0,1))
        E_q = _BandedBlockBandedMatrix(data(Ones{T}(1,∞)), sz, (-1,1), (0,0))
    end
    E_h, E_q
end

function \(V::PeriodicCylinderVector, D::PeriodicCylinderDivergenceFree{T}) where T
    @assert V.k == D.k
    W = PeriodicCylinderVector(D)
    V == W || return (V \ W) * (W \ D)
    (; m, k, a) = D
    if iszero(k)
        # R*DiskCurlFree(m, a) == DiskVector(m, (a,a+1)) * diskrotmatrix(T, m) * diskcurlfreetovectormatrix(T, m, a)
        E_h, E_q = _divergencefreeselection(T, m)
        cylinderinterlace(m, diskrotmatrix(T, m) * diskcurlfreetovectormatrix(T, m, a) * E_h, E_q; dims=1)
    else
        cylinderinterlace(m, Eye{T}((axes(D,2),)), (im/k) * diskdivergencematrix(T, m, a); dims=1)
    end
end

# the conversion is exact, so V \ (D * c) is simplified to (V \ D) * c instead of computed via a transform
LazyArrays.simplifiable(::typeof(\), ::PeriodicCylinderVector, ::PeriodicCylinderDivergenceFree) = Val(true)

"""
    grammatrix(D::PeriodicCylinderDivergenceFree)

is the (unweighted) Gram matrix of `D = PeriodicCylinderDivergenceFree(m, k, -1)`, computed via the conversion to
`PeriodicCylinderVector(m, k, (0,-1,0))`. Other values of `a` are not supported.
"""
function grammatrix(D::PeriodicCylinderDivergenceFree)
    D.a == -1 || throw(ArgumentError("grammatrix(::PeriodicCylinderDivergenceFree) is only supported for a = -1, got a = $(D.a)"))
    V = PeriodicCylinderVector(D)
    R = V \ D
    R' * grammatrix(V) * R
end


######
# calculus
######

"""
    grad(Q::PeriodicCylinderBasis)

represents the gradient of `Q = PeriodicCylinderBasis(m, k, a)`, expanded in `PeriodicCylinderCurlFree(m, k, a)`.
"""
function grad(Q::PeriodicCylinderBasis{T}) where T
    (; disk, k) = Q
    (; m, a) = disk
    C = PeriodicCylinderCurlFree{T}(m, k, a)
    if _hasconstantfield(C)
        # the gradient of the constant vanishes, so the first element [0,0,1] of C is not used
        ApplyQuasiArray(*, C, Diagonal(unitblocks(Vcat(zero(T), Ones{T}(∞)))))
    else
        C
    end
end

"""
    curl(P::PeriodicCylinderVector)

represents the curl of `[𝐮; p] * exp(im*k*z)`, that is, `[im*k*R*𝐮 - R*∇p; curl(𝐮)] * exp(im*k*z)` where `R = [0 -1; 1 0]`.
Supports `p` in `DiskBasis(m, a)` and `𝐮` in `DiskVector(m, (a+1,a))`, i.e., `PeriodicCylinderVector(m, k, (a,a+1,a))`,
with the result expanded in `PeriodicCylinderDivergenceFree(m, k, a)`, whose span is contained in that of `PeriodicCylinderVector(m, k, (a+1,a,a+1))`.
"""
function curl(P::PeriodicCylinderVector{T}) where T
    (; scalar, vector, k) = P
    m, a = scalar.m, scalar.a
    @assert vector == DiskVector{T}(m, (a+1,a))
    D = PeriodicCylinderDivergenceFree{T}(m, k, a)
    if iszero(k)
        # -R*∇p is expanded in the [R*∇p; 0] elements, shifted when m = 0 as the gradient of the constant vanishes,
        # and curl(𝐮) in the [0; 0; q] elements
        E_h, E_q = _divergencefreeselection(T, m)
        C = coefficients(curl(vector)) # curl(𝐮) in DiskBasis(m, a+1)
        G = iszero(m) ? -E_h' * unitblocks(OffDiagonal(Ones{T}(∞), 1)) : -E_h'
        D * cylinderinterlace(m, E_q' * C, G; dims=2)
    else
        # the elements are determined by their first two components, im*k*R*𝐮 - R*∇p
        G = vector \ grad(scalar) # ∇p in DiskVector(m, (a+1,a))
        R = diskrotmatrix(T, m) # R*𝐮 in DiskVector(m, (a,a+1))
        D * cylinderinterlace(m, im*k*R, -R*G; dims=2)
    end
end

"""
    divergence(P::PeriodicCylinderVector)

represents the divergence of `[𝐮; p] * exp(im*k*z)`, that is, `(divergence(𝐮) + im*k*p) * exp(im*k*z)`.
Supports `𝐮` in `DiskVector(m, (a,a+1))` and `p` in `DiskBasis(m, a+1)`, i.e., `PeriodicCylinderVector(m, k, (a+1,a,a+1))`,
with the result expanded in `PeriodicCylinderBasis(m, k, a+1)`.
"""
function divergence(P::PeriodicCylinderVector{T}) where T
    (; scalar, vector, k) = P
    D = divergence(vector)
    @assert basis(D) == scalar
    PeriodicCylinderBasis{T}(scalar, k) * cylinderinterlace(scalar.m, coefficients(D), im*k*Eye((axes(scalar,2),)); dims=2)
end
