periodiccylinder(::Type{T}) where T = cartesianproduct(UnitDisk{T}(), FullSpace{T}())

struct PeriodicCylinderWeight{T,WEIGHT} <: Weight{T}
    disk::WEIGHT
end

PeriodicCylinderWeight{T}(diskweight) where T = PeriodicCylinderWeight{T,typeof(diskweight)}(diskweight)
PeriodicCylinderWeight(diskweight) = PeriodicCylinderWeight{eltype(diskweight)}(diskweight)
axes(::PeriodicCylinderWeight{T}) where T = (Inclusion(periodiccylinder(T)),)

Base.unsafe_getindex(w::PeriodicCylinderWeight{T}, (x,y,z)::SVector{3}) where T = w.disk[SVector(x,y)]
function getindex(P::PeriodicCylinderWeight{T}, 𝐱::SVector{3}) where {T}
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

Base.unsafe_getindex(w::PeriodicCylinderMatrixWeight{T}, (x,y,z)::SVector{3}) where T =
    [[w.vector[SVector(x,y)]; SVector(zero(T),zero(T))'] SVector(zero(T),zero(T), w.scalar[SVector(x,y)])]
function getindex(P::PeriodicCylinderMatrixWeight{T}, 𝐱::SVector{3}) where {T}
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

function getindex(P::PeriodicCylinderBasis, 𝐱::SVector{3}, j::Int)
    @boundscheck checkbounds(P, 𝐱, j)
    Base.unsafe_getindex(P, 𝐱, j)
end


==(A::PeriodicCylinderBasis, B::PeriodicCylinderBasis) = A.disk == B.disk && A.k == B.k

diskbasis(P::PeriodicCylinderBasis) = P.disk
Base.unsafe_getindex(P::PeriodicCylinderBasis{T}, (x,y,z)::SVector{3}, j::Int) where T = exp(im*P.k*z) * diskbasis(P)[SVector(x,y), j]

# evaluates the disk basis together, eg, P[𝐱, 1:n] costs O(n) for DiskBasis
function getindex(P::PeriodicCylinderBasis, (x,y,z)::SVector{3}, jr::AbstractVector{Int})
    @boundscheck checkbounds(P, SVector(x,y,z), jr)
    exp(im*P.k*z) * diskbasis(P)[SVector(x,y), jr]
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

axes(P::PeriodicCylinderVector{T}) where {T} = (Inclusion(periodiccylinder(real(T))), _blockinterlace_axes(axes(P.vector,2), axes(P.scalar, 2)))

==(A::PeriodicCylinderVector, B::PeriodicCylinderVector) = A.scalar == B.scalar && A.vector == B.vector && A.k == B.k
getindex(P::PeriodicCylinderVector, 𝐱::SVector{3}, j::Int) = P[𝐱, findblockindex(axes(P,2), j)]

function getindex(P::PeriodicCylinderVector, 𝐱::SVector{3}, Jk::BlockIndex)
    x,y,z = 𝐱
    J,k = Int(block(Jk)), blockindex(Jk)
    if isodd(J)
        SVector(diskvector(P)[SVector(x,y),Block((J+1)÷2)[k]]..., 0)
    else
        SVector(0,0, diskbasis(P)[SVector(x,y),J ÷ 2])
    end * exp(im*P.k*z)
end



grammatrix(P::PeriodicCylinderVector{T}) where T = 2convert(T,π) * blockinterlace(grammatrix(diskvector(P)), unitblocks(grammatrix(diskbasis(P))))
grammatrix(W::Weighted{<:Any,<:PeriodicCylinderVector{T}}) where T = 2convert(T,π) * blockinterlace(grammatrix(Weighted(diskvector(W.P))), unitblocks(grammatrix(Weighted(diskbasis(W.P)))))


function \(A::PeriodicCylinderVector, B::PeriodicCylinderVector)
    R_s = diskbasis(A) \ diskbasis(B)
    R_v = diskvector(A) \ diskvector(B)
    blockinterlace(R_v, unitblocks(R_s))
end

function \(A::PeriodicCylinderVector, W::Weighted{<:Any,<:PeriodicCylinderVector})
    B = W.P
    L_s = diskbasis(A) \ Weighted(diskbasis(B))
    L_v = diskvector(A) \ Weighted(diskvector(B))
    blockinterlace(L_v, unitblocks(L_s))
end


######
# calculus
######

function grad(Q::PeriodicCylinderBasis{T}) where T
    (; disk, k) = Q
    (; m, a) = disk
    ∇p = grad(disk)
    vector = basis(∇p)
    PeriodicCylinderVector(disk, vector, k) * BlockInterlace(
                   vector \ ∇p,
                    im*k*Eye{T}((axes(disk,2),)); dims=1)
end

"""
    curl(P::PeriodicCylinderVector)

represents the curl of `[𝐮; p] * exp(im*k*z)`, that is, `[im*k*R*𝐮 - R*∇p; curl(𝐮)] * exp(im*k*z)` where `R = [0 -1; 1 0]`.
Supports `p` in `DiskBasis(m, a)` and `𝐮` in `DiskVector(m, (a+1,a))`, i.e., `PeriodicCylinderVector(m, k, (a,a+1,a))`,
with the result expanded in `PeriodicCylinderVector(m, k, (a+1,a,a+1))`.
"""
function curl(P::PeriodicCylinderVector{T}) where T
    (; scalar, vector, k) = P
    m, a = scalar.m, scalar.a
    @assert vector == DiskVector{T}(m, (a+1,a))
    G = vector \ grad(scalar) # ∇p in DiskVector(m, (a+1,a))
    C = coefficients(curl(vector)) # curl(𝐮) in DiskBasis(m, a+1)
    R = diskrotmatrix(T, m) # R*𝐮 in DiskVector(m, (a,a+1))
    PeriodicCylinderVector(DiskBasis{T}(m, a+1), DiskVector{T}(m, (a,a+1)), k) *
        BlockInterlace(BlockInterlace(im*k*R, -R*G; dims=2),
                       BlockInterlace(C, Zeros{T}((axes(C,1), axes(G,2))); dims=2); dims=1)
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
    PeriodicCylinderBasis{T}(scalar, k) * BlockInterlace(coefficients(D), im*k*Eye((axes(scalar,2),)); dims=2)
end
