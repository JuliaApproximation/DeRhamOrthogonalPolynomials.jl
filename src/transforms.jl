## These are built on ComplexZernike from MultivariateOrthogonalPolynomials.
# Columns are ordered m = 0, -1, 1, -2, 2, ….

_complexzernikemode(c::Integer) = isodd(c) ? c ÷ 2 : -(c ÷ 2)
_complexzernikecolumn(m::Integer) = m > 0 ? 2m+1 : max(1, -2m)

# total degree of the r-th element of DiskVector(m), or of Weighted(DiskVector(m, 𝐰)) for 𝐰 = (0,1), (1,0), (1,1)
_diskvectordegree(m, r, 𝐰=(0,0)) = iszero(m) ? 2((r-1) ÷ 2) + 1 + 2𝐰[2-isodd(r)] : 2(r ÷ 2) + abs(m) - 1 + 2max(𝐰...)

# total degree of the term with coefficient g[r] in disk2diskmatrix
_diskmatrixdegree(r) = 2((r+1) ÷ 4)

# plans compute coefficients in DiskVector(m, (a,a)) with ComplexZernike(0, a), then convert to 𝐚
function _diskvectorplanweight(𝐚, weighted=false)
    a₁,a₂ = 𝐚
    if weighted
        𝐚 ∈ ((0,1), (1,0), (1,1)) || error("Not implemented for Weighted(DiskVector) with 𝐚 = $𝐚")
        0
    elseif a₁ == a₂ ≥ -1
        max(a₁, 0)
    elseif abs(a₁-a₂) == 1 && min(a₁,a₂) ≥ -1
        max(a₁, a₂)
    else
        error("Not implemented for DiskVector with 𝐚 = $𝐚")
    end
end

# conversions from 𝐚 to (a,a) for each column
function _diskvectorconversions(T, 𝐚, weighted, N)
    a = _diskvectorplanweight(𝐚, weighted)
    !weighted && 𝐚 == (a,a) && return nothing
    Ñ = N ÷ 2 + 1
    if weighted
        [LowerTriangular((DiskVector{T}(m) \ Weighted(DiskVector{T}(m, 𝐚)))[1:2Ñ,1:2Ñ]) for m in _complexzernikemode.(1:4Ñ-1)]
    else
        [UpperTriangular((DiskVector{T}(m, (a,a)) \ DiskVector{T}(m, 𝐚))[1:2Ñ,1:2Ñ]) for m in _complexzernikemode.(1:4Ñ-1)]
    end
end

"""
    disk2diskvector(F₁, F₂)

converts the `ComplexZernike(a)` coefficients `F₁`, `F₂` of the components of a vector field to its coefficients
in `DiskVector(m, (a,a))`, with column `j` for `m = (-1)^iseven(j) * j ÷ 2`.
"""
function disk2diskvector(F₁::AbstractMatrix, F₂::AbstractMatrix)
    @assert size(F₁) == size(F₂)
    n, ncols = size(F₁)
    F₋, F₊ = pad(F₁ - im*F₂, n, ncols+4), pad(F₁ + im*F₂, n, ncols+4) # u₁ - im*u₂ and u₁ + im*u₂
    G = zeros(eltype(F₋), 2n, ncols+2) # a field of degree n has modes up to n+1
    for j in 1:ncols+2
        m = _complexzernikemode(j)
        if iszero(m)
            # u₁ ± im*u₂ is r*exp(±im*θ) for 𝐮 = r*𝐞_r and ±im*r*exp(±im*θ) for 𝐮 = r*𝐞_θ
            for k in 1:n
                A,B = F₋[k, 2], F₊[k, 3]
                G[2k-1,j] = (A + B)/2
                G[2k, j] = im*(A - B)/2
            end
        else
            # for s = sign(m), u₁ - im*s*u₂ is the type-1 part, of mode m-s, and u₁ + im*s*u₂ the type-2 part, of mode m+s
            A, B = m > 0 ? (F₋, F₊) : (F₊, F₋)
            c₁, c₂ = _complexzernikecolumn(m - sign(m)), _complexzernikecolumn(m + sign(m))
            for k in 1:n
                G[2k-1, j] = A[k, c₁]/2
                G[2k, j] = B[k, c₂]/2
            end
        end
    end
    G
end

# dims lists the dimensions of the rows and columns of the slices that the plans act on
function _checkslicedims(dims, nd=typemax(Int))
    dims isa NTuple{2,Int} && allunique(dims) && all(d -> 1 ≤ d ≤ nd, dims) ||
        throw(ArgumentError("dims must be a pair of distinct dimensions of the array, such as (1,2) or (1,3), got $dims"))
    dims
end

# applies f, which maps matrices to matrices, to the slices of A with rows along dims[1] and columns along dims[2],
# e.g. to A[:,k,:] for every k when dims = (1,3). The slices of the result are the values of f.
function _mapslices(f, A::AbstractArray, dims::NTuple{2,Int})
    _checkslicedims(dims, ndims(A))
    ndims(A) == 2 && dims == (1,2) && return f(A)
    rest = Tuple(k for k in 1:ndims(A) if k ∉ dims)
    perm = (dims..., rest...)
    B = reshape(permutedims(A, perm), size(A, dims[1]), size(A, dims[2]), :)
    G = stack(f(B[:,:,k]) for k in axes(B,3))
    permutedims(reshape(G, size(G,1), size(G,2), map(k -> size(A,k), rest)...), invperm(perm))
end

# zernikegrid(N) is n × (4n-3) for n = N ÷ 2 + 1, which DiskVectorPlan(2n-1) resolves exactly
function _zernikegriddegree((n, m)::NTuple{2,Int})
    m == 4n-3 || throw(DimensionMismatch("the slices must be n × (4n-3), the size of zernikegrid(2n-1), got $n × $m"))
    2n-1
end

"""
    DiskVectorPlan(N, 𝐚=(0,0); weighted=false, dims=(1,2))

transforms from `zernikegrid(N)` to the coefficients in `DiskVector(m, 𝐚)` for all `m`.

The plan acts on the slices of an array spanned by `dims`, with the rows along `dims[1]` and the columns along
`dims[2]`: for example, `dims = (1,3)` transforms `F[:,k,:]` for every `k`, and the result has the coefficients
of `F[:,k,:]` in `G[:,k,:]`. See also [`plan_diskvectortransform`](@ref), which determines `N` from the array.
"""
struct DiskVectorPlan{T,PLAN,CONV}
    plan::PLAN
    N::Int
    𝐚::NTuple{2,Int}
    weighted::Bool
    R::CONV
    dims::NTuple{2,Int}
end

function DiskVectorPlan{T}(N::Integer, 𝐚::NTuple{2,Integer}; weighted::Bool=false, dims=(1,2)) where T<:Real
    a = _diskvectorplanweight(𝐚, weighted)
    pl = ComplexZernikeTransform{T}(N, a)
    R = _diskvectorconversions(T, 𝐚, weighted, N)
    DiskVectorPlan{T,typeof(pl),typeof(R)}(pl, N, 𝐚, weighted, R, _checkslicedims(dims))
end
DiskVectorPlan{T}(N::Integer, a::Integer=0; kws...) where T<:Real = DiskVectorPlan{T}(N, (a,a); kws...)
DiskVectorPlan(N::Integer, 𝐚=0; kws...) = DiskVectorPlan{Float64}(N, 𝐚; kws...)

"""
    plan_diskvectortransform(F, 𝐚=(0,0); weighted=false, dims=(1,2))

plans the transform from values of a vector field on `zernikegrid(N)` to its coefficients in `DiskVector(m, 𝐚)`
for all `m`, that is, the `DiskVectorPlan(N, 𝐚; weighted, dims)` whose slices have the size of those of `F`.
As for the plans in FastTransforms, `dims` lists the dimensions of the rows and columns of the slices, which must be
`n × (4n-3)`, the size of `zernikegrid(2n-1)`: for example, `dims = (1,3)` transforms `F[:,k,:]` for every `k`.
See also [`plan_diskvectoritransform`](@ref), which plans the inverse.
"""
plan_diskvectortransform(F::AbstractArray{V}, 𝐚=0; dims=(1,2), kws...) where V<:StaticVector{2} =
    DiskVectorPlan{float(real(eltype(V)))}(_zernikegriddegree(map(k -> size(F,k), _checkslicedims(dims, ndims(F)))), 𝐚; dims, kws...)

*(P::DiskVectorPlan, F::AbstractArray{<:StaticVector{2}}) = _mapslices(F -> _diskvectortransform(P, F), F, P.dims)

function _diskvectortransform(P::DiskVectorPlan, F::AbstractMatrix)
    G = disk2diskvector(P.plan * getindex.(F, 1), P.plan * getindex.(F, 2))
    for j in axes(G,2)
        m = _complexzernikemode(j)
        G[_diskvectordegree.(m, axes(G,1)) .> P.N-1, j] .= 0
        isnothing(P.R) || (G[:,j] = P.R[j] \ G[:,j])
        P.weighted && (G[_diskvectordegree.(m, axes(G,1), Ref(P.𝐚)) .> P.N-1, j] .= 0) # the weight raises the degree
    end
    G
end


## Inverse transforms

"""
    diskvector2disk(G)

is the inverse of `disk2diskvector`, converting the coefficients `G` in `DiskVector(m, (a,a))`, with column `j` for
`m = (-1)^iseven(j) * j ÷ 2`, to the `ComplexZernike(a)` coefficients `(F₁, F₂)` of the components.
"""
function diskvector2disk(G::AbstractMatrix)
    n,ncols = cld(size(G,1), 2), size(G,2)
    G = pad(G, 2n, ncols)
    F₋ = zeros(complex(eltype(G)), n, ncols-2) # u₁ - im*u₂
    F₊ = zeros(complex(eltype(G)), n, ncols-2) # u₁ + im*u₂
    for j in 1:ncols
        m = _complexzernikemode(j)
        if iszero(m)
            for k in 1:n
                cʳ,cᶿ = G[2k-1,j], G[2k,j]
                F₋[k,2] = cʳ - im*cᶿ
                F₊[k,3] = cʳ + im*cᶿ
            end
        else
            A,B = m > 0 ? (F₋,F₊) : (F₊,F₋)
            c₁,c₂ = _complexzernikecolumn(m - sign(m)), _complexzernikecolumn(m + sign(m))
            if c₁ ≤ ncols-2
                for k in 1:n
                    A[k,c₁] = 2G[2k-1,j]
                end
            end
            if c₂ ≤ ncols-2
                for k in 1:n
                    B[k,c₂] = 2G[2k,j]
                end
            end
        end
    end
    (F₋ + F₊)/2, im*(F₋ - F₊)/2
end

"""
    DiskVectorIPlan(N, 𝐚=(0,0); weighted=false, dims=(1,2))

is the inverse of `DiskVectorPlan(N, 𝐚; weighted, dims)`, ignoring coefficients of degree above `2(N ÷ 2)`.
"""
struct DiskVectorIPlan{T,CONV}
    plan::ComplexZernikeITransform{T}
    𝐚::NTuple{2,Int}
    weighted::Bool
    R::CONV
    dims::NTuple{2,Int}
end

function DiskVectorIPlan{T}(N::Integer, 𝐚::NTuple{2,Integer}; weighted::Bool=false, dims=(1,2)) where T<:Real
    a = _diskvectorplanweight(𝐚, weighted)
    DiskVectorIPlan(ComplexZernikeITransform{T}(N, a), 𝐚, weighted, _diskvectorconversions(T, 𝐚, weighted, N), _checkslicedims(dims))
end
DiskVectorIPlan{T}(N::Integer, a::Integer=0; kws...) where T<:Real = DiskVectorIPlan{T}(N, (a,a); kws...)
DiskVectorIPlan(N::Integer, 𝐚=0; kws...) = DiskVectorIPlan{Float64}(N, 𝐚; kws...)

inv(P::DiskVectorPlan{T}) where T =
    DiskVectorIPlan(inv(P.plan), P.𝐚, P.weighted, P.R, P.dims)
inv(P::DiskVectorIPlan{T}) where T = DiskVectorPlan{T}(P.plan.N, P.𝐚; weighted=P.weighted, dims=P.dims)

# the coefficients computed by DiskVectorPlan(2n-1) are 2n × (4n-1)
function _diskvectorcoefficientsdegree((r, c)::NTuple{2,Int})
    iseven(r) && c == 2r-1 || throw(DimensionMismatch("the slices must be 2n × (4n-1), the size of the coefficients computed by DiskVectorPlan(2n-1), got $r × $c"))
    r-1
end

"""
    plan_diskvectoritransform(G, 𝐚=(0,0); weighted=false, dims=(1,2))

plans the inverse of [`plan_diskvectortransform`](@ref), from the coefficients `G` in `DiskVector(m, 𝐚)` for all `m`
to the values of the vector field on `zernikegrid(N)`, that is, the `DiskVectorIPlan(N, 𝐚; weighted, dims)` whose slices
have the size of those of `G`. As for `plan_diskvectortransform`, `dims` lists the dimensions of the rows and columns of
the slices, which must be `2n × (4n-1)`, the size of the coefficients computed by `DiskVectorPlan(2n-1)`.
"""
plan_diskvectoritransform(G::AbstractArray{<:Number}, 𝐚=0; dims=(1,2), kws...) =
    DiskVectorIPlan{float(real(eltype(G)))}(_diskvectorcoefficientsdegree(map(k -> size(G,k), _checkslicedims(dims, ndims(G)))), 𝐚; dims, kws...)

*(P::DiskVectorIPlan, G::AbstractArray) = _mapslices(G -> _idiskvectortransform(P, G), G, P.dims)

function _idiskvectortransform(P::DiskVectorIPlan, G::AbstractMatrix)
    # the coefficients of degree at most 2Ñ-2, in the 2Ñ × (4Ñ-1) layout of the plan
    Ñ = P.plan.N ÷ 2 + 1
    𝐰 = P.weighted ? P.𝐚 : (0,0)
    G₀ = zeros(complex(eltype(G)), 2Ñ, 4Ñ-1)
    for j in axes(G,2), r in axes(G,1)
        _diskvectordegree(_complexzernikemode(j), r, 𝐰) ≤ 2Ñ-2 && (G₀[r,j] = G[r,j])
    end
    if !isnothing(P.R) # convert the columns to DiskVector(m, (a,a))
        for j in axes(G₀,2)
            G₀[:,j] = P.R[j] * G₀[:,j]
        end
    end
    F₁,F₂ = diskvector2disk(G₀)
    SVector.(P.plan * F₁, P.plan * F₂)
end


"""
    DiskVectorModePlan(P::DiskVectorPlan, m, n)

transforms from `zernikegrid(P.N)` to the first `n` coefficients in `DiskVector(m, P.𝐚)`, discarding the other modes,
so it only recovers fields in the span of `DiskVector(m, P.𝐚)`, e.g. equivariant fields for `m = 0`.
"""
struct DiskVectorModePlan{T,PLAN}
    plan::PLAN
    m::Int
    n::Int
end

DiskVectorModePlan(P::DiskVectorPlan{T}, m::Int, n::Int) where T = DiskVectorModePlan{T,typeof(P)}(P, m, n)

Base.eltype(::Type{<:DiskVectorModePlan{T}}) where T = Complex{T}
Base.size(P::DiskVectorModePlan) = (P.n,)
Base.size(P::DiskVectorModePlan, k::Integer) = k == 1 ? P.n : 1

*(P::DiskVectorModePlan, F::AbstractMatrix{<:StaticVector{2}}) = (P.plan * F)[1:P.n, _complexzernikecolumn(P.m)]

# Block(N) of DiskVector(m, 𝐚) has degree at most d, the degree of its last element, which DiskVectorPlan(d+1) resolves exactly
_diskvectorplansize(P::DiskVector, N::Block{1}) = _diskvectordegree(P.m, last(axes(P,2)[N])) + 1

grid(P::DiskVector{T}, N::Block{1}) where T = grid(Zernike{T}(), Block(_diskvectorplansize(P, N)))
grid(P::DiskVector, n::Integer) = grid(P, findblock(axes(P,2), n))

plan_transform(P::DiskVector{T}, (N,)::Tuple{Block{1}}, dims=1) where T =
    DiskVectorModePlan(DiskVectorPlan{T}(_diskvectorplansize(P, N), P.𝐚), P.m, last(axes(P,2)[N]))
plan_transform(P::DiskVector{T}, (n,)::Tuple{Int}, dims=1) where T =
    DiskVectorModePlan(DiskVectorPlan{T}(_diskvectorplansize(P, findblock(axes(P,2), n)), P.𝐚), P.m, n)

# The coefficients are complex anyway, so the basis need not be promoted. This allows transforming functions whose
# values are any StaticVector{2}, e.g. 𝐱 -> 𝐱, whose values are RadialCoordinate, which does not promote with SVector.
AbstractQuasiArray{V}(P::DiskVector) where V<:StaticVector{2} = P
AbstractQuasiMatrix{V}(P::DiskVector) where V<:StaticVector{2} = P


#####
# Equivariant matrix transforms
#####

"""
    disk2diskmatrix(F₁₁, F₁₂, F₂₁, F₂₂)

converts the `ComplexZernike()` coefficients `Fᵢⱼ` of the entries `Aᵢⱼ` of a matrix field `A` to the coefficients `g` of its
equivariant part `α(r^2)*I + δ(r^2)*ρ(π/2) + β(r^2)*Σ + γ(r^2)*ρ(π/2)*Σ`, with `Σ = [x^2-y^2 2x*y; 2x*y y^2-x^2]`:
`g[4k-3:4k]` are the `k`-th coefficients of `α` and `δ` in `jacobi(0, 0, 0..1)` and of `β` and `γ` in `jacobi(0, 2, 0..1)`.
"""
function disk2diskmatrix(F₁₁::AbstractMatrix, F₁₂::AbstractMatrix, F₂₁::AbstractMatrix, F₂₂::AbstractMatrix)
    @assert size(F₁₁) == size(F₁₂) == size(F₂₁) == size(F₂₂)
    n,ncols = size(F₁₁)
    # A = α*I + δ*ρ(π/2) + β*Σ + γ*ρ(π/2)*Σ has A₁₁ + A₂₂ = 2α, A₂₁ - A₁₂ = 2δ and (A₁₁ - A₂₂) ∓ im*(A₁₂ + A₂₁) = 2(β ∓ im*γ)*r^2*exp(∓2im*θ)
    F₋ = pad((F₁₁ - F₂₂ - im*(F₁₂ + F₂₁))/2, n, ncols+4)
    F₊ = pad((F₁₁ - F₂₂ + im*(F₁₂ + F₂₁))/2, n, ncols+4)
    c₋,c₊ = _complexzernikecolumn(-2), _complexzernikecolumn(2)
    g = zeros(eltype(F₋), 4n)
    for k in 1:n
        A,B = F₋[k,c₋], F₊[k,c₊]
        g[4k-3] = (F₁₁[k,1] + F₂₂[k,1])/2
        g[4k-2] = (F₂₁[k,1] - F₁₂[k,1])/2
        g[4k-1] = (A + B)/2
        g[4k] = im*(A - B)/2
    end
    g
end

disk2diskmatrix(F₁₁::ModalTrav, F₁₂::ModalTrav, F₂₁::ModalTrav, F₂₂::ModalTrav) = disk2diskmatrix(F₁₁.matrix, F₁₂.matrix, F₂₁.matrix, F₂₂.matrix)

"""
    diskmatrix2disk(g)

is the inverse of `disk2diskmatrix`, returning the `ComplexZernike()` coefficients `(F₁₁, F₁₂, F₂₁, F₂₂)` of the entries.
"""
function diskmatrix2disk(g::AbstractVector)
    n = cld(length(g), 4)
    g = pad(g, 4n)
    c₋,c₊ = _complexzernikecolumn(-2), _complexzernikecolumn(2)
    F₁₁,F₁₂,F₂₁,F₂₂ = ntuple(_ -> zeros(complex(eltype(g)), n, c₊), 4)
    for k in 1:n
        α,δ,β,γ = g[4k-3], g[4k-2], g[4k-1], g[4k]
        A,B = (β - im*γ)/2, (β + im*γ)/2
        F₁₁[k,1], F₁₂[k,1], F₂₁[k,1], F₂₂[k,1] = α, -δ, δ, α
        F₁₁[k,c₋], F₁₂[k,c₋], F₂₁[k,c₋], F₂₂[k,c₋] = A, im*A, im*A, -A
        F₁₁[k,c₊], F₁₂[k,c₊], F₂₁[k,c₊], F₂₂[k,c₊] = B, -im*B, -im*B, -B
    end
    F₁₁,F₁₂,F₂₁,F₂₂
end

"""
    DiskMatrixPlan(N)

transforms from `zernikegrid(N)` to the coefficients of the equivariant part, as in `disk2diskmatrix`. It is exact up to degree `N-1`.
"""
struct DiskMatrixPlan{T,PLAN}
    plan::PLAN
    N::Int
end

function DiskMatrixPlan{T}(N::Integer) where T<:Real
    pl = plan_transform(ComplexZernike{Complex{T}}(), (Block(N),))
    DiskMatrixPlan{T,typeof(pl)}(pl, N)
end
DiskMatrixPlan(N::Integer) = DiskMatrixPlan{Float64}(N)

function *(P::DiskMatrixPlan, F::AbstractMatrix{<:StaticMatrix{2,2}})
    g = disk2diskmatrix(P.plan * getindex.(F, 1, 1), P.plan * getindex.(F, 1, 2), P.plan * getindex.(F, 2, 1), P.plan * getindex.(F, 2, 2))
    g[_diskmatrixdegree.(eachindex(g)) .> P.N-1] .= 0
    g
end

"""
    DiskMatrixIPlan(N)

is the inverse of `DiskMatrixPlan(N)`, ignoring coefficients of degree above `2(N ÷ 2)`.
"""
struct DiskMatrixIPlan{T}
    plan::ComplexZernikeITransform{T}
end

DiskMatrixIPlan{T}(N::Integer) where T<:Real = DiskMatrixIPlan(ComplexZernikeITransform{T}(N))
DiskMatrixIPlan(N::Integer) = DiskMatrixIPlan{Float64}(N)

inv(P::DiskMatrixPlan{T}) where T = DiskMatrixIPlan{T}(P.N)
inv(P::DiskMatrixIPlan{T}) where T = DiskMatrixPlan{T}(P.plan.N)

function *(P::DiskMatrixIPlan, g::AbstractVector)
    F₁₁,F₁₂,F₂₁,F₂₂ = diskmatrix2disk(g)
    SMatrix{2,2}.(P.plan * pad(F₁₁, size(P.plan)...), P.plan * pad(F₂₁, size(P.plan)...),
                  P.plan * pad(F₁₂, size(P.plan)...), P.plan * pad(F₂₂, size(P.plan)...))
end


"""
    EquivariantDiskMatrixPlan(P::DiskMatrixPlan, n)

transforms from `zernikegrid(P.N)` to the first `n` coefficients in `EquivariantDiskMatrix()`, which are real for real data.
"""
struct EquivariantDiskMatrixPlan{T,PLAN}
    plan::PLAN
    n::Int
end

EquivariantDiskMatrixPlan{T}(P::DiskMatrixPlan, n::Int) where T = EquivariantDiskMatrixPlan{T,typeof(P)}(P, n)

Base.eltype(::Type{<:EquivariantDiskMatrixPlan{T}}) where T = T
Base.size(P::EquivariantDiskMatrixPlan) = (P.n,)
Base.size(P::EquivariantDiskMatrixPlan, k::Integer) = k == 1 ? P.n : 1

function *(P::EquivariantDiskMatrixPlan, F::AbstractMatrix{<:StaticMatrix{2,2}})
    g = (P.plan * F)[1:P.n]
    eltype(eltype(F)) <: Real ? real(g) : g
end

# Block(N) of EquivariantDiskMatrix() has degree 2N-2, which DiskMatrixPlan(2N-1) resolves exactly
grid(E::EquivariantDiskMatrix{T}, N::Block{1}) where T = grid(Zernike{real(T)}(), Block(2Int(N)-1))
grid(E::EquivariantDiskMatrix, n::Integer) = grid(E, findblock(axes(E,2), n))

plan_transform(E::EquivariantDiskMatrix{T}, (N,)::Tuple{Block{1}}, dims=1) where T =
    EquivariantDiskMatrixPlan{T}(DiskMatrixPlan{real(T)}(2Int(N)-1), last(axes(E,2)[N]))
plan_transform(E::EquivariantDiskMatrix{T}, (n,)::Tuple{Int}, dims=1) where T =
    EquivariantDiskMatrixPlan{T}(DiskMatrixPlan{real(T)}(2Int(findblock(axes(E,2), n))-1), n)


#####
# Periodic cylinder transforms
#####

"""
    periodiccylindergrid([T,] N, M)

is the grid of points `CylindricalCoordinate(r, θ, z)` for `RadialCoordinate(r, θ)` in `zernikegrid(N)` and `z` in
`grid(Laurent(), M)`, that is, `M` equispaced points in `[0, 2π)`, as used by `PeriodicCylinderVectorPlan(N, M)`.
"""
periodiccylindergrid(::Type{T}, N::Integer, M::Integer) where T<:Real =
    [CylindricalCoordinate{T}(𝐫, z) for 𝐫 in zernikegrid(T, N), z in grid(Laurent{Complex{T}}(), M)]
periodiccylindergrid(N::Integer, M::Integer) = periodiccylindergrid(Float64, N, M)

# total degree of the j-th element of DiskBasis(m, a)
_diskbasisdegree(m, j) = abs(m) + 2(j-1)

# conversions from DiskBasis(m, a) to DiskBasis(m, max(a,0)) for each of the ncols columns of the n × ncols
# ComplexZernikeTransform coefficients, which are in DiskBasis(m, b) for b ≥ 0
function _diskbasisconversions(T, a, n, ncols)
    b = max(a, 0)
    a == b && return nothing
    [UpperTriangular((DiskBasis{T}(m, b) \ DiskBasis{T}(m, a))[1:n,1:n]) for m in _complexzernikemode.(1:ncols)]
end

# whether each of the first n elements of PeriodicCylinderVector(m, k) is in DiskVector(m), rather than DiskBasis(m)
function _periodiccylindervectorisvector(::Type{T}, m, n) where T
    ax = axes(PeriodicCylinderVector{T}(m, 0), 2)
    [isodd(Int(block(findblockindex(ax, r)))) for r in 1:n]
end

"""
    PeriodicCylinderVectorPlan(N, M, 𝐚=(0,0,0))

transforms from `periodiccylindergrid(N, M)` to the coefficients `G` in `PeriodicCylinderVector(m, k, 𝐚)` for all `m` and `k`,
where `G[:,j,l]` are the coefficients for `m = (-1)^iseven(j) * j ÷ 2` and `k = (-1)^iseven(l) * l ÷ 2`.
It is exact for fields of degree at most `N-1` in `(x,y)` and with `|k| ≤ (M-1) ÷ 2`.
"""
struct PeriodicCylinderVectorPlan{T,FOURIER,VECTOR,SCALAR,CONV}
    fourier::FOURIER # Laurent transform in z
    vector::VECTOR # DiskVectorPlan for the (x,y) components
    scalar::SCALAR # ComplexZernikeTransform for the z component, applied to each slice in z
    R::CONV
    N::Int
    M::Int
    𝐚::NTuple{3,Int}
end

function PeriodicCylinderVectorPlan{T}(N::Integer, M::Integer, (a,b,c)::NTuple{3,Integer}=(0,0,0)) where T<:Real
    a ≥ -1 || error("Not implemented for PeriodicCylinderVector with 𝐚 = $((a,b,c))")
    sz = size(zernikegrid(T, N))
    fourier = plan_transform(Laurent{Complex{T}}(), (sz..., M), 3)
    vector = DiskVectorPlan{T}(N, (b,c); dims=(1,2))
    scalar = NDimsPlan(ComplexZernikeTransform{T}(N, max(a,0)), (sz..., M), ((1,2),))
    R = _diskbasisconversions(T, a, sz...)
    PeriodicCylinderVectorPlan{T,typeof(fourier),typeof(vector),typeof(scalar),typeof(R)}(fourier, vector, scalar, R, N, M, (a,b,c))
end
PeriodicCylinderVectorPlan(N::Integer, M::Integer, 𝐚=(0,0,0)) = PeriodicCylinderVectorPlan{Float64}(N, M, 𝐚)

function *(P::PeriodicCylinderVectorPlan{T}, F::AbstractArray{<:StaticVector{3},3}) where T
    # the coefficients in z of each component, with slice l for k = (-1)^iseven(l) * l ÷ 2
    F₁,F₂,F₃ = (P.fourier * convert(Array{Complex{T}}, getindex.(F, i)) for i in 1:3)
    # for each slice, the coefficients in DiskVector(m, (b,c)) and in DiskBasis(m, max(a,0))
    V = P.vector * SVector.(F₁, F₂)
    S = P.scalar * F₃
    n = size(S,1) # there are 2n coefficients in DiskVector(m) and n in DiskBasis(m)
    G = zeros(Complex{T}, 3n, size(V,2), P.M)
    for j in axes(G,2)
        m = _complexzernikemode(j)
        isvector = _periodiccylindervectorisvector(T, m, 3n)
        for l in axes(G,3)
            G[isvector, j, l] = V[1:count(isvector), j, l]
            j ≤ size(S,2) || continue # otherwise |m| > N-1 so the coefficients in DiskBasis(m, a) vanish
            s = S[:,j,l]
            s[_diskbasisdegree.(m, eachindex(s)) .> P.N-1] .= 0
            isnothing(P.R) || (s = P.R[j] \ s)
            G[.!isvector, j, l] = s[1:count(!, isvector)]
        end
    end
    G
end
