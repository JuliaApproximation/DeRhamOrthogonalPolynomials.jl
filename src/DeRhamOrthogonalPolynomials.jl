module DeRhamOrthogonalPolynomials

using ClassicalOrthogonalPolynomials, QuasiArrays, LinearAlgebra, StaticArrays, BlockArrays, HarmonicOrthogonalPolynomials, MultivariateOrthogonalPolynomials, LazyArrays, FillArrays, LazyBandedMatrices, InfiniteArrays, BlockBandedMatrices, ContinuumArrays, DomainSets, Infinities, ArrayLayouts
using MultivariateOrthogonalPolynomials: ModalTrav, ComplexZernikeITransform, ComplexZernikeTransform, zernikegrid
using ClassicalOrthogonalPolynomials: Clenshaw, recurrencecoefficients, polynomialtype
using LazyArrays: paddeddata


using BlockArrays: block, blockindex, findblockindex
import Base: getindex, axes, \, *, ==, OneTo, tail, inv
import ClassicalOrthogonalPolynomials: orthogonalityweight, Weight, jacobimatrix, weightedgrammatrix, grammatrix, HalfWeighted, transform_ldiv, pad
using BandedMatrices: _BandedMatrix
using InfiniteArrays: OneToInf
using BlockBandedMatrices: _BandedBlockBandedMatrix
import ContinuumArrays: @simplify, ExpansionLayout, grid, AffineMap, plan_transform
import QuasiArrays: _getindex
using QuasiArrays: LazyQuasiArrayStyle, layout_broadcasted
using LazyArrays: ApplyLayout, arguments
using LazyBandedMatrices: _blockinterlace_axes, BlockBroadcastVector
using LinearAlgebra: norm_sqr
using HarmonicOrthogonalPolynomials: sphericalharmonicnormalization
using FillArrays: OffDiagonal

export DiskVector, DiskMatrix, EquivariantDiskMatrix, DiskVectorPlan, DiskVectorIPlan, plan_diskvectortransform, plan_diskvectoritransform, disk_colsupport, diskvector_colsupport, disk2diskvector, diskvector2disk, ComplexZernikeITransform, DiskZernikeWeight, DiskVectorWeight, grad, curl, divergence, rotgrad,
            DiskBasis, DiskCurlFree, DiskWeightedCurlFree, DiskCoWeightedCurlFree, zernikegrid, laurentmode
export DiskMatrixPlan, DiskMatrixIPlan, disk2diskmatrix, diskmatrix2disk, equivariantmultiplication, equivariantdotmatrix
export VectorJacobi, vectorjacobip, VectorJacobiWeight, UnitDisk
export PeriodicCylinderBasis, PeriodicCylinderVector, PeriodicCylinderCurlFree, PeriodicCylinderDivergenceFree, PeriodicCylinderVectorPlan, periodiccylindergrid, CylindricalCoordinate, periodiccylindervectortransform, plan_periodiccylindervectortransform
export BallBasis, BallZernikeWeight, BallVector, BallVectorWeight, vectorzernike

include("vectorjacobi.jl")
include("disk.jl")
include("ball.jl")
include("periodiccylinder.jl")
include("transforms.jl")

end # module DeRhamOrthogonalPolynomials
