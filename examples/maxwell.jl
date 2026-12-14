using DeRhamExamples, DeRhamOrthogonalPolynomials, MultivariateOrthogonalPolynomials, ClassicalOrthogonalPolynomials, ContinuumArrays, StaticArrays, GLMakie


###############
# Time-harmonic Maxwell
###############

# Consider
#
# ∇ × μ⁻¹ ∇ × 𝐄 - ε ω^2 𝐄 = iω 𝐉
#
# with natural boundary conditions. In weak form this becomes find 𝐄 ∈ H^curl
# such that for all 𝐕 ∈ H^curl we have
# 
# ⟨∇ × 𝐕, μ⁻¹ ∇ × 𝐄 ⟩ +- ω^2 ⟨𝐕, ε 𝐄 ⟩ = iω ⟨𝐕, 𝐉⟩

μ⁻¹,ε,ω = 1,1,1

𝐉 = function((x, y, z))
    SVector(
        exp(-(3(x - 0.2)^2 + 5(y + 0.1)^2 + 2(1 - cos(z - 0.5)))),
        exp(-(4(x + 0.15)^2 + 2(y - 0.25)^2 + 3(1 - cos(z + 1.0)))),
        exp(-(2(x - 0.1)^2 + 6(y - 0.2)^2 + 2.5(1 - cos(z - 1.5))))
    )
end

periodiccylinderstreamplot(𝐉; axis=(; title="𝐉"))

    
    
using DeRhamOrthogonalPolynomials, StaticArrays, BlockArrays, FillArrays, LazyBandedMatrices, LazyArrays
using DeRhamOrthogonalPolynomials: cylinderinterlace, laurentmode
twoblocks(m, v) = BlockedVector(v, iszero(m) ? Fill(2,length(v)÷2) : Vcat(1, Fill(2,length(v)÷2)))
𝐱 = SVector(0.1,0.2,0.3)
let (N,M) = (31,50)
    𝐠 = periodiccylindergrid(N, M)
    F = 𝐉.(𝐠)
    C1,C2 = periodiccylindervectortransform(F)
    norm(sum(begin
        @show j,ℓ
        m,k = laurentmode(j),laurentmode(ℓ)
        kr2 = disk_colsupport(N-1,j)
        𝐯 = twoblocks(m, C1[diskvector_colsupport(N-1,j),j,ℓ])
        v = isempty(kr2) ? 𝐯 : cylinderinterlace(m, 𝐯, unitblocks(C2[kr2,j,ℓ]))
        (PeriodicCylinderVector(m, k)[:,axes(v,1)]v)[𝐱]
    end for j in axes(C1,2), ℓ in axes(C1,3)) - 𝐉(𝐱))
end

PeriodicCylinderVector(m, k)[𝐱,1]

axes(PeriodicCylinderVector(1,0),2)





# Microscopic Maxwell equations in SI units on Ω for the electric field E
# and magnetic flux density B.
#
#   ∇ ⋅ E = ρ/ε₀,
#   ∇ ⋅ B = 0,
#   ∇ × E = −∂ₜB,
#   ∇ × B = μ₀(J + ε₀∂ₜE).
#
# The vacuum permittivity and permeability are ε₀ and μ₀. The prescribed total
# current and charge densities J and ρ satisfy ∂ₜρ + ∇ ⋅ J = 0.
# Prescribe the natural boundary data n × B = g on ∂Ω, where n is the
# outward unit normal. The homogeneous natural condition is g = 0.
# Take initial fields satisfying both divergence constraints.
#
# The weak form seeks E ∈ H(curl; Ω) and B ∈ L²(Ω)³.
# With ⟨·, ·⟩ denoting the L² inner product over Ω, require
#
#   μ₀ε₀⟨v, ∂ₜE⟩ − ⟨∇ × v, B⟩ = −μ₀⟨v, J⟩ + ⟨vₜ, g⟩∂Ω   for all v ∈ H(curl; Ω),
#   ⟨w, ∂ₜB⟩ + ⟨w, ∇ × E⟩ = 0                              for all w ∈ L²(Ω)³,
#   ⟨∇q, E⟩ = −⟨q, ρ/ε₀⟩,  ⟨∇q, B⟩ = 0                     for all q ∈ H₀¹(Ω).
#
# Here vₜ is the tangential trace of v, and ⟨vₜ, g⟩∂Ω is the boundary pairing
# from integrating the curl of B by parts. It vanishes for g = 0.
# The last equation gives ∇ ⋅ B = 0 in distributions, so B ∈ H(div; Ω).
