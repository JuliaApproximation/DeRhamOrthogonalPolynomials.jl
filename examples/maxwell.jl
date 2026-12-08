using DeRhamExamples, DeRhamOrthogonalPolynomials, MultivariateOrthogonalPolynomials, ClassicalOrthogonalPolynomials, ContinuumArrays, StaticArrays


###############
# Time-harmonic Maxwell
###############

# Consider
#
# ∇ × μ⁻¹ ∇ × 𝐄 - ε ω^2 𝐄 = iω 𝐉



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
