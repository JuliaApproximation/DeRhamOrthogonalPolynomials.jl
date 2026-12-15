using DeRhamOrthogonalPolynomials, ContinuumArrays


# Advection–diffusion on the unit disk Ω = {(x, y) : x² + y² < 1}.
# For velocity 𝐛, diffusivity κ > 0, and initial data u₀, solve
#
#   ∂ₜu + 𝐛 ⋅ ∇u = ∇ ⋅ (κ∇u) in Ω,    u(0, ·) = u₀.
#
# The homogeneous natural boundary condition is zero normal diffusive flux,
# n ⋅ (κ∇u) = 0 on ∂Ω, where n is the outward unit normal.
# Integrating the diffusion term by parts gives the weak form
#
#   ⟨v, ∂ₜu⟩ + ⟨v, 𝐛 ⋅ ∇u⟩ + ⟨∇v, κ∇u⟩ = 0   for all v ∈ H¹(Ω).

𝐛 = expand(DiskVector(0), 𝐱 -> 𝐱)

dot.(𝐛, DiskVector(0))

using ClassicalOrthogonalPolynomials
f = expand(ChebyshevT(), exp)
f .* f