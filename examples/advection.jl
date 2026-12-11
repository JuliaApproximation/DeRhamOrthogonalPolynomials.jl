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
𝐛 = DiskVector(0) * [0; 0; 1; zeros(∞)]

abs.((ComplexZernike() \ [dot(𝐛[𝐱], DiskVector(1)[𝐱,11]) for 𝐱 in UnitDisk()]).args[2].matrix)


𝐛'

transpose.(𝐛) .* P