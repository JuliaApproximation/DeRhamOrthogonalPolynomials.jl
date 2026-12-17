using DeRhamOrthogonalPolynomials, MultivariateOrthogonalPolynomials, ContinuumArrays, StaticArrays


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
#
# Using a spacial basis this becomes
#
#   M*𝐮_t = - (A+Δ) 𝐮
#
# Using Trapezium rule we get
#
#  𝐮_{k+1} = (M - h/2*(A+Δ)) * ((M + h/2 * (A+Δ)) \ 𝐮_k)
#

function plan_advection_disk(ε, 𝐛, h, ν, n)
    [begin
        kr,m = disk_colsupport(2ν-2, j),laurentmode(j)
        Qₘ = DiskBasis(m, -1) # H¹ basis
        Δ = ε*Symmetric((grad(Qₘ)'grad(Qₘ))[kr,kr]) # weak Laplacian
        A = (Qₘ'dot.(𝐛, grad(Qₘ)))[kr,kr]
        M = Symmetric((Qₘ'Qₘ)[kr,kr])
        (qr(M + h/2*(A+Δ)), M - h/2*(A+Δ))
    end for j in 1:n]
end

function advectionstep_disk!(Pl, U₀)
    ν,n = size(U₀)
    U₁ = similar(U₀)
    for j in 1:n
        kr,m = disk_colsupport(2ν-2, j),laurentmode(j)
        L, M = Pl[j]
        ldiv!(L, mul!(view(U₁, kr, j), M, view(U₀,kr,j)))
    end
    U₁
end


𝐛 = expand(DiskVector(0), splat((x,y) -> SVector(-y,x) - 5SVector(x,y)))
u₀ = splat((x,y) -> exp(-10*(x-0.1)^2-20*(y-0.2)^2))

N = 200
g = zernikegrid(N) # grid


h = 0.01
@time Pl = plan_advection_disk(0.001, 𝐛, h, size(g)...)
@time U = [complexzerniketransform(u₀.(g), -1)]

@time for _ = 1:1000
    push!(U, advectionstep_disk!(Pl, last(U)))
end

using CairoMakie
using MultivariateOrthogonalPolynomials: ModalTrav
K = 1000
t = Observable(1)
jr = axes(ModalTrav(U[1]),1)
𝐮 = @lift( real(ComplexZernike(-1)[:,jr] * ModalTrav(U[$t])))

fig, ax, plt = contourf(𝐮; levels=range(0,1,101), colormap=:balance, extendlow=:auto, extendhigh=:auto)
Colorbar(fig[1,2], plt)

record(fig, "advection.mp4", 1:10:K+1; framerate=10) do i
    t[] = i
    ax.title[] = "t = $(round((i-1)*h, digits=2))"
end

