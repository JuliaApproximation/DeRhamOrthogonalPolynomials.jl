
#######
# 2D
########

harmonicpolynomial(m, (x,y)::StaticVector{2}) = (x+sign(m)*im*y)^abs(m)
function vectorharmonicpolynomial(m, 𝐱::StaticVector{2})
    r,θ = norm(𝐱),atan(reverse(𝐱)...)
    r^(abs(m)-1) * exp(im*m*θ) * @SMatrix([cos(θ) -sin(θ); sin(θ) cos(θ)]) * SVector(1, im*(1-2signbit(m)))
end

#######
# 3D
########

function harmonicpolynomial(ℓ, m, 𝐱::StaticVector{3,T}) where T
    r = norm(𝐱)
    if iszero(r)
        # only r^0 * Y_0^0 = 1/sqrt(4π) is nonzero at the origin
        V = complex(float(T))
        iszero(ℓ) ? convert(V, sphericalharmonicnormalization(real(V), 0, 0)) : zero(V)
    else
        sphericalharmonicy(ℓ, m,  𝐱/r) * r^ℓ
    end
end


sphericalharmonicy_θ(ℓ, m, θ, φ) = sphericalharmonicnormalization(eltype(θ), ℓ, m) * (m*cot(θ)*associatedlegendre(ℓ,m,cos(θ)) + (m < ℓ) * associatedlegendre(ℓ,m+1,cos(θ))) * exp(im*m*φ)
sphericalharmonicy_θ(ℓ, m, 𝐱::SphericalCoordinate) = sphericalharmonicy_θ(ℓ, m, 𝐱.θ, 𝐱.φ)
sphericalharmonicy_θ(ℓ, m, 𝐱::StaticVector{3}) = sphericalharmonicy_θ(ℓ, m, convert(SphericalCoordinate, 𝐱))

"""
    vectorharmonicpolynomials(ℓ, m, 𝐱)

evaluates `∇(r^ℓ * Y_ℓ^m)` using that, for `R_ℓ^m = r^ℓ * Y_ℓ^m` with the Condon–Shortley phase and `c = sqrt((2ℓ+1)/(2ℓ-1))`,

    ∂_z R_ℓ^m = c * sqrt((ℓ-m)*(ℓ+m)) * R_{ℓ-1}^m
    (∂_x + im*∂_y) R_ℓ^m = c * sqrt((ℓ-m)*(ℓ-m-1)) * R_{ℓ-1}^{m+1}
    (∂_x - im*∂_y) R_ℓ^m = -c * sqrt((ℓ+m)*(ℓ+m-1)) * R_{ℓ-1}^{m-1}

which, unlike the expression in spherical coordinates, is well-defined on the z-axis.
"""
function vectorharmonicpolynomials(ℓ, m, 𝐱::StaticVector{3,T}) where T
    V = complex(float(T))
    R = real(V)
    iszero(ℓ) && return zero(SVector{3,V})
    c = sqrt(convert(R, 2ℓ+1)/(2ℓ-1))
    # the terms with |m'| > ℓ-1 vanish
    ∂z = abs(m) < ℓ ? c*sqrt(convert(R, (ℓ-m)*(ℓ+m))) * harmonicpolynomial(ℓ-1, m, 𝐱) : zero(V)
    ∂₊ = m+1 < ℓ ? c*sqrt(convert(R, (ℓ-m)*(ℓ-m-1))) * harmonicpolynomial(ℓ-1, m+1, 𝐱) : zero(V)
    ∂₋ = m-1 > -ℓ ? -c*sqrt(convert(R, (ℓ+m)*(ℓ+m-1))) * harmonicpolynomial(ℓ-1, m-1, 𝐱) : zero(V)
    SVector{3,V}((∂₊ + ∂₋)/2, (∂₊ - ∂₋)/(2im), ∂z)
end


vectorharmonicpolynomialr(ℓ, m, 𝐱::StaticVector{3}) = 𝐱 * harmonicpolynomial(ℓ, m, 𝐱)
vectorharmonicpolynomialx(ℓ, m, 𝐱::StaticVector{3}) = 𝐱 × vectorharmonicpolynomials(ℓ, m, 𝐱)
function vectorharmonicpolynomialu(ℓ, m, 𝐱::StaticVector{3})
    r² = norm_sqr(𝐱)
    vectorharmonicpolynomialr(ℓ, m, 𝐱) - r²/(2ℓ+1) * vectorharmonicpolynomials(ℓ, m, 𝐱)
end