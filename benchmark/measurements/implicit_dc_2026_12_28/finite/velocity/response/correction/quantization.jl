# Reproduce storage error separately from the nonlinear solve.
include("oracle.jl")

const Q = Rational{BigInt}

function nearest_endpoint(T, x::Q)
    y = T(x)
    err = abs(Q(y) - x)
    @test err <= min(abs(Q(prevfloat(y)) - x), abs(Q(nextfloat(y)) - x))
    return Q(y)
end

function separated(T, n)
    # Both runs use exactly the same input masses, populations and interval.
    exponent = T == Float32 ? -6 : -35
    st, ps, h = hom(T, (n,), exponent; case = :separated, dt = 2)
    @test map(p -> Q(p.m), ps[1:3]) == [2^17, 2^26, 2^22]
    x, y, ideal = reference(st, ps, h)
    z = [nearest_endpoint(T, v) for v in y[1:9]]
    function kinetic(v)
        return [
            Q(ps[s].weight[1]) * Q(ps[s].m) * sum(Q(v[i])^2 - x[i]^2 for i = 3s-2:3s) / 2 for
            s = 1:3
        ]
    end
    @test sum(kinetic(y)) == ideal
    # Also solve the electric mean equation directly. In this example
    # B = Eold = 0 and there is one representative of each species per cell.
    omega2 = sum(Q(p.q)^2 * Q(p.weight[1]) / Q(p.m) for p in ps[1:3])
    for d = 1:3
        current = sum(Q(ps[s].q) * Q(ps[s].weight[1]) * x[3s-3+d] for s = 1:3)
        field = -Q(h) * current / (1 + Q(h)^2 * omega2 / 4)
        @test field == y[end-3+d]
        for s = 1:3
            @test y[3s-3+d] == x[3s-3+d] + Q(h) * field * Q(ps[s].q) / (2Q(ps[s].m))
        end
    end
    rounded = sum(kinetic(z))
    step!(st, ps, h)
    r = st.last_report
    @test r.energy_change == sum(r.defects)
    @test max(r.velocity_residual, r.magnetic_residual, r.electric_residual) <=
          r.tolerance ==
          128eps(T)
    @test max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps(T)
    observed = [Q(ps[cld(j, 3)].v[mod1(j, 3)][i]) for j = 1:9, i = 1:n]
    @test sum(c -> sum(kinetic(c)), eachcol(observed)) == r.delta_kinetic
    actual = r.delta_kinetic / n
    println((;
        T,
        n,
        exact_terms = Float64.(kinetic(y)),
        rounded_terms = Float64.(kinetic(z)),
        ideal = Float64(ideal),
        rounded = Float64(rounded),
        actual = Float64(actual),
        work = Float64(r.particle_work / n),
        mismatches = count(!iszero, observed .- z),
    ))
    if T == Float32
        @test all(iszero, observed .- z)
        @test actual == rounded > 0 > ideal
    else
        @test rounded < 0 && actual < 0
        @test abs(actual - ideal) < 1 // 1000
    end
end
@testset "Nearest stored homogeneous endpoints" begin
    for n in (5, 9), T in (Float32, Float64)
        separated(T, n)
    end
end
