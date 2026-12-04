module EMPICChargeCombinationTests

# EMPIC charge combination is generic in T, so the range cases run in Float64.
using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

charge_model(legacy, g, N; kw...) = legacy ? EMPIC1D(g, N; kw...) : EMPIC(g, N; kw...)

function exact_density(ps, g, shape)
    cells = fill(zero(Q), g.n)
    for p in eachindex(ps.weight)
        stencils =
            ntuple(d -> H._stencil1d(shape, H._particle_cell_position(ps, g, d, p)), length(g.n))
        for offsets in Iterators.product((1:H.width(shape) for _ in g.n)...)
            value = Q(ps.weight[p])
            destination = ntuple(length(g.n)) do d
                value *= Q(stencils[d][2][offsets[d]])
                mod(stencils[d][1] + offsets[d] - 1, g.n[d]) + 1
            end
            cells[destination...] += value
        end
    end
    return cells ./ prod(Q(dx) for dx in g.dx)
end

# Independent nearest-even rounding cells, including subnormals and overflow.
function in_rounding_cell(value::T, exact::Q) where {T<:Union{Float32,Float64}}
    isnan(value) && return false
    maximum = Q(floatmax(T))
    overflow = maximum + (maximum - Q(prevfloat(floatmax(T)))) / 2
    isinf(value) && return signbit(value) ? exact <= -overflow : exact >= overflow
    before, after = prevfloat(value), nextfloat(value)
    lower = isfinite(before) ? (Q(before) + Q(value)) / 2 : -overflow
    upper = isfinite(after) ? (Q(after) + Q(value)) / 2 : overflow
    even = iseven(reinterpret(T === Float32 ? UInt32 : UInt64, value))
    return (exact > lower || (even && exact == lower)) &&
           (exact < upper || (even && exact == upper))
end

# The released per-species ordered charge arithmetic.
function previous_charge!(rho, ne, es, e, ions)
    if es.mobile && ions !== nothing
        fill!(rho, zero(eltype(rho)))
        for ps in (ions, e)
            density!(ne, ps, es.g, es.shape)
            for I in eachindex(rho)
                rho[I] += ps.q * ne[I]
            end
        end
    else
        density!(ne, e, es.g, es.shape)
        for I in eachindex(rho)
            rho[I] = es.n0 - ne[I]
        end
    end
    return rho
end

function particle_view(ps::ParticleSet{D,T}) where {D,T}
    ParticleSet{D,T}(
        map(a -> view(a, :), ps.x),
        map(a -> view(a, :), ps.v),
        view(ps.weight, :),
        view(ps.id, :),
        view(ps.tag, :),
        ps.q,
        ps.m,
    )
end

# Species with every position at the origin and a uniform weight.
function origin_species(D, T, N, q, weight)
    ps = ParticleSet{D,T}(N; q)
    foreach(x -> fill!(x, zero(T)), ps.x)
    fill!(ps.weight, weight)
    return ps
end

# A capture applies the complete uniform correction to built-in finite raw
# charge (custom or nonfinite raw is returned unchanged).
function check_capture!(rho, ne, es, e, ions)
    raw = copy(rho)
    scratch = copy(ne)
    @test H._charge_density!(rho, ne, es, e, ions) === rho
    @test isequal(ne, scratch)
    if es.shape isa Union{NGP,CIC,TSC} && all(isfinite, raw)
        volume = prod(Q(dx) for dx in es.g.dx)
        target = if es.mobile && ions !== nothing
            (Q(e.q) * sum(Q, e.weight; init = Q(0)) + Q(ions.q) * sum(Q, ions.weight; init = Q(0))) / volume
        else
            length(raw) * Q(es.n0) - sum(Q, e.weight; init = Q(0)) / volume
        end
        shift = (sum(Q, raw) - target) / length(raw)
        @test all(in_rounding_cell(rho[I], Q(raw[I]) - shift) for I in eachindex(raw))
        if all(isfinite, rho)
            errors = Q.(rho) .- (Q.(raw) .- shift)
            @test sum(Q, rho) - target == sum(errors)
        end
    else
        @test isequal(rho, raw)
    end
    return rho
end

function check_complete(es, e, ions)
    T = eltype(e.weight)
    particles = ions === nothing ? (e,) : (e, ions)
    storage = Tuple(a for ps in particles for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    before = map(copy, storage)
    exact = exact_density(e, es.g, es.shape)
    if es.mobile && ions !== nothing
        exact .= Q(e.q) .* exact .+ Q(ions.q) .* exact_density(ions, es.g, es.shape)
    else
        exact .= Q(es.n0) .- exact
    end
    rho, ne = zeros(T, es.g.n), zeros(T, es.g.n)
    H._empic_raw_charge_density!(rho, ne, es, e, ions)
    @test all(in_rounding_cell(rho[I], exact[I]) for I in eachindex(rho))
    scratch = similar(ne)
    @test density!(scratch, e, es.g, es.shape) === scratch
    @test isequal(ne, scratch)
    @test all(isequal(a, b) for (a, b) in zip(storage, before))
    raw = copy(rho)
    check_capture!(rho, ne, es, e, ions)
    @test all(isequal(a, b) for (a, b) in zip(storage, before))
    return raw
end

@testset "Complete charge across species, background and cell range" begin
    T = Float64
    for (D, legacy) in ((1, false), (1, true), (3, false)),
        shape in (NGP(), CIC(), TSC()),
        views in (false, true)

        g = FourierGrid(ntuple(_ -> 2, D), ntuple(_ -> 2.0, D))
        e = origin_species(D, T, 16, -1.0, floatmax(T) / 4)
        ions = origin_species(D, T, 17, 1.0, floatmax(T) / 4)
        # The surviving ion charge occupies a different stencil from the
        # cancelling large populations, so replay must use its own positions.
        ions.weight[end] = 1
        for d = 1:D
            ions.x[d][end] = 1.25 * g.dx[d]
        end
        views && (e = particle_view(e); ions = particle_view(ions))
        check_complete(charge_model(legacy, g, 16; mobile = true, shape), e, ions)
        # Sixteen half-maximum weights overflow even the largest 3D TSC coefficient.
        bg = charge_model(legacy, g, 16; n0 = floatmax(T), shape)
        e = origin_species(D, T, 16, -1.0, floatmax(T) / 2)
        check_complete(bg, views ? particle_view(e) : e, nothing)
        # Equal finite populations cancel before an unrepresentable volume.
        tiny = FourierGrid(ntuple(_ -> 2, D), ntuple(_ -> 1e-200, D))
        e = origin_species(D, T, 2, -1.0, floatmax(T) / 2)
        ions = origin_species(D, T, 2, 1.0, floatmax(T) / 2)
        es = charge_model(legacy, tiny, 2; mobile = true, shape)
        @test all(iszero, check_complete(es, e, ions))
    end
end

@testset "Complete charge subnormal midpoint and empty populations" begin
    T = Float64
    u = nextfloat(zero(T))
    g = FourierGrid((2,), (16.0,))
    for legacy in (false, true)
        e = origin_species(1, T, 1, -1.0, -3u)
        ions = origin_species(1, T, 1, 1.0, 3u)
        es = charge_model(legacy, g, 1; mobile = true, shape = NGP())
        @test check_complete(es, e, ions) == T[u, 0]
        e.weight[1] = 4u
        bg = charge_model(legacy, g, 1; n0 = u, shape = NGP())
        @test check_complete(bg, e, nothing) == T[0, u]
        empty_e = ParticleSet{1,T}(0; q = -1.0)
        empty_i = ParticleSet{1,T}(0; q = 1.0)
        @test all(iszero, check_complete(es, empty_e, empty_i))
        @test all(==(u), check_complete(bg, empty_e, nothing))
        check_complete(es, empty_e, ions)
        check_complete(es, e, empty_i)
    end
end

# Ordinary and nonfinite inputs keep the previous per-species order exactly.
function check_previous_charge(es, e, selected)
    T = eltype(e.weight)
    rho, ne = zeros(T, es.g.n), zeros(T, es.g.n)
    expected, expected_ne = similar(rho), similar(ne)
    previous_charge!(expected, expected_ne, es, e, selected)
    H._empic_raw_charge_density!(rho, ne, es, e, selected)
    @test isequal(rho, expected)
    @test isequal(ne, expected_ne)
    return rho, ne
end

@testset "Ordinary charge and nonfinite propagation retain baseline order" begin
    T = Float64
    for (D, legacy) in ((1, false), (1, true), (3, false)),
        mobile in (false, true),
        shape in (NGP(), CIC(), TSC()),
        mode in (:ordinary, :nan_e, :inf_i)

        g = FourierGrid(ntuple(_ -> 4, D), ntuple(_ -> 2.3, D))
        rng = MersenneTwister(2319 + D)
        e = ParticleSet{D,T}(13; q = -1.0)
        ions = ParticleSet{D,T}(9; q = 1.0)
        for ps in (e, ions)
            for d = 1:D
                ps.x[d] .= rand(rng, T, length(ps.weight)) .* g.L[d]
            end
            ps.weight .= randn(rng, T, length(ps.weight))
        end
        mode === :nan_e && (e.weight[2] = NaN)
        mode === :inf_i && (ions.weight[2] = Inf)
        es = charge_model(legacy, g, 13; mobile, shape, n0 = 0.7)
        selected = mobile ? ions : nothing
        check_capture!(check_previous_charge(es, e, selected)..., es, e, selected)
    end
end

@testset "Neutral extreme populations initialize and step both EMPIC families" begin
    T = Float64
    for (D, legacy) in ((1, false), (1, true), (3, false)), n_sub in (1, 2)
        g = FourierGrid(ntuple(_ -> 4, D), ntuple(_ -> 4.0, D))
        e = origin_species(D, T, 16, -1.0, floatmax(T) / 4)
        ions = origin_species(D, T, 16, 1.0, floatmax(T) / 4)
        es = charge_model(legacy, g, 16; mobile = true, mi = ions.m, shape = NGP(), n_sub)
        init_empic!(es, e, ions)
        @test all(iszero, es.rho_n)
        @test all(iszero, es.rho_np1)
        # Equal stationary species have zero total charge and current, even
        # when their separate densities overflow. Check the public substeps.
        for dt in (1 / 16, 1 / 8)
            @test step_empic!(es, e, ions, dt) === es
            @test all(iszero, es.rho_n)
            @test all(iszero, es.rho_np1)
            fields = legacy ? (es.Ex, es.Ey, es.Bz, es.Jx, es.Jy) : (es.E..., es.B..., es.J...)
            @test all(a -> all(iszero, a), fields)
            @test all(ps -> all(a -> all(iszero, a), (ps.x..., ps.v...)), (e, ions))
            @test charge_conservation_residual(es, dt / n_sub) == 0
        end
        @test es.time[] == 3 / 16
        @test es.step[] == 2
    end
end

@testset "In-range extreme background retains ordinary rounding" begin
    T = Float64
    g = FourierGrid((2, 2, 2), (2.0, 2.0, 2.0))
    e = origin_species(3, T, 3, -1.0, floatmax(T) / 2)
    es = EMPIC(g, 3; n0 = floatmax(T), shape = TSC())
    ne = zeros(T, g.n)
    @test !H._density_with_range!(ne, e, g, TSC()).lost
    expected = es.n0 .- ne
    rho = zeros(T, g.n)
    H._empic_raw_charge_density!(rho, ne, es, e, nothing)
    @test isequal(rho, expected)
    check_capture!(rho, ne, es, e, nothing)
end

struct ChargeCoefficientShape{T} <: H.ShapeFunction
    coefficients::Tuple{T,T}
end
H.width(::ChargeCoefficientShape) = 2
H._stencil1d(shape::ChargeCoefficientShape, s) = (floor(Int, s), shape.coefficients)

struct ChargeSymbolicShape <: H.ShapeFunction end
H.width(::ChargeSymbolicShape) = 2
H._stencil1d(::ChargeSymbolicShape, s) = (floor(Int, s), (π, 1 - π))

struct ChargeStencilFailure <: Exception end
struct ChargeThrowingShape <: H.ShapeFunction end
H.width(::ChargeThrowingShape) = 1
function H._stencil1d(::ChargeThrowingShape, s)
    s > one(s) && throw(ChargeStencilFailure())
    return (floor(Int, s), (one(s),))
end

@testset "Charge coefficients retain represented precision and eligibility" begin
    T = Float64
    g = FourierGrid((2,), (2.0,))
    u = nextfloat(zero(T))
    coefficient = setprecision(BigFloat, 256) do
        BigFloat(u) * (BigFloat(3) / BigFloat(10))
    end
    for legacy in (false, true)
        # Stored BigFloat and Rational coefficients survive ambient precision.
        for shape in (
            ChargeCoefficientShape((coefficient, zero(coefficient))),
            ChargeCoefficientShape((1 // 3, 0 // 1)),
        )
            weight = shape.coefficients[1] isa BigFloat ? one(T) : u
            e = origin_species(1, T, 1, -1.0, -weight)
            ions = origin_species(1, T, 1, 1.0, weight)
            es = charge_model(legacy, g, 1; mobile = true, shape)
            for bits in (53, 1024)
                setprecision(BigFloat, bits) do
                    @test check_complete(es, e, ions) == T[u, 0]
                    @test precision(BigFloat) == bits
                end
            end
        end
        # Symbolic and nonfinite coefficients are ineligible: previous order kept.
        for shape in (
            ChargeSymbolicShape(),
            ChargeCoefficientShape((Inf, 0.0)),
            ChargeCoefficientShape((NaN, 1.0)),
        )
            e = origin_species(1, T, 2, -1.0, floatmax(T))
            ions = origin_species(1, T, 2, 1.0, floatmax(T))
            for mobile in (false, true)
                es = charge_model(legacy, g, 2; mobile, shape)
                selected = mobile ? ions : nothing
                check_capture!(check_previous_charge(es, e, selected)..., es, e, selected)
            end
        end
    end
end

@testset "Charge stencil errors propagate without changing particles" begin
    T = Float64
    g = FourierGrid((2,), (2.0,))
    for legacy in (false, true), failing in (:electron, :ion)
        e = origin_species(1, T, 1, -1.0, 1.0)
        ions = origin_species(1, T, 1, 1.0, 1.0)
        fill!(e.x[1], failing === :electron ? 1.5 : 0.5)
        fill!(ions.x[1], failing === :ion ? 1.5 : 0.5)
        before = (copy(e.x[1]), copy(ions.x[1]))
        es = charge_model(legacy, g, 1; mobile = true, shape = ChargeThrowingShape())
        rho, ne = zeros(T, g.n), zeros(T, g.n)
        @test_throws ChargeStencilFailure H._charge_density!(rho, ne, es, e, ions)
        @test e.x[1] == before[1]
        @test ions.x[1] == before[2]
    end
end

end
