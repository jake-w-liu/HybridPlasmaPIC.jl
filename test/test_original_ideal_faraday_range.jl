module OriginalIdealFaradayRangeTests
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# The represented-product repair is generic in T; Float64 carries the range cases.
const OIF_T = Float64

# A HybridStepper on a 2π·2^-300 grid (wavenumbers ~2^300) with unit density,
# returning it with a field amplitude 2^-600 whose products underflow.
function stage(D, closure; n = 4, η = zero(OIF_T))
    T = OIF_T
    g = FourierGrid(ntuple(_ -> n, D), ntuple(_ -> ldexp(T(2pi), -300), D))
    st = HybridStepper(g, HybridModel(closure; η), NGP(), 0)
    fill!(st.fn, one(T))
    fill!(st.fields.n, one(T))
    fill!(st.fields.ninv, one(T))
    return st, ldexp(one(T), -600)
end

# Unit-length unit-density four-point HybridStepper.
function unit_stage()
    st = HybridStepper(FourierGrid((4,), (2pi,)), HybridModel(IsothermalElectrons(0.0)), NGP(), 0)
    fill!(st.fields.ninv, 1.0)
    return st
end

# Independent exact four-point centered collocation row: Df[i]=k(f[i+1]-f[i-1])/2.
function D4(field, g, axis)
    out = zeros(Q, size(field))
    for I in CartesianIndices(field)
        plus = CartesianIndex(ntuple(d -> d == axis ? mod1(I[d] + 1, 4) : I[d], ndims(field)))
        minus = CartesianIndex(ntuple(d -> d == axis ? mod1(I[d] - 1, 4) : I[d], ndims(field)))
        out[I] = Q(g.kvec[axis][2]) * (Q(field[plus]) - Q(field[minus])) / 2
    end
    return out
end

@testset "Original product survives pointwise storage before Hybrid Faraday" begin
    for D in (1, 3),
        closure in (IsothermalElectrons(0.0), EvolvingElectrons(2.0), TransportElectrons(2.0))

        st, a = stage(D, closure)
        fill!(st.fields.B[2], a)
        for I in CartesianIndices(st.fn)
            st.fui[1][I] = a * (0, 1, 0, -1)[I[1]]
        end
        @test iszero(a * a)
        expected = -Q(a) .* D4(st.fui[1], st.g, 1)
        if st.pressure_work === nothing
            H._bfield_rhs!(st.k1, st.fields.B, st)
        else
            H._bpressure_rhs!(st.k1, st.pressure_work.kp[1], st.fields.B, st.fields.pe, st, 1, 1)
            @test all(iszero, st.pressure_work.kp[1])
        end
        @test all(all(iszero, e) for e in st.Escr)
        @test isequal(st.k1[2], OIF_T.(expected))
        @test any(!iszero, st.k1[2])
        @test all(iszero, st.k1[1]) && all(iszero, st.k1[3])
    end
end

@testset "Product-range source cancellation, constants and centered nulls" begin
    T = OIF_T
    st, a = stage(1, IsothermalElectrons(0.0))
    fill!(st.fields.B[1], 1.0)
    fill!(st.fields.B[2], a)
    fill!(st.fui[2], floatmax(T) / 4)
    st.fui[1] .= a .* T[0, 1, 0, -1]
    H._bfield_rhs!(st.k1, st.fields.B, st)
    @test all(==(floatmax(T) / 4), st.Escr[3])
    @test isequal(st.k1[2], T.(-Q(a) .* D4(st.fui[1], st.g, 1)))

    # The aliased collocation derivative is not a continuum product rule:
    # sampled sin(x)cos(x) vanishes on this four-point grid.
    aliased, a = stage(1, IsothermalElectrons(0.0))
    aliased.fui[1] .= a .* T[0, 1, 0, -1]
    aliased.fields.B[2] .= a .* T[2, 1, 0, 1]
    u, b = aliased.fui[1], aliased.fields.B[2]
    collocation = -D4(Q.(u) .* Q.(b), aliased.g, 1)
    product_rule = -Q.(b) .* D4(u, aliased.g, 1) - Q.(u) .* D4(b, aliased.g, 1)
    @test product_rule != collocation
    H._bfield_rhs!(aliased.k1, aliased.fields.B, aliased)
    @test isequal(aliased.k1[2], T.(collocation))

    for (n, pattern) in ((1, [1]), (2, [1, -1]), (4, [1, 1, 1, 1]), (4, [1, -1, 1, -1]))
        null, a = stage(1, IsothermalElectrons(0.0); n)
        fill!(null.fields.B[2], a)
        null.fui[1] .= a .* T.(pattern)
        H._bfield_rhs!(null.k1, null.fields.B, null)
        @test all(all(iszero, rate) for rate in null.k1)
    end
    # Separate overflowing products cancel in the constitutive expression.
    canceled, _ = stage(1, IsothermalElectrons(0.0))
    large = ldexp(1.0, exponent(floatmax(T)) ÷ 2 + 1)
    for c in (2, 3)
        fill!(canceled.fields.B[c], large)
        fill!(canceled.fui[c], large)
    end
    H._bfield_rhs!(canceled.k1, canceled.fields.B, canceled)
    @test all(all(iszero, rate) for rate in canceled.k1)
    fill!(canceled.fui[3], 0.0)
    # An unrepresentable required physical E is rejected even on a null curl axis.
    @test_throws ArgumentError H._bfield_rhs!(canceled.k1, canceled.fields.B, canceled)

    # Equal sampled Ex,Ey have equal x/y derivatives on this diagonal mode;
    # the signed modal curl cancels before inverse transformation.
    matched, a = stage(2, IsothermalElectrons(0.0))
    fill!(matched.fields.B[3], a)
    for I in CartesianIndices(matched.fn)
        u = a * (0, 1, 0, -1)[mod1(I[1] + I[2] - 1, 4)]
        matched.fui[1][I], matched.fui[2][I] = u, -u
    end
    H._bfield_rhs!(matched.k1, matched.fields.B, matched)
    @test all(all(iszero, rate) for rate in matched.k1)
end

@testset "Ohmic product source and ordinary native neighbor" begin
    T = OIF_T
    η = ldexp(1.0, -600)
    st, _ = stage(1, IsothermalElectrons(0.0); η)
    st.fields.B[2] .= ldexp(1.0, -1000) .* T[0, 1, 0, -1]
    H._bfield_rhs!(st.k1, st.fields.B, st)
    expected = Q(η) .* D4(st.fields.J[3], st.g, 1)
    @test all(iszero, st.Escr[3]) && any(!iszero, expected)
    @test isequal(st.k1[2], T.(expected))

    overflow, a = stage(1, IsothermalElectrons(0.0))
    fill!(overflow.fields.B[1], 1.0)
    fill!(overflow.fields.B[2], a)
    overflow.fui[1] .= a .* T[0, 1, 0, -1]
    overflow.fui[2] .= (floatmax(T) / 4) .* T[0, 1, 0, -1]
    @test_throws ArgumentError H._bfield_rhs!(overflow.k1, overflow.fields.B, overflow)

    underflow = unit_stage()
    fill!(underflow.fields.B[2], a)
    underflow.fui[1] .= a .* T[0, 1, 0, -1]
    @test_throws ArgumentError H._bfield_rhs!(underflow.k1, underflow.fields.B, underflow)

    ordinary = unit_stage()
    fill!(ordinary.fields.B[2], 0.25)
    ordinary.fui[1] .= T[0, 0.125, 0, -0.125]
    field = ntuple(_ -> zeros(T, 4), 3)
    f, g = ordinary.fields, ordinary.g
    @test !H._ohm_Efield!(field, ordinary.fui, f.B, f.J, f.lapJ, f.gradp, f.ninv, 0.0, 0.0, g)
    expected_rate = ntuple(_ -> zeros(T, 4), 3)
    faraday_rhs!(expected_rate, field, ordinary.g)
    H._bfield_rhs!(ordinary.k1, ordinary.fields.B, ordinary)
    @test isequal(ordinary.k1, expected_rate)
    args = (NaN, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, nothing)
    value, risk = H._ohm_scalar_field_value(args..., Val(true))
    @test isnan(value) && !risk
end
end
