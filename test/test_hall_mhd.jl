using HybridPlasmaPIC, Test, LinearAlgebra

# Float64 is used except where Float32 is kept: the final-projection and nonfinite-E
# rollbacks at Float32 range thresholds, and a D = 1 advection oracle.
# Periodic 1D grid of n cells on [0, 2π) (fundamental k = 1) and its cell coordinates.
function _hall_grid1d(n)
    g = FourierGrid((n,), (2π,))
    return g, [(i - 1) * g.dx[1] for i = 1:n]
end

function _hall_fields_snapshot(f)
    return map(fieldnames(typeof(f))) do name
        value = getfield(f, name)
        value isa Base.RefValue ? value[] : deepcopy(value)
    end
end

@testset "HallMHDModel parameter validation" begin
    model = HallMHDModel(IsothermalElectrons(0.5); Ti = 0.2, η = 0.01, ηH = 0.02, nfloor = 1e-4)
    @test (model.closure.Te, model.Ti, model.η) == (0.5, 0.2, 0.01)
    @test (model.ηH, model.nfloor) == (0.02, 1e-4)
    for name in (:Ti, :η, :ηH), value in (NaN, -0.1)
        @test_throws ArgumentError HallMHDModel(IsothermalElectrons(0.0); Dict(name => value)...)
    end
    for value in (0.0, NaN)
        @test_throws ArgumentError HallMHDModel(IsothermalElectrons(0.0); nfloor = value)
    end
end

@testset "Hall-MHD Ohm's law matches hybrid field algebra" begin
    g, x = _hall_grid1d(64)
    closure = IsothermalElectrons(0.4)
    hm = HallMHDState(g, HallMHDModel(closure; η = 0.03, ηH = 0.01, nfloor = 1e-5))
    hf = HybridFields{1,Float64}((64,))
    for f in (hm.fields, hf)
        f.n .= @. 1.0 + 0.1 * cos(2 * x)
        f.ui[1] .= 0.2
        f.ui[2] .= @. 0.1 * sin(x)
        f.B[3] .= @. 1.0 + 0.05 * cos(3 * x)
    end
    hall_mhd_ohms_law!(hm)
    ohms_law!(hf, HybridModel(closure; η = 0.03, ηH = 0.01, nfloor = 1e-5), g)
    for c = 1:3
        @test maximum(abs, hm.fields.E[c] .- hf.E[c]) < 1e-12
        @test maximum(abs, hm.fields.J[c] .- hf.J[c]) < 1e-12
    end
    @test hm.fields.floor_count[] == hf.floor_count[]
end

@testset "Hall-MHD supports CGL electron closure" begin
    g, x = _hall_grid1d(32)
    cgl = HallMHDState(g, HallMHDModel(CGLElectrons(0.4, 0.4, 1.0, 1.0); η = 0.02, nfloor = 1e-5))
    iso = HallMHDState(g, HallMHDModel(IsothermalElectrons(0.4); η = 0.02, nfloor = 1e-5))
    for st in (cgl, iso)
        fill!(st.fields.n, 1.0)
        st.fields.ui[1] .= @. 0.2 * sin(x)
        st.fields.ui[2] .= @. 0.1 * cos(x)
        st.fields.B[1] .= 1.0
        hall_mhd_ohms_law!(st)
    end
    @test length(cgl.fields.pforce[1]) == 32
    for c = 1:3
        @test maximum(abs, cgl.fields.E[c] .- iso.fields.E[c]) < 1e-12
        @test maximum(abs, cgl.fields.J[c] .- iso.fields.J[c]) < 1e-12
    end
end

@testset "Hall-MHD RHS: continuity, magnetic pressure and ion pressure" begin
    g, x = _hall_grid1d(64)
    cold = HallMHDModel(IsothermalElectrons(0.0); Ti = 0.0)
    # advected density wave: ∂n/∂t = -∂(nU)/∂x
    st = HallMHDState(g, cold)
    st.fields.n .= @. 1 + 0.2 * cos(x)
    fill!(st.fields.ui[1], 0.3)
    @test maximum(abs, hall_mhd_rhs!(st).dn .- (@. 0.3 * 0.2 * sin(x))) < 1e-12
    # magnetic pressure force -∂(B²/2)/∂x
    st = HallMHDState(g, cold)
    fill!(st.fields.n, 1.0)
    st.fields.B[3] .= cos.(3.0 .* x)
    rhs = hall_mhd_rhs!(st)
    @test maximum(abs, rhs.du[1] .- (@. 3.0 * sin(3.0 * x) * cos(3.0 * x))) < 1e-10
    @test maximum(abs, rhs.du[2]) < 1e-12
    @test maximum(abs, rhs.du[3]) < 1e-12
    # isothermal ion-pressure force -Ti∇n/n
    st = HallMHDState(g, HallMHDModel(IsothermalElectrons(0.0); Ti = 0.7))
    st.fields.n .= @. 1 + 0.1 * cos(x)
    expected = @. 0.7 * 0.1 * sin(x) / (1 + 0.1 * cos(x))
    @test maximum(abs, hall_mhd_rhs!(st).du[1] .- expected) < 1e-12
end

@testset "Hall-MHD ion-acoustic dispersion carries electron pressure" begin
    # Warm-electron oracle: with uniform B ∥ k the seeded density mode oscillates at
    # ω = k√(Ti+Te), so the closure's −∇p_e/n must accelerate the bulk fluid.
    g, x = _hall_grid1d(64)
    Te, Ti = 0.5, 0.3
    st = HallMHDState(g, HallMHDModel(IsothermalElectrons(Te); Ti = Ti))
    st.fields.n .= @. 1 + 1e-3 * cos(x)
    st.fields.B[1] .= 1.0
    hall_mhd_ohms_law!(st)
    proj(s) = sum((s.fields.n[i] - 1) * cos(x[i]) for i = 1:64)
    ts = [0.0]
    as = [proj(st)]
    for _ = 1:1000                              # t = 20, ≳2 acoustic periods
        step_hall_mhd!(st, 0.02)
        push!(ts, st.time[])
        push!(as, proj(st))
    end
    # fit ω from the linearly interpolated zero crossings of a(t) ∝ cos(ωt)
    crossings = Float64[]
    for i = 1:length(as)-1
        if (as[i] > 0) != (as[i+1] > 0)
            push!(crossings, ts[i] + (ts[i+1] - ts[i]) * as[i] / (as[i] - as[i+1]))
        end
    end
    @test length(crossings) >= 4
    ωfit = π * (length(crossings) - 1) / (crossings[end] - crossings[1])
    @test isapprox(ωfit, sqrt(Ti + Te); rtol = 1e-3)
end

@testset "Hall-MHD CGL pressure-tensor force enters momentum" begin
    g, x = _hall_grid1d(64)
    st = HallMHDState(g, HallMHDModel(CGLElectrons(0.4, 0.3, 1.0, 1.0); Ti = 0.0))
    st.fields.n .= @. 1 + 0.1 * cos(x)
    st.fields.B[1] .= 1.0                           # uniform B ⇒ J = 0 ⇒ du = -(∇·P_e)/n
    hall_mhd_ohms_law!(st)
    rhs = hall_mhd_rhs!(st)
    @test maximum(abs, rhs.du[1]) > 1e-3
    for c = 1:3
        @test maximum(abs, rhs.du[c] .- (@. -st.fields.pforce[c] / st.fields.n)) < 1e-13
    end
end

@testset "Hall-MHD step validates dt before mutation; dt=0 is a no-op" begin
    # Exact preservation of uniform equilibria by committed RK4 steps is checked by the
    # density-floor testset below.
    g = FourierGrid((16, 8), (2π, 2π))
    st = HallMHDState(g, HallMHDModel(IsothermalElectrons(0.5); Ti = 0.2))
    fill!(st.fields.n, 1.0)
    fill!(st.fields.B[3], 1.0)
    hall_mhd_ohms_law!(st)
    before = _hall_fields_snapshot(st.fields)
    @test_throws ArgumentError step_hall_mhd!(st, NaN)
    @test_throws ArgumentError step_hall_mhd!(st, -0.1)
    @test _hall_fields_snapshot(st.fields) == before
    @test step_hall_mhd!(st, 0.0) === st
    @test (st.step[], st.time[]) == (0, 0.0)
    @test _hall_fields_snapshot(st.fields) == before
end

@testset "Hall-MHD step conserves periodic total mass" begin
    g, x = _hall_grid1d(64)
    st = HallMHDState(g, HallMHDModel(IsothermalElectrons(0.0); Ti = 0.0))
    st.fields.n .= @. 1 + 0.05 * cos(x)
    st.fields.ui[1] .= @. 0.1 * sin(x)
    mass0 = sum(st.fields.n) * g.dx[1]
    for _ = 1:10
        step_hall_mhd!(st, 0.01)
    end
    @test abs(sum(st.fields.n) * g.dx[1] - mass0) < 1e-11
    @test all(isfinite, st.fields.n)
end

@testset "Hall-MHD polytropic closure survives transient RK4 predictor undershoot" begin
    # Regression: an RK4 predictor stage can hand the RHS a density transiently below 0;
    # the polytropic pressure `(n/n0)^γ` must not throw a DomainError on a negative base
    # (non-integer γ). The RHS is fed such a stage state directly.
    g = FourierGrid((16, 4), (2π, 2π))
    xs = [(i - 1) * g.dx[1] for i = 1:16]
    function polytropic_state(Ti, amplitude)
        local st
        st = HallMHDState(g, HallMHDModel(PolytropicElectrons(0.5, 1.0, 5 / 3); Ti))
        for j = 1:4, i = 1:16
            st.fields.n[i, j] = 1 + amplitude * cos(xs[i])
            st.fields.B[3][i, j] = 1.0
            st.fields.ui[1][i, j] = 0.5
        end
        return st
    end
    rhs = hall_mhd_rhs!(polytropic_state(0.0, 1.01))   # min cell −0.01: an undershot stage
    @test all(isfinite, rhs.dn)
    @test all(all(isfinite, rhs.du[c]) && all(isfinite, rhs.dB[c]) for c = 1:3)
    # A committed step from a healthy warm-polytropic state completes and stays finite.
    st = polytropic_state(0.1, 0.3)
    for _ = 1:5
        step_hall_mhd!(st, 0.01)
    end
    @test all(isfinite, st.fields.n)
    @test minimum(st.fields.n) > 0
end

@testset "Hall-MHD final projection failure leaves all public fields unchanged" begin
    for T in (Float32, Float64)
        # Projection removes a purely longitudinal magnetic mode. CGL p_parallel is
        # finite before projection but exceeds T's range after |B| collapses; the
        # failed final Ohm solve must not commit the already-valid RK state.
        pressure = T === Float32 ? T(1e30) : T(1e285)
        dt = T === Float32 ? T(1e-35) : T(1e-300)
        g = FourierGrid((3,), (T(2π),))
        st = HallMHDState(g, HallMHDModel(CGLElectrons(zero(T), pressure, one(T), one(T))))
        st.fields.n .= one(T)
        for i = 1:3
            st.fields.B[1][i] = cos((i - 1) * g.dx[1])
        end
        hall_mhd_ohms_law!(st)
        before = _hall_fields_snapshot(st.fields)
        references = map(name -> getfield(st.fields, name), fieldnames(typeof(st.fields)))
        @test_throws ArgumentError step_hall_mhd!(st, dt)
        @test _hall_fields_snapshot(st.fields) == before
        @test (st.time[], st.step[]) == (zero(T), 0)
        # A retry without projection is representable. Public array references
        # remain valid across the successful transaction.
        step_hall_mhd!(st, dt; project_b = false)
        @test (st.time[], st.step[]) == (dt, 1)
        @test all(
            getfield(st.fields, name) === reference for
            (name, reference) in zip(fieldnames(typeof(st.fields)), references)
        )
        @test all(all(isfinite, v) for v in (st.fields.ui..., st.fields.B..., st.fields.E...))
    end
end

@testset "Hall-MHD density floor is an inclusive committed-state bound" begin
    for closure in (
        IsothermalElectrons(0.2),
        PolytropicElectrons(0.2, 1.0, 5 / 3),
        CGLElectrons(0.2, 0.15, 1.0, 1.0),
    )
        # Uniform n,u,B is an exact stationary solution for all three closures.
        # Shared Ohm's law floors only n < nfloor, so equality must also be a
        # valid RK4 result; use adjacent representable densities to test the bound.
        # A committed state below nfloor is rejected with every field preserved.
        nfloor = 1e-4
        st = HallMHDState(FourierGrid((4,), (1.0,)), HallMHDModel(closure; Ti = 0.3, nfloor))
        st.fields.B[1] .= 1.0
        for density in (nfloor, nextfloat(nfloor))
            st.fields.n .= density
            hall_mhd_ohms_law!(st)
            @test st.fields.floor_count[] == 0
            @test all(==(inv(density)), st.fields.ninv)
            rhs = hall_mhd_rhs!(st)
            @test all(all(iszero, a) for a in (rhs.dn, rhs.du..., rhs.dB...))
            before = _hall_fields_snapshot(st.fields)
            step_hall_mhd!(st, 0.1)
            @test _hall_fields_snapshot(st.fields) == before
        end
        @test (st.time[], st.step[]) == (0.1 + 0.1, 2)
        st.fields.n .= prevfloat(nfloor)
        hall_mhd_ohms_law!(st)
        @test st.fields.floor_count[] == length(st.fields.n)
        @test all(==(inv(nfloor)), st.fields.ninv)
        before = _hall_fields_snapshot(st.fields)
        @test_throws ArgumentError step_hall_mhd!(st, 0.1)
        @test _hall_fields_snapshot(st.fields) == before
        @test (st.time[], st.step[]) == (0.1 + 0.1, 2)
    end
end

@testset "Hall-MHD rejects nonfinite final electric fields before commit" begin
    for T in (Float32, Float64),
        closure in (IsothermalElectrons(0.0), PolytropicElectrons(0.0, 1.0, 5 / 3))

        g = FourierGrid((4,), (T(2π),))
        st = HallMHDState(g, HallMHDModel(closure))
        st.fields.n .= one(T)
        large = T(2) * sqrt(floatmax(T))
        # Disjoint u_y and longitudinal B_x give exactly zero RHS. Projection
        # spreads B_x into the occupied velocity cell, overflowing u_y*B_x
        # only in the final Ohm solve; the RK4 physical candidate stays finite.
        st.fields.ui[2][1] = large
        st.fields.B[1][2:end] .= large
        hall_mhd_ohms_law!(st)
        @test all(all(isfinite, a) for a in st.fields.E)
        rhs = hall_mhd_rhs!(st)
        @test all(all(iszero, a) for a in (rhs.dn, rhs.du..., rhs.dB...))
        before = _hall_fields_snapshot(st.fields)
        references = map(name -> getfield(st.fields, name), fieldnames(typeof(st.fields)))
        @test_throws ErrorException step_hall_mhd!(st, T(0.01))
        @test _hall_fields_snapshot(st.fields) == before
        @test (st.time[], st.step[]) == (zero(T), 0)
        @test all(all(isfinite, a) for a in (st.stage.n, st.stage.ui..., st.stage.B...))
        @test any(any(!isfinite, a) for a in st.stage.E)

        # The same physical state is admissible when projection is disabled.
        step_hall_mhd!(st, T(0.01); project_b = false)
        @test _hall_fields_snapshot(st.fields) == before
        @test (st.time[], st.step[]) == (T(0.01), 1)
        @test all(
            getfield(st.fields, name) === reference for
            (name, reference) in zip(fieldnames(typeof(st.fields)), references)
        )

        # Scaling both fields down keeps the projected electric field finite;
        # the validation must accept that neighboring physical configuration.
        st.fields.ui[2] ./= T(4)
        st.fields.B[1] ./= T(4)
        step_hall_mhd!(st, T(0.01))
        @test all(all(isfinite, a) for a in (st.fields.ui..., st.fields.B..., st.fields.E...))
        @test maximum(abs, st.fields.E[3]) > zero(T)
        @test (st.time[], st.step[]) == (T(0.01) + T(0.01), 2)
    end
end

# A circularly polarized wave has u·k = 0 and constant |B|, so the nonlinear
# equations reduce exactly to the two-mode Hall/Alfvén matrix used below.
function _hall_helical_wave_state(D, T; eta = 0.0, hyper = 0.0)
    g = FourierGrid(ntuple(_ -> 8, D), ntuple(_ -> T(2π), D))
    st = HallMHDState(g, HallMHDModel(IsothermalElectrons(0.0); η = eta, ηH = hyper))
    b0 = [d <= D ? inv(sqrt(Float64(D))) : 0.0 for d = 1:3]
    ref = D == 1 ? [0.0, 1.0, 0.0] : [1.0, -1.0, 0.0] / sqrt(2.0)
    e2 = cross(b0, ref)
    st.fields.n .= 1
    for I in CartesianIndices(st.fields.n)
        phase = sum((I[d] - 1) * g.dx[d] for d = 1:D)
        for c = 1:3
            st.fields.B[c][I] = b0[c] + 0.01 * (ref[c] * cos(phase) + e2[c] * sin(phase))
        end
    end
    return st, b0, ref, e2
end
function _hall_helical_wave_amplitude(st, e1, e2)
    g = st.g
    D = length(g.n)
    v = zeros(ComplexF64, 2)
    for I in CartesianIndices(st.fields.n)
        phase = sum((I[d] - 1) * g.dx[d] for d = 1:D)
        for (s, f) in enumerate((st.fields.ui, st.fields.B))
            v[s] += sum((e1[c] + im * e2[c]) * f[c][I] for c = 1:3) * exp(-im * phase)
        end
    end
    v ./= length(st.fields.n)
    return v
end
@testset "Hall oblique helical wave exact two-mode matrix" begin
    # The ideal (η = ηH = 0) matrix is exercised by the convergence testset below.
    eta, hyper = 0.03, 0.002
    for D in (1, 3)
        st, b0, e1, e2 = _hall_helical_wave_state(D, Float64; eta, hyper)
        initial = _hall_helical_wave_amplitude(st, e1, e2)
        for _ = 1:20
            step_hall_mhd!(st, 0.01)
        end
        k = sqrt(D)
        M = ComplexF64[0 im*k; im*k im*k^2-eta*k^2-hyper*k^4]
        expected = exp(0.2M) * initial
        measured = _hall_helical_wave_amplitude(st, e1, e2)
        @test norm(measured - expected) / norm(expected) < 2e-7
        @test maximum(abs, st.fields.n .- 1) < 1e-12
    end
end
@testset "Hall wave RK4 time convergence" begin
    D = 3
    errors = map((8, 16, 32)) do N
        st, b0, e1, e2 = _hall_helical_wave_state(D, Float64)
        initial = _hall_helical_wave_amplitude(st, e1, e2)
        for _ = 1:N
            step_hall_mhd!(st, 0.4 / N)
        end
        k = sqrt(D)
        M = ComplexF64[0 im*k; im*k im*k^2]
        norm(_hall_helical_wave_amplitude(st, e1, e2) - exp(0.4M) * initial)
    end
    @test all(log2(errors[i] / errors[i+1]) > 3.8 for i = 1:2)
end

@testset "Hall nonlinear velocity advection oracle" begin
    for (T, D) in ((Float32, 1), (Float64, 1), (Float64, 3))
        g = FourierGrid(ntuple(_ -> 16, D), ntuple(_ -> T(2π), D))
        st = HallMHDState(g, HallMHDModel(IsothermalElectrons(0)))
        st.fields.n .= 1
        amplitude = T.((0.12, -0.17, 0.09))
        k = ntuple(d -> T(d), D)
        projection = sum(k[d] * amplitude[d] for d = 1:D)
        expected_n = zeros(T, g.n)
        expected_u = ntuple(_ -> zeros(T, g.n), 3)
        for I in CartesianIndices(st.fields.n)
            phase = sum(k[d] * (I[d] - 1) * g.dx[d] for d = 1:D)
            expected_n[I] = -projection * cos(phase)
            for c = 1:3
                st.fields.ui[c][I] = amplitude[c] * sin(phase)
                expected_u[c][I] = -amplitude[c] * projection * sin(phase) * cos(phase)
            end
        end
        rhs = hall_mhd_rhs!(st)
        tolerance = T == Float32 ? 2e-6 : 2e-14
        @test maximum(abs, rhs.dn - expected_n) < tolerance
        for c = 1:3
            @test maximum(abs, rhs.du[c] - expected_u[c]) < tolerance
            @test all(iszero, rhs.dB[c])
        end
    end
end
