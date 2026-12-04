using HybridPlasmaPIC, Test, Serialization

# The transport source owners are generic in T, so these range fixtures use Float64.
tsr_rk4(z) = 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24

# Four-point real centered differentiation, independent of package FFTs. The
# even Nyquist mode has zero odd derivative and a separate positive projector.
function tsr_D4(g)
    k = Rational{BigInt}(g.kvec[1][2])
    return [mod(j - i, 4) == 1 ? k / 2 : mod(j - i, 4) == 3 ? -k / 2 : zero(k) for i = 1:4, j = 1:4]
end

function tsr_stage!(st)
    f = st.fields
    return HybridPlasmaPIC._bpressure_rhs!(st.k1, st.pressure_work.kp[1], f.B, f.pe, st, 1, 1)
end

@testset "Scaled public damping and independently paired stage energy" begin
    setprecision(BigFloat, 8192) do
        T, n = Float64, 8
        phase = [cis(2BigFloat(pi) * (i - 1) * (m - 1) / n) for i = 1:n, m = 1:n]
        amplitude, etaH, pressure, dt, gamma = 1e-80, 1e300, 1e-270, 1e98, 5 / 3
        g = FourierGrid((n,), (T(2pi) * 1e100,))
        ps = ParticleSet{1,T}(n)
        for i = 1:n
            ps.x[1][i] = T(i - 1) * g.dx[1]
        end
        set_density_weight!(ps, one(T), g)
        model = HybridModel(TransportElectrons(gamma); η = zero(T), ηH = etaH)
        st = HybridStepper(g, model, NGP(), n)
        fill!(st.fields.pe, pressure)
        for i = 1:n
            st.fields.B[2][i] = amplitude * sin(T(2pi * (i - 1) / n))
        end
        init!(st, ps)
        foreach(copyto!, st.fui, st.fields.ui)
        copyto!(st.fn, st.fields.n)
        initial = copy(st.fields.B[2])
        # The rounded Laplacian underflows; the public field uses the exact one.
        current_hat = [sum(j -> BigFloat(st.fields.J[3][j]) * conj(phase[j, m]), 1:n) for m = 1:n]
        weight = [BigFloat(etaH) * BigFloat(g.kfull[1][m])^2 * current_hat[m] for m = 1:n]
        field_reference = [real(sum(m -> weight[m] * phase[i, m], 1:n)) / n for i = 1:n]
        @test all(iszero, st.fields.lapJ[3])
        @test all(iszero, st.pressure_work.Eforce[3])
        @test any(!iszero, st.fields.E[3])
        field_error = maximum(abs, BigFloat.(st.fields.E[3]) .- field_reference)
        @test field_error / maximum(abs, field_reference) < 2048eps(T)
        tsr_stage!(st)
        loss = -sum(sum(BigFloat.(st.fields.B[c]) .* BigFloat.(st.k1[c])) for c = 1:3)
        heating = sum(BigFloat.(st.pressure_work.kp[1])) / (BigFloat(gamma) - 1)
        @test loss > 0 && heating > 0
        @test abs(loss - heating) / max(loss, heating) < 4096eps(T)
        # Modal RK4 evolution is an independent time-composition oracle;
        # use the actual stored full/centered metadata and initial samples.
        hat = [sum(j -> BigFloat(initial[j]) * conj(phase[j, m]), 1:n) for m = 1:n]
        rate = BigFloat(dt) * BigFloat(etaH)
        damping = [rate * BigFloat(g.kvec[1][m])^2 * BigFloat(g.kfull[1][m])^2 for m = 1:n]
        @test all(a -> abs(tsr_rk4(-a)) <= 1, damping)
        evolved = [tsr_rk4(-damping[m]) * hat[m] for m = 1:n]
        reference = [real(sum(m -> evolved[m] * phase[i, m], 1:n)) / n for i = 1:n]
        step!(st, ps, dt)
        damped_error = maximum(abs, BigFloat.(st.fields.B[2]) .- reference)
        @test damped_error / BigFloat(amplitude) < 4096eps(T)
        @test all(all(isfinite, a) for a in (st.fields.B..., st.fields.E..., st.fields.pe))
        @test maximum(st.fields.pe) > pressure
    end
end

function tsr_pressure_reference(g, p, u, J, gamma, etaH)
    Q = Rational{BigInt}
    derivative = tsr_D4(g)
    k = Q(g.kfull[1][3])
    projector = [isodd(i - j) ? -one(k) / 4 : one(k) / 4 for i = 1:4, j = 1:4]
    heat = zeros(Q, 4)
    for current in J
        jq = Q.(current)
        heat .+= (derivative * jq) .^ 2 .+ (k .* (projector * jq)) .^ 2
    end
    return -Q.(u[1]) .* (derivative * Q.(p)) .- Q(gamma) .* Q.(p) .* (derivative * Q.(u[1])) .+
           Q(gamma - one(gamma)) * Q(etaH) .* heat
end

@testset "Complete mixed-source public field and exact scalar context" begin
    T = Float64
    mx = floatmax(T)
    g = FourierGrid((4,), (T(4pi),))
    st = HybridStepper(g, HybridModel(TransportElectrons(T(5 / 3)); η = mx, ηH = mx), NGP(), 0)
    f = st.fields
    foreach(a -> fill!(a, one(T)), (f.n, f.pe, f.B[1]))
    f.B[2] .= T[0, 3, 0, -3]
    f.ui[2] .= -mx .* T[1, 0, -1, 0]
    expected_current = T[1.5, 0, -1.5, 0]
    expected_laplacian = T[-0.375, 0, 0.375, 0]
    @test any(!isfinite, mx .* expected_current)
    # Every product of these dyadic values is exact at this precision.
    reference = setprecision(BigFloat, 8192) do
        combined = BigFloat.(expected_current) .- BigFloat.(expected_laplacian) .- T[1, 0, -1, 0]
        T.(BigFloat(mx) .* combined)
    end
    @test ohms_law!(f, st.model, g) === f.E
    @test f.J[3] == expected_current
    @test f.lapJ[3] == expected_laplacian
    @test isequal(f.E[3], reference)
    @test all(all(isfinite, a) for a in (f.E..., f.J..., f.lapJ...))
    # This cold composition must use the canonical exact owner, independent
    # of the caller's MPFR precision/rounding and without mutating either.
    args = (-mx, mx, T(1.5), mx, Rational{BigInt}(T(-0.375)))
    for bits in (11, 53, 4096), mode in (RoundNearest, RoundDown, RoundUp)
        setprecision(BigFloat, bits) do
            setrounding(BigFloat, mode) do
                actual = HybridPlasmaPIC._complete_transport_field_value(args...)
                @test isequal(actual, reference[1])
                @test precision(BigFloat) == bits && rounding(BigFloat) === mode
            end
        end
    end
    for value in (zero(T), nextfloat(zero(T)), floatmin(T), T(1.3), floatmax(T)),
        power in (-3000, 0, 3000)

        expected = setprecision(BigFloat, 8192) do
            Rational{BigInt}(BigFloat(value) * BigFloat(2)^power)
        end
        @test HybridPlasmaPIC._exact_binary_scale(value, power) == expected
    end
end

@testset "Public hidden induction with constant E and canceled complete pressure" begin
    T, Q = Float64, Rational{BigInt}
    setprecision(BigFloat, 8192) do
        for variant in (:hidden_normal, :below_minimum)
            ek, eh, en = 200, -810, 500
            ej = variant === :hidden_normal ? -10 : -674
            ep = variant === :hidden_normal ? -100 : -1000
            eu = eh + 2ej + ek - ep
            g = FourierGrid((4,), (ldexp(T(2pi), -ek),))
            etaH, dt, gamma = ldexp(T(27), eh), T(0.5), T(2)
            @test g.kvec[1][2] == ldexp(one(T), ek)
            ps = ParticleSet{1,T}(4)
            for i = 1:4
                ps.x[1][i] = T(i - 1) * g.dx[1]
                ps.v[1][i] = ldexp(T((-4, 34, -16, 46)[i]), eu)
                ps.v[2][i] = ldexp(one(T), 2ek + 10)
            end
            set_density_weight!(ps, ldexp(one(T), en), g)
            model = HybridModel(TransportElectrons(gamma); η = zero(T), ηH = etaH)
            st = HybridStepper(g, model, NGP(), 4)
            st.fields.pe .= ldexp.(T[1, 2, 4, 8], ep)
            fill!(st.fields.B[1], ldexp(one(T), -2ek - 10))
            st.fields.B[2] .= ldexp.(T[0, 1, 0, -1], ej - ek)
            init!(st, ps)
            foreach(copyto!, st.fui, st.fields.ui)
            copyto!(st.fn, st.fields.n)
            # A caller of the raw stage owns its midpoint moments. Supply exact
            # dyadic data rather than assume deposition is an exact round trip.
            st.fui[1] .= ldexp.(T[-4, 34, -16, 46], eu)
            tsr_stage!(st)
            p, ue = st.fields.pe, st.pressure_work.ue
            @test all(iszero, tsr_pressure_reference(g, p, ue, st.fields.J, gamma, etaH))
            @test all(iszero, st.pressure_work.kp[1])
            @test all(isone, st.Escr[3]) && all(isone, st.fields.E[3])
            @test all(iszero, tsr_D4(g) * Q.(st.Escr[3]))
            @test any(!iszero, st.k1[2])
            @test maximum(abs, st.fields.lapJ[3]) > zero(T)
            initial = copy(st.fields.B[2])
            damping =
                BigFloat(dt) * BigFloat(etaH) * BigFloat(g.kvec[1][2])^2 * BigFloat(g.kfull[1][2])^2
            @test abs(tsr_rk4(-4damping)) < 1
            reference = BigFloat.(initial) .* tsr_rk4(-damping)
            if variant === :below_minimum
                # The first stage cancels exactly, but damping changes J in the
                # next stage while compression remains fixed. Its complete
                # pressure rate is then nonzero and below T's physical range.
                trial = initial .+ (dt / 2) .* st.k1[2]
                trial_current = (zeros(Q, 4), zeros(Q, 4), tsr_D4(g) * Q.(trial))
                next_pressure = tsr_pressure_reference(g, p, ue, trial_current, gamma, etaH)
                @test any(!iszero, next_pressure)
                @test all(iszero, T.(next_pressure))
                tr_rejected(() -> step!(st, ps, dt), st, ps, "complete transport pressure rate")
            else
                step!(st, ps, dt)
                @test maximum(abs, BigFloat.(st.fields.B[2]) .- reference) /
                      ldexp(BigFloat(1), ej - ek) < 4096eps(T)
            end
            # The cold replay's derivative scratch must still describe the
            # carried pressure/current, and ions retain the independently
            # evaluated ideal force rather than a resistive-field subtraction.
            ideal = deepcopy(st.fields)
            ohms_law!(ideal, HybridModel(st.model.closure; η = zero(T), ηH = zero(T)), g)
            @test isequal(st.pressure_work.Eforce, ideal.E)
            @test isequal(st.fields.J, ideal.J)
            @test isequal(st.fields.gradp, ideal.gradp)
            @test all(all(isfinite, a) for a in (st.fields.E..., st.fields.lapJ...))
        end
    end
end

@testset "Required physical rate range, rollback and restart" begin
    T = Float64
    for collection in (false, true)
        g = FourierGrid((8,), (T(2pi) * 1e150,))
        ps = ParticleSet{1,T}(8)
        for i = 1:8
            ps.x[1][i] = T(i - 1) * g.dx[1]
        end
        set_density_weight!(ps, one(T), g)
        particles = collection ? [ps, ParticleSet{1,T}(0; q = T(2), m = T(4))] : ps
        st = HybridStepper(g, HybridModel(TransportElectrons(T(5 / 3)); ηH = 1e308), NGP(), 8)
        h = sqrt(T(0.5))
        st.fields.B[2] .= 1e-160 .* T[0, h, 1, h, 0, -h, -1, -h]
        init!(st, particles)
        dt = 1e290
        @test any(any(!iszero, a) for a in st.fields.E)
        @test all(all(isfinite, a) for a in (st.fields.E..., st.fields.J..., st.fields.lapJ...))
        mktempdir() do directory
            checkpoint = joinpath(directory, "physical-rate-domain.ser")
            save_checkpoint(checkpoint, st, particles)
            saved = deserialize(checkpoint)
            pattern = "complete transport pressure rate"
            tr_rejected(() -> step!(st, particles, dt), st, particles, pattern)
            @test isequal(HybridPlasmaPIC._checkpoint_state(st, particles), saved)
            @test load_checkpoint!(st, particles, checkpoint) === st
            @test isequal(HybridPlasmaPIC._checkpoint_state(st, particles), saved)
        end
    end
    # Exact cancellation is admissible. Classification of magnetic components
    # is joint and independent of the separate pressure-heating admission.
    faraday!(out, ideal, current, g) =
        HybridPlasmaPIC._complete_transport_faraday_rhs!(out, ideal, current, 0.0, 1.0, g)
    g = FourierGrid((4,), (T(2pi),))
    current = (zeros(T, 4), T[1, 0, -1, 0], zeros(T, 4))
    ideal = map(a -> -a, current) # etaH=1 and L(J)=-J for this mode.
    output = ntuple(_ -> fill(T(NaN), 4), 3)
    faraday!(output, ideal, current, g)
    @test all(all(iszero, a) for a in output)
    long = FourierGrid((4,), (ldexp(T(2pi), 400),))
    current = (zeros(T, 4), ldexp(one(T), -1000) .* T[1, 0, -1, 0], zeros(T, 4))
    @test_throws ArgumentError faraday!(output, ntuple(_ -> zeros(T, 4), 3), current, long)
end

@testset "Inactive current still admits complete pressure and ideal source checks" begin
    T, Q = Float64, Rational{BigInt}
    for (kind, collection) in ((:pressure, false), (:ideal_induction, true))
        ek = kind === :pressure ? 0 : -400
        g = FourierGrid((4,), (ldexp(T(2pi), -ek),))
        ps = ParticleSet{1,T}(4)
        for i = 1:4
            ps.x[1][i] = T(i - 1) * g.dx[1]
            ps.v[1][i] = ldexp(T((0, 1, 0, -1)[i]), -400)
        end
        set_density_weight!(ps, one(T), g)
        particles = collection ? [ps, ParticleSet{1,T}(0; q = T(2), m = T(4))] : ps
        st = HybridStepper(g, HybridModel(TransportElectrons(T(2)); ηH = one(T)), NGP(), 4)
        kind === :pressure ? fill!(st.fields.pe, ldexp(one(T), -800)) :
        fill!(st.fields.B[2], ldexp(one(T), -400))
        init!(st, particles)
        @test all(all(iszero, a) for a in st.fields.J)
        derivative = tsr_D4(g)
        reference =
            kind === :pressure ? -2 .* Q.(st.fields.pe) .* (derivative * Q.(st.fields.ui[1])) :
            derivative * Q.(st.fields.E[3])
        @test any(!iszero, reference) && all(iszero, T.(reference))
        pattern =
            kind === :pressure ? "complete transport pressure rate" :
            "complete transport magnetic rate"
        tr_rejected(() -> step!(st, particles, one(T)), st, particles, pattern)
        # A retry with the exact-zero source remains valid after rejection and
        # retains the same public arrays and transaction phase semantics.
        for population in tr_populations(particles), component in population.v
            fill!(component, zero(T))
        end
        init!(st, particles)
        expected, other = deepcopy((st, particles))
        step!(st, particles, one(T))
        step!(expected, other, one(T))
        @test all(isequal(a, b) for (a, b) in zip(tr_state(st), tr_state(expected)))
        @test tr_clock(st) == tr_clock(expected)
        @test tr_same_particles(particles, tr_particles(other))
    end
end

@testset "Source activity respects curl axes, constants and centered nulls" begin
    T = Float64
    # Singleton, pure-Nyquist (centered null) and resolved even grids.
    for D = 1:3, n in (1, 2, 4)
        g = FourierGrid(ntuple(_ -> n, D), ntuple(_ -> T(2pi), D))
        ideal = ntuple(_ -> zeros(T, g.n), 3)
        current = ntuple(_ -> zeros(T, g.n), 3)
        active() = HybridPlasmaPIC._transport_faraday_sources_active(ideal, current, 0.0, 1.0, g)
        for I in CartesianIndices(g.n)
            ideal[1][I] = T(I[1])
        end
        @test !active()
        fill!(ideal[1], zero(T))
        for I in CartesianIndices(g.n)
            ideal[3][I] = T(I[1])
        end
        @test active() == (n > 2)
        if D >= 2
            fill!(ideal[3], zero(T))
            for I in CartesianIndices(g.n)
                ideal[1][I] = T(I[2])
            end
            @test active() == (n > 2)
        end
    end
end
