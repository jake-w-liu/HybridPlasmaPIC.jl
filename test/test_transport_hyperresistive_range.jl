using HybridPlasmaPIC, Test

function thr_expected(initial::T, ηH, lap) where {T}
    setprecision(BigFloat, 8192) do
        T(BigFloat(initial) - BigFloat(ηH) * BigFloat(lap))
    end
end

function thr_fixture(::Type{T}, ::Val{D}, kind) where {T,D}
    short = kind === :lapJ_overflow
    length1 = short ? T(2pi) * (T === Float32 ? T(1e-12) : T(1e-100)) : T(2pi)
    n = ntuple(d -> d == 1 ? 8 : 2, D)
    g = FourierGrid(n, ntuple(d -> d == 1 ? length1 : T(2pi), D))
    ηH =
        short ? (T === Float32 ? T(1e-26) : T(1e-300)) :
        (kind === :sum_overflow ? floatmax(T) / T(2) : floatmax(T))
    γ = short ? T(5 / 3) : T(1.1)
    st = HybridStepper(g, HybridModel(TransportElectrons(γ); η = zero(T), ηH), CIC(), 0)
    f = st.fields
    for a in (f.n, f.ninv, st.fn, f.pe)
        fill!(a, one(T))
    end
    for I in CartesianIndices(n)
        θ = T(2pi * (I[1] - 1) / n[1])
        if short
            f.B[2][I] = (T === Float32 ? T(1e4) : T(1e80)) * sin(θ)
        else
            f.B[2][I] = T(3) + T(1.2) * sin(θ)
            scale =
                kind === :sum_overflow ? -T(0.75) * floatmax(T) :
                (kind === :product_cancel ? T(0.6) * floatmax(T) : zero(T))
            f.ui[1][I] = scale * (cos(θ) / f.B[2][I])
            st.fui[1][I] = f.ui[1][I]
        end
    end
    return st
end

# Direct wide DFT on one nonconstant axis, independent of package FFT execution.
function thr_lap_reference(values, full_modes, phase)
    n = length(values)
    hat = [sum(j -> BigFloat(values[j]) * conj(phase[j, m]), 1:n) for m = 1:n]
    return [real(sum(m -> -BigFloat(full_modes[m])^2 * hat[m] * phase[i, m], 1:n)) / n for i = 1:n]
end
thr_line(a) = view(a, :, ntuple(_ -> 1, ndims(a) - 1)...)

function thr_stage!(st)
    f = st.fields
    return HybridPlasmaPIC._bpressure_rhs!(st.k1, st.pressure_work.kp[1], f.B, f.pe, st, 1, 1)
end

function thr_error(f)
    try
        f()
    catch caught
        return caught
    end
    return nothing
end

@testset "Hyperresistive scalar range and ordinary arithmetic" begin
    # The scalar owner is generic in T; Float64 also carries the fma regression.
    T = Float64
    value(args...) = HybridPlasmaPIC._hyperresistive_field_value(args...)
    mx, tiny = floatmax(T), nextfloat(zero(T))
    initials = T[-mx, -1, -0.0, 0, tiny, floatmin(T), 1, nextfloat(one(T)), mx]
    coefficients = T[tiny, floatmin(T), eps(T), 1, nextfloat(one(T)), 2, mx]
    laplacians = T[-mx, -1, -tiny, 0, tiny, prevfloat(one(T)), 1, mx]
    for initial in initials, ηH in coefficients, lap in laplacians
        ordinary = initial - ηH * lap
        expected = isfinite(ordinary) ? ordinary : thr_expected(initial, ηH, lap)
        if isfinite(expected)
            actual = value(initial, ηH, lap)
            @test actual isa T && isequal(actual, expected)
        else
            @test_throws ArgumentError value(initial, ηH, lap)
        end
    end
    # An unconditional fused/exact expression would alter a finite old result.
    initial, ηH, lap = one(T), nextfloat(one(T)), prevfloat(one(T))
    @test !isequal(initial - ηH * lap, fma(-ηH, lap, initial))
    @test isequal(value(initial, ηH, lap), initial - ηH * lap)
    for operands in ((T(Inf), one(T), one(T)), (one(T), T(NaN), one(T)), (one(T), one(T), -T(Inf)))
        @test_throws ArgumentError value(operands...)
    end
    # The existing exact owner must neither depend on nor change MPFR context.
    expected = thr_expected(mx, T(2), T(0.75) * mx)
    for bits in (11, 53, 4096), mode in (RoundNearest, RoundDown, RoundUp)
        setprecision(BigFloat, bits) do
            setrounding(BigFloat, mode) do
                @test isequal(value(mx, T(2), T(0.75) * mx), expected)
                @test precision(BigFloat) == bits && rounding(BigFloat) === mode
            end
        end
    end
    # Exact threshold neighbor where minimum Julia's software fma returned -Inf.
    initial = reinterpret(Float64, 0x7c8ffffffffffff9)
    @test value(initial, nextfloat(1.0), prevfloat(floatmax(Float64))) === -floatmax(Float64)
end

@testset "Public hyperresistive workspace and field range" begin
    # Float32 is kept: its Float64 source-scale bounds cannot overflow.
    setprecision(BigFloat, 8192) do
        local f, st, before
        n = 8
        phase = [cis(2BigFloat(pi) * (i - 1) * (m - 1) / n) for i = 1:n, m = 1:n]
        for T in (Float32, Float64),
            D in (1, 3),
            kind in (:lapJ_overflow, :product_cancel, :product_overflow, :sum_overflow)

            st = thr_fixture(T, Val(D), kind)
            f, g = st.fields, st.g
            ideal = HybridModel(st.model.closure; η = zero(T), ηH = zero(T))
            ohms_law!(f, ideal, g)
            force = map(copy, f.E)
            reference = thr_lap_reference(thr_line(f.J[3]), g.kfull[1], phase)
            before = map(copy, tr_fields(f))
            if kind === :product_cancel
                @test ohms_law!(f, st.model, g) === f.E
                @test all(all(isfinite, a) for a in (f.E..., f.lapJ...))
                @test any(!isfinite(T(st.model.ηH) * x) for x in f.lapJ[3])
                for c = 1:3, I in eachindex(f.E[c])
                    ordinary = force[c][I] - T(st.model.ηH) * f.lapJ[c][I]
                    expected =
                        isfinite(ordinary) ? ordinary :
                        thr_expected(force[c][I], T(st.model.ηH), f.lapJ[c][I])
                    @test isequal(f.E[c][I], expected)
                end
                actual = thr_line(f.lapJ[3])
                @test maximum(abs, BigFloat.(actual) .- reference) <=
                      256eps(T) * maximum(abs, reference)
                thr_stage!(st)
                @test all(all(isfinite, a) for a in (st.k1..., st.pressure_work.kp[1]))
                continue
            end
            err = thr_error(() -> ohms_law!(f, st.model, g))
            pattern = kind === :lapJ_overflow ? "Laplacian" : "electric field"
            @test err isa ArgumentError && occursin(pattern, sprint(showerror, err))
            if kind === :lapJ_overflow
                @test maximum(abs, reference) > BigFloat(floatmax(T))
                @test maximum(abs, BigFloat(st.model.ηH) .* reference) < BigFloat(floatmax(T))
                @test any(!isequal(a, saved) for (a, saved) in zip(tr_fields(f), before))
            else
                @test all(all(isfinite, a) for a in f.lapJ)
            end
            @test_throws ArgumentError thr_stage!(st)
        end
    end
    # Inactive hyperresistivity retains its complete prior no-op, even for scratch.
    st = thr_fixture(Float64, Val(2), :product_cancel)
    f = st.fields
    foreach(a -> fill!(a, NaN), f.J)
    foreach(a -> fill!(a, Inf), f.lapJ)
    before = map(copy, (f.E..., f.J..., f.lapJ...))
    @test HybridPlasmaPIC._add_hyperresistive_field!(f.E, f.J, f.lapJ, 0.0, st.g) === f.E
    @test all(isequal(a, b) for (a, b) in zip((f.E..., f.J..., f.lapJ...), before))
end

@testset "Hyperresistive range rejection restores coupled public state" begin
    T = Float64
    function thr_populations(st, collection)
        ps = ParticleSet{1,T}(16)
        load_lattice!(ps, (zero(T),), st.g.L, (16,))
        set_density_weight!(ps, one(T), st.g)
        return collection ? [ps, ParticleSet{1,T}(0; q = T(2), m = T(4))] : ps
    end
    for collection in (false, true)
        st = thr_fixture(T, Val(1), :lapJ_overflow)
        populations = thr_populations(st, collection)
        tr_rejected(() -> init!(st, populations), st, populations, "Laplacian")
        badB = map(copy, st.fields.B)
        foreach(a -> fill!(a, zero(T)), st.fields.B)
        init!(st, populations)
        mktempdir() do directory
            checkpoint = joinpath(directory, "valid-before-range.ser")
            save_checkpoint(checkpoint, st, populations)
            foreach(copyto!, st.fields.B, badB)
            dt = T(1e-285)
            tr_rejected(() -> step!(st, populations, dt), st, populations, "Laplacian")
            # Persistence restores physical state; the failed step's transaction
            # already restored the derived scratch.
            load_checkpoint!(st, populations, checkpoint)
            control = thr_fixture(T, Val(1), :lapJ_overflow)
            foreach(a -> fill!(a, zero(T)), control.fields.B)
            other = thr_populations(control, collection)
            init!(control, other)
            step!(st, populations, dt)
            step!(control, other, dt)
            @test all(isequal(a, b) for (a, b) in zip(tr_state(st), tr_state(control)))
            @test tr_clock(st) == tr_clock(control)
            @test tr_same_particles(populations, tr_particles(other))
        end
    end
end
