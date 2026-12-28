using HybridPlasmaPIC, Test, LinearAlgebra, FFTW
include(joinpath(pkgdir(HybridPlasmaPIC), "test", "support", "TestSupport.jl"))
using Main.TestSupport: contents, differences
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC)
function varying(T, n, pow, mid, shift, kind, h, forcing, expo)
    cs = CartesianIndices(n)
    W = T(2)^pow
    M = W * T(2)^expo
    pcount = length(cs)
    # Shift which population is fixed and give one component of the stream to the central species.
    split = kind in (:split, :splitbias, :slow)
    separate = kind in (:separate, :mobile)
    ps = [
        ParticleSet{length(n),T}(pcount; q = -1, m = M),
        ParticleSet{length(n),T}(pcount; q = 1, m = M),
    ]
    mobile = [false, true]
    if split
        push!(ps, ParticleSet{length(n),T}(pcount; q = 1, m = kind == :slow ? M / 4 : M * 4))
        push!(mobile, true)
    elseif separate
        push!(ps, ParticleSet{length(n),T}(pcount ÷ 3; q = 1, m = kind == :separate ? M / 16 : M))
        push!(mobile, true)
    end
    t = 0
    d = length(n)
    for (j, c) in enumerate(cs)
        k = mod1(c[d] + shift, 3)
        k == 2 && (t += 1)
        total = k == 2 ? T(mid) : W
        for (s, p) in enumerate(ps)
            separate && s == 3 && k != 2 && continue
            i = separate && s == 3 ? t : j
            p.id[i] = j
            p.weight[i] = if s == 1
                total
            elseif split
                ratio = kind == :splitbias ? T(1 / 1024) : T(1 / 4)
                total * (s == 3 ? ratio : 1 - ratio)
            elseif separate && s == 2 && k == 2
                zero(T)
            else
                total
            end
            for a in eachindex(n)
                p.x[a][i] = c[a] - 1
            end
            if s > 1
                p.v[d][i] = k == 3 ? -1 : 1
                if k == 2 && kind in (:oblique, :separate, :mobile)
                    p.v[mod1(d + 1, 3)][i] = 0.5
                end
            end
        end
    end
    st = ImplicitEMPICStepper(
        FourierGrid(n, T.(n)),
        CIC(),
        ps;
        mobile,
        c = 2,
        reduce_turns = true,
        component_forcing = forcing,
        nonlinear_atol = 128eps(T),
        nonlinear_rtol = 0,
        max_jv_shrink = 0,
    )
    if kind == :guide
        fill!(st.fields.B[mod1(d + 1, 3)], T(0.5))
    end
    init!(st, ps)
    return st, ps, T(h)
end

function advance(st, ps, h)
    try
        step!(st, ps, h)
    catch err
        hasproperty(err, :reason) || rethrow()
        return err.reason
    end
    :ok
end
function state(st, ps)
    f = st.fields
    return contents((
        f.E...,
        f.B...,
        f.J...,
        f.Jraw...,
        f.rho_n,
        f.rho_np1,
        map(p -> (p.x, p.v, p.id, p.weight), ps),
        st.time[],
        st.step[],
        st.last_dt[],
        st.last_report,
        st.source_bindings,
    ))
end
function compare(T, shift, h)
    build() = varying(T, (3,), 14, 1, shift, :slow, 12, false, 12)
    st, ps, h1 = build()
    initial = advance(st, ps, h1)
    @test initial === :ok
    if initial != :ok
        @show T shift h initial
        return
    end
    a = state(st, ps)
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        arc = joinpath(dir, "arc")
        save_checkpoint(raw, st, ps)
        archive_run(arc, st, ps; rng_seed = 154)
        next = advance(st, ps, T(h))
        b = state(st, ps)
        if next !== :ok
            @test isempty(differences(a, b))
        end
        for (load, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            other, rows, _ = build()
            load(other, rows, path)
            @test isempty(differences(a, state(other, rows)))
            @test step!(other, rows, zero(T)) === other
            @test advance(other, rows, T(h)) === next
            @test isempty(differences(b, state(other, rows)))
        end
        @show T shift h initial next
        flush(stdout)
    end
end
@testset "Split streaming histories and atomic failure" begin
    for T in (Float32, Float64), shift = 0:2, h in (12 / 128, 12 / 256, 12 / 512)
        compare(T, shift, h)
    end
end
