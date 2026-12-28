using Serialization
include(joinpath(@__DIR__, "src/test/device/support/cuda_implicit_yee_em.jl"))
function tracer(v = 0.0)
    p = ParticleSet{1,Float64}(1; q = 1, m = 1)
    p.x[1][1], p.weight[1], p.v[1][1] = 2.0, 0.0, v
    return resident(p)
end
function seed(mean, charge)
    cuda_implicit_yee_em_stepper(
        (8,),
        (8.0,),
        tracer();
        dt = 0.125,
        mean_electric_x = mean,
        background_charge = device(charge .* ((-1.0) .^ (0:7))),
    )
end
function lostmean(mean, charge)
    st = seed(mean, charge)
    try
        a = snapshot(init!(st))
        b = snapshot(step!(st))
        println((;
            mean,
            charge,
            stored = sum(BigFloat.(a.fields.E[1])) / 8,
            Ex = a.fields.E[1][1:2],
            gauss = b.latest.gauss,
            velocity = only(only(b.species).v[1]),
        ))
    catch e
        println((; mean, charge, failure = sprint(showerror, e), st.initialized))
    end
    # A zero-bias record may replay under a distinct prescribed mean.
    src = init!(seed(0.0, charge))
    for stage = 0:1
        stage == 0 || step!(src)
        s = snapshot(src)
        bad = (; s..., configuration = (; s.configuration..., mean_electric_x = mean))
        mktempdir() do dir
            raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
            serialize(raw, bad)
            archive_run(arc, src; rng_seed = 93)
            save_run(arc, bad, load_run(arc).meta)
            for (reader, file) in ((load_checkpoint!, raw), (load_archive!, arc))
                ok = try
                    reader(seed(mean, charge), file)
                    true
                catch e
                    e isa ArgumentError || rethrow()
                    false
                end
                println((; mean, stage, reader, accepts_wrong_mean = ok))
            end
        end
    end
end
for pair in ((1.0, 0x1p60), (0x1p-36, 0x1p20), (1.0, 0x1p20))
    lostmean(pair...)
end
flush(stdout)
function rounded(τ)
    rtol = τ
    for atol in (prevfloat(τ / 2), τ / 2)
        @assert atol + rtol / 2 == τ
        solve = (; atol, rtol, max_iterations = 1)
        delta = BigFloat(τ) - BigFloat(atol) - BigFloat(rtol) / 2
        result = try
            state = cuda_yee_pec_em_stepper(
                (8,),
                (8.0,),
                tracer(0.5);
                dt = 1 / 8,
                left_electric = -8τ,
                implicit = solve,
            )
            out = cuda_yee_em_host_snapshot(step!(state))
            (v = only(only(out.species).v[1]), res = out.ledger.nonlinear)
        catch e
            sprint(showerror, e)
        end
        println((; case = :PEC, τ, delta, result))
        result = try
            state = init!(
                cuda_implicit_yee_em_stepper(
                    (8,),
                    (8.0,),
                    tracer(0.5);
                    dt = 1 / 8,
                    mean_electric_x = -8τ,
                    atol,
                    rtol = rtol / 2,
                    max_iterations = 1,
                ),
            )
            out = snapshot(step!(state))
            (v = only(only(out.species).v[1]), res = out.latest.velocity_residual)
        catch e
            sprint(showerror, e)
        end
        println((; case = :periodic, τ, delta, result))
    end
end
rounded(0.125);
rounded(0x1p-37);
flush(stdout)
function stream(q, w, v)
    p = ParticleSet{1,Float64}(length(w); q, m = 0x1p110)
    p.x[1] .= 2.25
    p.weight .= abs.(w)
    p.v[2] .= v .* 0.25
    p.v[3] .= -0.5 .* v
    return resident(p)
end
function work_probe(w)
    st = init!(
        cuda_implicit_yee_em_stepper(
            (8,),
            (8.0,),
            [stream(1, w, sign.(w)), stream(-1, w, 0)];
            dt = 1 / 8,
        ),
    )
    a = snapshot(step!(st))
    terms = Array(st.motion[1].work[2])
    exact = sum(Rational{BigInt}, terms)
    rec = cuda_implicit_yee_em_host_diagnostics(st).latest.work
    println((;
        w,
        exact_rows = Float64(exact),
        terms,
        particle = Float64(rec.particle),
        path = Float64(rec.path),
        grid = Float64(rec.grid),
        kinetic = Float64(rec.kinetic),
        field = Float64(rec.field),
    ))
end
for w in (
    [1.0],
    [1.0, 0x1p60, -ldexp(1.0, 60)],
    [0x1p60, 1.0, -ldexp(1.0, 60)],
    [0x1p60, -ldexp(1.0, 60), 1.0],
)
    work_probe(w)
end
flush(stdout)

if isempty(ARGS)
    append!(ARGS, ["write", "history"])
end
module Histories
using HybridPlasmaPIC, Test
import CUDA
include("continuation.jl")
end
