using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
@assert VERSION == v"1.13.5" &&
        startswith(pathof(HybridPlasmaPIC), pwd()) &&
        Threads.nthreads() == BLAS.get_num_threads() == 1
const helpers = joinpath(
    pwd(),
    "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/common/pressure.jl",
)
include_string(@__MODULE__, first(split(read(helpers, String), "function damage(t)")), helpers)
function coupled(T)
    data = setup((4.0, 2.0, 0.25), (2.0, 1.0, 0.5); T)
    cfg = (; data..., launch = (; data.launch..., s = 0.62, sigma_span = 1e-5))
    sel = (; SURFACE..., blend_span = (0.1, 0.5))
    e = electrons(cfg; feedback = sel, deposition = :resolved)
    pairs = (3 => 1, 2 => 2)
    h = raycon_annulus_ion_heating(
        cfg.mesh,
        cfg.units,
        cfg.prob,
        pairs;
        ion_power = POWER,
        deposition_scale = 1,
        feedback = (; sel..., ion_populations = pairs),
        deposition = :resolved,
        cfg.launch...,
    )
    pe = T(Q(data.base.T[1]) / h.ray.temperature)
    return plasma(
        data,
        [beams(data, 1, 1, 0.5, pe), beams(data, 2, 2, 0.25, pe)],
        pe;
        rf_heating = e,
        ion_rf_heating = h,
    )
end
function challenge(T, count)
    fresh() = count == 3 ? coupled(T) : pair(T, count)
    run = fresh()
    step!(run..., STEP)
    st = first(run)
    @test st.rf_heating.projection == st.ion_rf_heating.projection
    mktempdir() do dir
        bin = joinpath(dir, "good")
        arch = joinpath(dir, "archive")
        save_checkpoint(bin, run...)
        archive_run(arch, run...)
        good = deserialize(bin)
        d, t = only(good.rf_feedback.samples)
        a = good.ion_rf_phase.moments
        number(x) =
            count == 1 ? only(x)[1] :
            sum(
                Q(st.owners[b].q) * x[2i, 1] for
                (i, (_, b)) in enumerate(st.ion_rf_heating.ray.ion_populations)
            )
        base = number(a) * Q(st.rf_heating.ray.units[1])
        @test abs(Q(d) / base - 1) < 2eps(T)
        @show T count d Float64(base) Float64(Q(d) / base - 1)
        for kind in (:doubled_number, :same_pressure)
            broken = deepcopy(good)
            if kind === :doubled_number
                moments = broken.ion_rf_phase.moments
                if count == 1
                    moments[1] = Base.setindex(moments[1], 2 * moments[1][1], 1)
                else
                    moments[2, 1] *= 2
                end
            else
                broken.rf_feedback.samples[1] = (d * 2, t / 2)
            end
            d2, t2 = only(broken.rf_feedback.samples)
            @test Q(d2) * Q(t2) == Q(d) * Q(t)
            ratio = Float64(
                Q(d2) / (Q(st.rf_heating.ray.units[1]) * number(broken.ion_rf_phase.moments)),
            )
            @test abs(ratio - 1) > 0.28
            badfile = joinpath(dir, "bad")
            serialize(badfile, broken)
            dest = fresh()
            load_checkpoint!(dest..., bin)
            step!(dest..., STEP)
            @test first(dest).step == 2
            function restore()
                try
                    load_checkpoint!(dest..., badfile)
                    return "ACCEPTED"
                catch err
                    err isa ArgumentError || rethrow()
                    return sprint(showerror, err)
                end
            end
            sample = @timed restore()
            println((;
                T,
                count,
                kind,
                density_ratio = ratio,
                sample.value,
                step_after = first(dest).step,
                sample.time,
                sample.bytes,
            ))
            flush(stdout)
            @test occursin("opening electron density", sample.value)
            @test first(dest).step == 2
            load_archive!(dest..., arch)
            @test first(dest).step == 1 &&
                  first(dest).rf_feedback.samples == good.rf_feedback.samples &&
                  first(dest).ion_rf_phase.moments == a
            @test iszero(toroidal_annulus_diagnostics(dest...).accounting_defect)
        end
    end
end
@testset "Common density" begin
    for (T, count) in ((Float64, 1), (Float32, 2), (Float64, 3), (Float32, 3))
        @testset "$T $count" challenge(T, count)
    end
end
