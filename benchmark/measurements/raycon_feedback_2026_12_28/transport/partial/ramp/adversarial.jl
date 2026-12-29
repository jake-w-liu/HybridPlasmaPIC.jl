using HybridPlasmaPIC, Test, LinearAlgebra, Serialization, FFTW
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == BLAS.get_num_threads() == 1 &&
        startswith(pathof(HybridPlasmaPIC), pwd())
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(HybridPlasmaPIC)
const verified = only(ARGS) == "after"
module History
using Main: verified
using HybridPlasmaPIC, Test
const helpers = joinpath(
    pwd(),
    "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/common/pressure.jl",
)
include_string(@__MODULE__, first(split(read(helpers, String), "function damage(t)")), helpers)
low(x) = (Q(prevfloat(x)) + Q(x)) / 2
high(x) = Q(x) + Q(eps(x)) / 2
function challenge(T, count)
    run = pair(T, count)
    step!(run..., STEP)
    mktempdir() do dir
        arc = joinpath(dir, "test.arc")
        archive_run(arc, run...)
        original = H.load_run(arc)
        saved = deepcopy(original.state)
        st = first(run)
        d, t = only(saved.rf_feedback.samples)
        unit = Q(st.rf_heating.ray.units[1])
        scale = Q(st.rf_heating.ray.temperature) * unit
        mat = saved.ion_rf_phase.moments
        n0 = count == 1 ? only(mat)[1] : mat[2, 1] + mat[4, 1]
        pressure = count == 1 ? only(mat)[3] : mat[1, 1]
        # Choose an exact charge moment so the admissible projected density
        # intersects the rounded density cell but cannot give the stored
        # temperature at the recorded pressure.
        p = pressure * scale
        B = p / high(t)
        if B <= low(d)
            p = (Q(d) + 3Q(eps(d)) / 8) * (Q(t) + 3Q(eps(t)) / 8)
            B = p / high(t)
        end
        ceiling = (low(d) + min(B, high(d))) / 2
        y = (ceiling - unit * Q(nextfloat(zero(T))) / 2) / (1 + Q(eps(T)) / 2)
        n = y / unit
        if count == 1
            mat[1] = (n, only(mat)[2], p / scale)
        else
            mat[2, 1] = n - mat[4, 1]
            mat[1, 1] = p / scale
        end
        upper = y + unit * (Q(eps(T)) * n + Q(nextfloat(zero(T)))) / 2
        @test upper == ceiling
        @test low(d) < upper < high(d)
        @test p > upper * high(t)
        @test H._tah_rf_pressure_matches((d, t), p)
        @test H._tah_rf_density_matches(T, d, n, unit)
        println((;
            T,
            count,
            d,
            t,
            delta = Float64(n / n0 - 1),
            pressure_changed = p != pressure * scale,
            density_bound_ulp = Float64((upper - Q(d)) / Q(eps(d))),
            required_ulp = Float64((B - Q(d)) / Q(eps(d))),
        ))
        raw = joinpath(dir, "bad.raw")
        inv = joinpath(dir, "bad.arc")
        serialize(raw, saved)
        H.save_run(inv, saved, original.meta)
        for (reader, path) in ((load_checkpoint!, raw), (load_archive!, inv))
            dest = pair(T, count)
            load_archive!(dest..., arc)
            step!(dest..., STEP)
            before = H._checkpoint_state(dest...)
            status = try
                reader(dest..., path)
                "ACCEPTED"
            catch err
                err isa ArgumentError || rethrow()
                sprint(showerror, err)
            end
            println((; T, count, reader, status, step = first(dest).step))
            flush(stdout)
            if verified
                @test occursin("opening electron density", status)
                @test first(dest).step == 2
                after = H._checkpoint_state(dest...)
                @test before.fields == after.fields && before.species == after.species
                @test before.rf_feedback.samples == after.rf_feedback.samples &&
                      before.ion_rf_phase.moments == after.ion_rf_phase.moments
            else
                @test status == "ACCEPTED" && first(dest).step == 1
            end
        end
    end
end
@testset "Shared density and temperature" begin
    for (T, count) in ((Float64, 1), (Float32, 2))
        challenge(T, count)
    end
end
end
module Chronology
using Main: verified
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const R = H.Raycon
const p = R.cmod_parameters(; model = :cld3x3)
p.t0 .= (1.1, 0.0, 0.0)
const u = PlasmaUnits(1e20, 1.0, p.cnst.mp, p.cnst.e, 4e-7pi, p.cnst.c)
const di = inertial_length(u)
const m = ToroidalAnnulusGrid(
    (3, 5, 3);
    R0 = 0.67 / di,
    r_inner = 0.04 / di,
    r_outer = 0.14 / di,
    T = Float64,
)
const js = (
    receivers = ((ray_species = 2,), (ray_species = 3,)),
    launch_power = Rational{BigInt}(1 // 4),
    calibration = 1,
)
function challenge()
    data = R.trace_rays(
        u,
        p;
        s = 0.4,
        theta = 0.001,
        kr = -31.5di,
        kz = 0.0,
        amplitude = true,
        sigma_span = 0.02,
        max_conversions = 1,
    )
    a, b = data.rays
    x, y = data.amplitude
    @test a.status === x.status === :end_of_span
    @test last(a.sigma) < first(y.sigma) + 0.02
    @test y.dep[1, end] > 0
    bare = (; a.status, a.parent)
    shifted = (; b..., sigma = b.sigma .+ 0.02)
    bias = last(x.lnP) - first(y.lnP) - 1.0
    child = (;
        y...,
        sigma = y.sigma .+ 0.02,
        lnP = y.lnP .+ bias,
        lnE2 = y.lnE2 .+ bias,
        dep = y.dep .* exp(bias),
    )
    @test first(child.lnP) < last(x.lnP)
    # The parent has ended at sigma=0.02 and cannot spawn a child starting at 0.03397.
    println((; parent = last(a.sigma), birth = first(child.sigma), electron = y.dep[1, end]))
    for deposition in (:midpoint, :resolved)
        e(t) = raycon_annulus_heating(m, p, t; electron_species = 1, electron_power = 1, deposition)
        i(t) = raycon_annulus_ion_heating(
            m,
            u,
            p,
            t;
            ion_species = 2,
            population = 1,
            ion_power = 1,
            deposition_scale = 1,
            deposition,
        )
        j(t) = H._tah_joint_ion_ray_maps(m, p, t, js, deposition)
        valid = (; data.rays, data.amplitude)
        root = (rays = [a], amplitude = [x])
        late = (rays = [a, shifted], amplitude = [x, child])
        noboth = (rays = [bare, (; b.status, b.parent)], amplitude = [x, child])
        println((;
            deposition,
            root = Float64(e(root).annulus_power),
            with_child = Float64(e(valid).annulus_power),
            unchanged = first(child.lnP),
            bound = last(x.lnP),
        ))
        for f in (e, i, j)
            @test f(valid) !== nothing
            for d in (
                late,
                noboth,
                (; late..., amplitude = Any[x, (; child.y, child.sigma, child.dep, child.status)]),
            )
                if verified
                    @test_throws "after its parent" f(d)
                else
                    @test f(d) !== nothing
                end
            end
        end
    end
end
@testset "Child after the parent span" challenge()
end
