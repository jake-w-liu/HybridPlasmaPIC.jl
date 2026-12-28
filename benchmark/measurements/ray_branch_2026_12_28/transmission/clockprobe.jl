module ClockProbe
using HybridPlasmaPIC, Serialization, Test, LinearAlgebra
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
include(joinpath(pwd(), "test/models/support/heated_annulus.jl"))
function check_clock(T)
    h = T(1 / 1024)
    t = 4h
    delta = Q(eps(t))
    impossible = Q(t) + 3delta / 2
    # At t=4h, predecessor spacing = eps(t)/2. The opening
    # rounds to t with h iff it lies at 3h or nextfloat(3h).
    # Three previous steps can contribute at most eps(3h)
    # of prior rounding error. The serialized 1.5 ulps is too much.
    for p in (prevfloat(T(3) * h), T(3) * h, nextfloat(T(3) * h), nextfloat(T(3) * h, 2))
        println((;
            T,
            opening = p,
            time = p + h,
            error_to_prior = Float64((impossible - Q(h) - Q(p)) / delta),
            allowed = Float64(Q(eps(p)) / delta),
        ))
    end
    println((; T, scalar_ok = H._tah_rf_elapsed_valid(impossible, nothing, t, 4, h)))
    mesh = ring(T)
    path = (;
        sigma = [0.0, 1.0],
        y = [2.35 2.45; zeros(3, 2)],
        dep = [0.0 0.5; 0.0 0.1; 0.0 0.0],
        status = :end_of_span,
    )
    data = (; rays = [(; path.status)], amplitude = [path])
    heat = raycon_annulus_heating(
        mesh,
        H.Raycon.cmod_parameters(),
        data;
        electron_species = 1,
        electron_power = 1,
        launch_energy = 5h,
    )
    run = annulus(T; rf_heating = heat)
    for _ = 1:4
        step!(run..., h)
    end
    st = first(run)
    report(x) = toroidal_annulus_diagnostics(x...).rf_heating
    good = report(run)
    file = "clock-$T.raw"
    save_checkpoint(file, run...)
    saved = deserialize(file)
    @assert saved.rf_elapsed == 4Q(h)
    dest = annulus(T; rf_heating = heat)
    serialize("edited-" * file, merge(saved, (; rf_elapsed = impossible)))
    try
        load_checkpoint!(dest..., "edited-" * file)
        edited = report(dest)
        println((;
            T,
            result = :accepted,
            before = good.launch_reservoir.remaining_energy,
            after = edited.launch_reservoir.remaining_energy,
            work_delta = edited.cumulative_work - good.cumulative_work,
        ))
        step!(run..., h)
        step!(dest..., h)
        println((; T, final_delta = report(dest).last_work - report(run).last_work))
    catch e
        println((; T, result = :rejected, error = repr(e)))
    end
    flush(stdout)
end
for T in (Float64, Float32)
    check_clock(T)
end
end
