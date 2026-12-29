using Test, HybridPlasmaPIC, LinearAlgebra
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
@assert startswith(pathof(H), pwd()) &&
        VERSION == v"1.13.5" &&
        BLAS.get_num_threads() == Threads.nthreads() == 1
println((; VERSION, path = pathof(H), n = Threads.nthreads(), blas = BLAS.get_num_threads()))
const P = R.RayconProblem(;
    eq = R.cmod_parameters().eq,
    amass = [1 / 1836, 2.0],
    acharge = [-1.0, 1.0],
    n0 = fill(1e20, 2),
    na = fill(0.9, 2),
    nb = ones(2),
    t0 = fill(3.0, 2),
    ta = fill(0.9, 2),
    tb = ones(2),
    freq = 60e6,
    kphi = -10.0,
)
const U = PlasmaUnits(8.56e19, 1.0, 2P.cnst.mp, P.cnst.e, 4e-7pi, P.cnst.c)
const di = sqrt(U.mi / (U.mu0 * U.n0 * U.e^2))
const kev = U.B0^2 / (1000 * U.n0 * U.e * U.mu0)
const PA = 2.568 / kev
const L = (;
    s = 0.4,
    theta = 0.001,
    kr = -31.5 * di,
    kz = 0.0,
    sigma_span = 8e-3,
    max_conversions = 0,
    rtol = 1e-9,
    atol = 1e-10,
)
const F = (; flux_surfaces = (0.4,), blend_span = (0.1, 0.7), poloidal_samples = 64)
function grid(T)
    ToroidalAnnulusGrid(
        (5, 7, 3);
        T,
        R0 = P.eq.r0 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        elongation = P.eq.elong,
    )
end
function trial(guarded)
    m = grid(Float64)
    # Native undamped, native damped, and an overdrawn and an advanced dose.
    no = R.trace_rays(U, P; L..., amplitude = true, damping = false)
    orig = R.trace_rays(U, P; L..., amplitude = true)
    over = deepcopy(no)
    over.amplitude[1].dep[:, end] = [1.25, 0.25]
    ahead = deepcopy(orig)
    a = only(ahead.amplitude)
    a.dep[:, 2:end] .= a.dep[:, end]
    modest = deepcopy(no)
    modest.amplitude[1].dep[:, end] = [0.001, 0.001]
    drop = deepcopy(orig)
    drop.amplitude[1].dep[1, :] .*= 0.9
    for deposition in (:midpoint, :resolved)
        e(t) =
            raycon_annulus_heating(m, P, t; electron_species = 1, electron_power = 4.0, deposition)
        i(t) = raycon_annulus_ion_heating(
            m,
            U,
            P,
            t;
            ion_species = 2,
            population = 1,
            ion_power = 4.0,
            deposition_scale = 1.0,
            deposition,
        )
        for call in (e, i), t in (over, ahead, modest)
            if guarded
                @test_throws "segment tube power loss" call(t)
            else
                @test call(t) !== nothing
            end
        end
        # A lower, prescribed channel with the same change of power can
        # represent losses in other unobserved channels. Report the bound.
        @test e(drop) !== nothing
        @test e(orig) !== nothing
        @test i(orig) !== nothing
        @test i(no).annulus_power == 0
        synthetic = (;
            over.rays,
            amplitude = [(;
                over.amplitude[1].sigma,
                over.amplitude[1].y,
                over.amplitude[1].status,
                over.amplitude[1].dep,
            )],
        )
        @test e(synthetic) !== nothing
        @test i(synthetic) !== nothing
    end
    if guarded
        for loggain in (-740.0, -709.0, -500.0, -200.0, -3.25, 0.0, 3.25, 200.0, 500.0, 709.0),
            damping in (true, false)

            t = R.trace_rays(U, P; L..., amplitude = true, lnE20 = loggain, damping)
            @test only(t.amplitude).status === :end_of_span
            @test H._tah_ray_absorption_paths(t, 2) !== nothing
        end
    end
end

@testset "Recorded segment power" trial(only(ARGS) == "fixed")
