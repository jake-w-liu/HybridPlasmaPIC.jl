using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
@assert VERSION >= v"1.13" && startswith(pathof(H), pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
println((; VERSION, julia = Threads.nthreads(), blas = BLAS.get_num_threads(), path = pathof(H)))
function launches()
    p = R.cmod_parameters(model = :cld3x3)
    p.t0 .= (1.1, 0, 0)
    u = PlasmaUnits(1e20, 1.0, p.cnst.mp, p.cnst.e, 4e-7 * pi, p.cnst.c)
    d = inertial_length(u)
    m = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / d,
        r_inner = 0.04 / d,
        r_outer = 0.14 / d,
        T = Float64,
    )
    common = (; s = 0.4, theta = 0.001, kr = -31.5d, kz = 0.0, amplitude = true)
    whole = R.trace_rays(u, p; common..., sigma_span = 0.02, max_conversions = 1)
    solo = R.trace_rays(u, p; common..., sigma_span = 0.011, max_conversions = 0)
    return p, u, m, whole, solo
end

function apis(p, u, m, deposition)
    e = t -> raycon_annulus_heating(m, p, t; deposition, electron_species = 1, electron_power = 1)
    i =
        t -> raycon_annulus_ion_heating(
            m,
            u,
            p,
            t;
            deposition,
            ion_species = 2,
            population = 1,
            ion_power = 1,
            deposition_scale = 1,
        )
    jsource =
        (receivers = ((ray_species = 2,), (ray_species = 3,)), launch_power = Q(1), calibration = 1)
    j = t -> H._tah_joint_ion_ray_maps(m, p, t, jsource, deposition)
    return (e, i, j)
end
parent_indices(t) = (; t.rays, t.amplitude)
function checks()
    p, u, m, result, solo = launches()
    root, child = result.rays
    parent, wave = result.amplitude
    time = only(result.conversions).sigma
    println((;
        time,
        child_end = last(child.sigma),
        root_end = last(root.sigma),
        child_dose = wave.dep[1, end],
        root_dose = parent.dep[1, end],
    ))
    @test all(r -> r.status === :end_of_span, result.rays)
    @test all(r -> r.status === :end_of_span, result.amplitude)
    shortened = deepcopy(result)
    shortened.rays[2] = (; child..., sigma = child.sigma[1:1], y = child.y[:, 1:1])
    shortened.amplitude[2] = (;
        wave...,
        sigma = wave.sigma[1:1],
        y = wave.y[:, 1:1],
        dep = wave.dep[:, 1:1],
        W = wave.W[:, 1:1],
        inkspace = [false],
        lnP = wave.lnP[1:1],
        lnE2 = wave.lnE2[1:1],
        phase = wave.phase[1:1],
        nmaslov = 0,
    )
    # A supplied parent can complete a converted segment and die later.
    # Its child starts earlier while the parent still has ample power.
    extinguished = deepcopy(result)
    extinguished.amplitude[1] = (; extinguished.amplitude[1]..., status = :absorbed)
    r = first(extinguished.amplitude)
    r.lnP[end] = -44
    r.lnE2[end] = -44
    # The original test added the entire preterminal power on top of
    # the last interval's existing dose. Keep that input as a negative.
    overdrawn = deepcopy(extinguished)
    rr = first(overdrawn.amplitude)
    rr.dep[1, end] += exp(rr.lnP[end-1])
    split = findlast(==(time), rr.sigma)
    excess = setprecision(BigFloat, 256) do
        absorbed = sum(BigFloat.(rr.dep[:, end]) .- BigFloat.(rr.dep[:, split]))
        absorbed - (exp(BigFloat(rr.lnP[split])) - exp(BigFloat(rr.lnP[end])))
    end
    @show excess
    @test excess > 0
    # Replace the last interval and leave the earlier history intact.
    r.dep[:, end] .= r.dep[:, end-1]
    r.dep[1, end] += exp(r.lnP[end-1]) - exp(r.lnP[end])
    dark = (; status = :parent_absorbed)
    premature = (; extinguished..., amplitude = Any[r, dark])
    # An independent standalone solve has its own end time.
    other = only(solo.rays)
    alone = (; other.sigma, other.y, other.status)
    separate = (rays = Any[root, child, alone], amplitude = Any[parent, wave, only(solo.amplitude)])
    # An earlier exit can be physically valid.
    edge = deepcopy(shortened)
    edge.rays[2] = (; edge.rays[2]..., status = :left_domain)
    edge.amplitude[2] = (; edge.amplitude[2]..., status = :left_domain)
    for policy in (:midpoint, :resolved)
        prepare = apis(p, u, m, policy)
        e = first(prepare)
        for (label, case) in (
            (:full, result),
            (:trimmed, parent_indices(shortened)),
            (:still_lit, extinguished),
            (:declared_dark, parent_indices(premature)),
        )
            try
                println((; policy, label, annulus = Float64(e(case).annulus_power)))
            catch err
                println((; policy, label, err))
            end
        end
        for f in prepare
            @test f(result) !== nothing
            @test f(parent_indices(result)) !== nothing
            @test f(separate) !== nothing
            @test f(parent_indices(edge)) !== nothing
            @test f(extinguished) !== nothing
            @test_throws "segment tube power loss" f(overdrawn)
            @test_throws "end of span" f(shortened)
            @test_throws "end of span" f(parent_indices(shortened))
            for mask = 1:3
                hidden(t) = (
                    rays = Any[
                        (iszero(mask & (1 << (i - 1))) ? r : (; r.parent, r.status)) for
                        (i, r) in enumerate(t.rays)
                    ],
                    amplitude = t.amplitude,
                )
                @test f(hidden(result)) !== nothing
                @test_throws "end of span" f(hidden(shortened))
            end
            @test_throws "before parent absorption" f(premature)
            @test_throws "before parent absorption" f(parent_indices(premature))
        end
    end
    println((; peak = Sys.maxrss()))
end
@testset "Linked standalone Raycon branches" checks()
