# julia --startup-file=no --threads=1 --project=. benchmark/open_donor_reference.jl
module OpenDonorReference
using HybridPlasmaPIC
using Random

# The first field interval freezes n = 1 and ui = 0. A singleton or two-cell
# periodic y axis has zero centered gradient and zero Fourier derivative.
# B stays zero. Each end node has heat capacity 1/(2ny) at gamma = 2.
const H = 1 / 4
const G = 1 / 2

function prepare(ny, level; max_levels = level)
    op = MixedShockOperators((3, ny), (2.0, 1.0))
    ions = ParticleSet{2,Float64}(prod(op.n))
    pe = zeros(op.n)
    for (p, I) in enumerate(CartesianIndices(op.n))
        i, j = Tuple(I)
        ions.x[1][p] = i - 1
        ions.x[2][p] = (j - 1) / ny
        ions.weight[p] = (i == 2 ? 1.0 : 0.5) / ny
        pe[I] = i == 3 || (i == 1 && j == 2) ? 2.0 : 0.0
    end
    closed = OpenHallReservoir(0.0, 0.0, 0.0)
    bath = (coefficient = G, temperature = 1.0, heat_capacity = 1.0)
    policy = ny == 1 ? :planar_donor : :multidimensional_donor
    # The fastest decay rate is 3G. The SSP(4,3) coarse/fine discrepancy
    # for that mode starts at (7/384)x^4 times its amplitude 2/3. Set the
    # gate between this discrepancy and the one on the preceding level.
    x = 3G * H / 2^level
    species = [ions]
    st = OpenHallHybrid(
        op,
        HybridModel(EvolvingElectrons(2.0)),
        species,
        [(closed, closed)];
        pe,
        electron_inflow_pressure = (0.0, 0.0),
        electron_pressure_transport = policy,
        electron_thermal_bath = (bath, bath),
        pressure_atol = x^4 / 32,
        pressure_rtol = 0.0,
        rng = Xoshiro(33),
        max_levels,
        max_births = 0,
        max_particles = prod(op.n),
        max_draws = 0,
    )
    init!(st, species)
    @assert all(isone, st.fields.n)
    return st, species
end

function reference(ny)
    # The mean gas temperature and bath temperature differ by exp(-3Gt)
    # times their initial jump. An antisymmetric pair sees a fixed bath
    # at the mean and relaxes at rate 2G. The middle node is insulated.
    q = -expm1(-3G * H) / 3
    r = -expm1(-2G * H) / 4
    left = ny == 1 ? [2q] : [4r, 2 - 4r]
    right = 2 - 2q
    pressure = [i == 1 ? left[j] : i == 2 ? 0.0 : right for i = 1:3, j = 1:ny]
    inward = (ny == 1 ? q : r, 0.0)
    outward = (ny == 1 ? 0.0 : r, q)
    reservoirs = (ny == 1 ? 1 - q : 1.0, 1 + q)
    # Integrate dS = C dT/T for each warm member of the right pair.
    entropy = log(right / 2) / 2 + log1p(q)
    return (; pressure, inward, outward, reservoirs, entropy)
end

function check_kick(st, ions)
    pe = st.fields.pe
    @assert all(a -> all(iszero, a), st.fields.B)
    @assert st.last_report.births == st.last_report.exits == 0
    @assert all(iszero, ions.v[2]) && all(iszero, ions.v[3])
    # The SBP endpoint derivatives are one-sided and dx = 1.
    err = 0.0
    for (p, I) in enumerate(CartesianIndices(pe))
        i, j = Tuple(I)
        l, r = pe[1, j], pe[3, j]
        v = H * (l, (l - r) / 2, -r)[i]
        err = max(err, abs(ions.v[1][p] - v), abs(ions.x[1][p] - (i - 1 + H * v)))
    end
    @assert err < 32eps(Float64)
    return err
end

function check_rejection(ny)
    st, species = prepare(ny, 2; max_levels = 1)
    ions = only(species)
    function snapshot()
        thermal = open_hall_diagnostics(st; donor_entropy = true).electron_pressure
        return (
            st.step[],
            st.time[],
            st.last_report,
            copy(st.fields.pe),
            map(copy, st.fields.B),
            map(copy, ions.x),
            map(copy, ions.v),
            thermal.bath.finite_reservoirs,
            thermal.donor_entropy,
            rand(deepcopy(st.rng), UInt64, 4),
        )
    end
    initial = snapshot()
    try
        step!(st, species, H)
        error("pressure refinement should have exceeded the permitted level")
    catch err
        err isa OpenHallControllerError || rethrow()
        @assert err.level == 1 && err.reason === :trial_limit
        @assert haskey(err.detail, :pressure_error) || haskey(err.detail, :bath_error)
    end
    @assert isequal(snapshot(), initial)
end

function measure(ny, level)
    st, species = prepare(ny, level)
    step!(st, species, H)
    @assert st.last_report.level == level
    kick = check_kick(st, only(species))
    pe = st.fields.pe
    @assert all(>=(0), pe) && all(iszero, pe[2, :])
    thermal = open_hall_diagnostics(st; donor_entropy = true).electron_pressure
    heat = thermal.bath.history.last
    energies = map(r -> r.energy, thermal.bath.finite_reservoirs)
    work = thermal.history.last
    @assert iszero(work.pressure_work) && all(iszero, work.outward_enthalpy)
    @assert iszero(work.spatial_defect) && abs(work.rk_defect) < 64eps(Float64)
    @assert work.delta_energy + sum(energies) - 2 == work.rk_defect
    @assert iszero(heat.inward[2]) && heat.outward[2] > 0
    @assert heat.inward[1] > 0 && (ny == 1 ? iszero(heat.outward[1]) : heat.outward[1] > 0)

    entropy = thermal.donor_entropy
    left, right = entropy.faces
    # Only the opening left link has a cold receiver. Its first Euler
    # leg takes half of one accepted substep with SSP weight 1/3.
    substeps = 2 * st.last_report.segments
    pole = Rational{BigInt}(G * H) / (6 * ny * substeps)
    @assert left.production === :positive_infinity
    @assert entropy.total.production === :positive_infinity
    @assert left.cold_heat == entropy.total.cold_heat == pole
    @assert left.regular_part == left.warm_production - pole
    @assert right.production == right.warm_production > 0
    @assert iszero(entropy.interior.gross_heat)
    @assert entropy.total.gross_heat == sum(heat.inward) + sum(heat.outward)

    ideal = reference(ny)
    received = (heat.inward..., heat.outward..., energies...)
    expected = (ideal.inward..., ideal.outward..., ideal.reservoirs...)
    errors = (
        pressure = maximum(abs, pe .- ideal.pressure),
        heat = maximum(abs, Float64.(received) .- expected),
        entropy = abs(Float64(right.production) - ideal.entropy),
    )
    println((; ny, level, substeps, pole, kick, errors))
    if level == 3
        mktempdir() do dir
            file = joinpath(dir, "donor.bin")
            save_checkpoint(file, st, species)
            restored, particles = prepare(ny, level)
            load_checkpoint!(restored, particles, file)
            saved = open_hall_diagnostics(restored; donor_entropy = true).electron_pressure
            @assert isequal(restored.fields.pe, pe)
            @assert saved.donor_entropy == entropy
            @assert saved.bath.finite_reservoirs == thermal.bath.finite_reservoirs
            @assert check_kick(restored, only(particles)) == kick
        end
    end
    return errors
end

function main()
    println((; julia = VERSION, interval = H, conductance = G))
    for ny in (1, 2)
        check_rejection(ny)
        coarse = measure(ny, 1)
        for level in (2, 3)
            fine = measure(ny, level)
            order = map((a, b) -> log2(a / b), coarse, fine)
            println((; ny, level, order))
            @assert all(p -> abs(p - 3) < 0.35, order)
            coarse = fine
        end
        @assert maximum(coarse) < 1e-7
    end
end

main()
end
