# Kinetic ions with isothermal electrons on a periodic sheared mesh.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
using Serialization
const H = HybridPlasmaPIC
const Q = H._exact_rational

@testset "The map keeps the position under translations of any size" begin
    for T in (Float32, Float64)
        # The shift is A*sin(2pi*y/Ly), which is A/2 at y/Ly = 1/12. The second amplitude
        # shifts by 125 periods and a half.
        for (amplitude, shift) in ((1 / 2, 1 / 4), (1001, 1 / 2))
            mesh = PeriodicShearGrid(FourierGrid((3, 3, 3), T.((4, 12, 4))); amplitude)
            atol = 4 * max(1, amplitude) * eps(T)
            @test all(isapprox.(to_cartesian(mesh, (1, 1, 2)), (1 + shift, 1, 2); atol))
            @test all(isapprox.(to_logical(mesh, (1, 1, 2)), (1 - shift, 1, 2); atol))
        end
        # At y/Ly = 1/4 the shift is a whole number of periods. Adding it in floating point
        # would lose the position in the first case and overflow in the second.
        for (L, shift) in ((one(T), ldexp(one(T), precision(T))), (floatmax(T), floatmax(T)))
            mesh = PeriodicShearGrid(FourierGrid((3, 3, 3), (L, T(8), T(3))); amplitude = shift)
            point = (L / 4, T(2), zero(T))
            @test to_cartesian(mesh, point) == to_logical(mesh, point) == point
        end
    end
end

# The double-double shortcuts must return the exact value rounded once.
@testset "Particle and metric rates are rounded once from the exact value" begin
    rng = Xoshiro(0x5e)
    for T in (Float32, Float64)
        draw() = T(ldexp(rand(rng) - 0.5, rand(rng, -10:10)))
        vector() = ntuple(_ -> draw(), 3)
        once(value) = H._shear_round(T, value, "reference"; preserve_nonzero = true)
        function cross(v, B, c)
            j, k = mod1(c + 1, 3), mod1(c + 2, 3)
            return Q(v[j]) * Q(B[k]) - Q(v[k]) * Q(B[j])
        end
        shortcuts = 0
        for trial = 1:200
            charge, mass, v, B = draw(), abs(draw()), vector(), vector()
            # Every second field cancels the magnetic force to its last bits.
            E = iseven(trial) ? vector() : ntuple(c -> -T(cross(v, B, c)), 3)
            rate = H._sheared_lorentz_rate(charge, mass, E, v, B)
            @test rate == ntuple(c -> once(Q(charge) * (Q(E[c]) + cross(v, B, c)) / Q(mass)), 3)
            shortcuts += last(H._lorentz_row_certified(charge, mass, E[1], v[2], B[3], v[3], B[2]))
            u = iseven(trial) ? draw() : B[1] * v[2]
            @test H._shear_drift_rate(u, B[1], v[2]) == once(Q(u) - Q(B[1]) * Q(v[2]))
        end
        @test shortcuts >= 196
        # Products below the normal range leave the shortcut.
        tiny = 4floatmin(T)
        @test H._shear_drift_rate(tiny, one(T) / 2, tiny) == tiny / 2
        @test_throws "logical position rate" H._shear_drift_rate(zero(T), tiny, tiny)
        scale = sqrt(tiny) / 64
        e, w, b = scale^2 .* vector(), scale .* vector(), scale .* vector()
        exact = ntuple(c -> once((Q(e[c]) + cross(w, b, c)) / Q(scale)), 3)
        @test H._sheared_lorentz_rate(1 / scale, one(T), e, w, b) == exact
        for amplitude in (T(0.3), tiny)
            mesh = PeriodicShearGrid(FourierGrid((5, 5, 5), T.((5, 7, 5))); amplitude)
            for y in T.(0:0.37:7)
                _, cosine = sincospi(2 * (y / T(7)))
                slope = Q(mesh.amplitude) * Q(mesh.tau) * Q(cosine) / Q(T(7))
                @test H._shear_slope(mesh, y) == once(slope)
            end
        end
    end
end

@testset "The divergence maxima equal those over all exact modes" begin
    rng = Xoshiro(0xd1)
    kvec = ntuple(d -> 2pi / d .* (-3:3), 3)
    function exact(hats)
        modes = map(CartesianIndices(hats[1])) do I
            k, z = ntuple(c -> Q(kvec[c][I[c]]), 3), ntuple(c -> hats[c][I], 3)
            parts = map(part -> abs(sum(c -> k[c] * Q(part(z[c])), 1:3)), (real, imag))
            maximum(parts), sum(c -> abs(k[c]) * max(abs(Q(real(z[c]))), abs(Q(imag(z[c])))), 1:3)
        end
        return maximum(first, modes), maximum(last, modes)
    end
    for scale in (1.0, floatmin(), sqrt(floatmax()), 0.0), solenoidal in (false, true)
        a = ntuple(_ -> scale .* randn(rng, ComplexF64, 7, 7, 7), 3)
        curl(c, I) =
            kvec[mod1(c + 1, 3)][I[mod1(c + 1, 3)]] * a[mod1(c + 2, 3)][I] -
            kvec[mod1(c + 2, 3)][I[mod1(c + 2, 3)]] * a[mod1(c + 1, 3)][I]
        hats = solenoidal ? ntuple(c -> curl.(c, CartesianIndices(a[1])), 3) : a
        @test H._sheared_divergence_maxima(hats, kvec) == exact(hats)
    end
end

@testset "Sheared ions cannot overwrite the grid in $T" for T in (Float32, Float64)
    mesh = PeriodicShearGrid(FourierGrid((3, 3, 3), T.((3, 3, 3))); amplitude = 1 / 4)
    ions = ParticleSet{3,T}(27)
    load_sheared_uniform!(ions, mesh; number_density = 1)
    for grid in (mesh._s, mesh.logical.kvec[1], mesh.logical.kfull[1])
        tracer = ParticleSet{3,T}(3)
        fill!(tracer.weight, 0)
        tracer.x = (grid, tracer.x[2], tracer.x[3])
        before = copy(grid)
        @test_throws "independent storage" ShearedPeriodicHybridPIC(mesh, [ions, tracer]; Te = 0)
        @test isequal(grid, before)
    end
    st = init!(ShearedPeriodicHybridPIC(mesh, [ions]; Te = 0, B0 = (1, 1, 1)))
    before = deepcopy((st.beta, st.fields, ions.x, ions.v))
    for grid in (mesh._s, mesh.logical.kvec[1])
        saved = copy(grid)
        fill!(grid, 0)
        @test_throws "changed" step!(st, [ions], T(1 / 1024))
        @test st.step == 0 && isequal(before, (st.beta, st.fields, ions.x, ions.v))
        copyto!(grid, saved)
        @test step!(st, [ions], 0) === st
    end
end

@testset "Whole periods of free drift preserve a sheared lattice in $T" for T in (Float32, Float64)
    mesh = PeriodicShearGrid(FourierGrid((3, 3, 3), T.((1, 3, 2))); amplitude = 1 / 4)
    many = ldexp(one(T), precision(T))
    for turns in (-many, -one(T), one(T), many)
        p = ParticleSet{3,T}(27)
        velocity = (turns, zero(T), -2turns)
        load_sheared_uniform!(p, mesh; number_density = 1, velocity)
        st = init!(ShearedPeriodicHybridPIC(mesh, [p]; Te = 0, B0 = (0, 0, 0)))
        # No forces and fixed y. The final trial and accepted endpoint
        # coincide with the starting lattice for either sign of drift.
        start, density = map(copy, p.x), copy(st.fields.n)
        step!(st, st.owners, one(T))
        @test p.x == start
        @test only(st.work.trial.species).x == start
        @test st.fields.n == density
        @test all(field -> all(iszero, field), st.fields.E)
    end
    # The represented sum of one large positive and negative rate pair
    # plus the two small rates is five. Rounding the first sum loses four.
    op = H._ShearedPositionAffine(H._RK4Affine(T(6), 6), T(3.5))
    u = 4many
    @test op(T(0.25), u, T(2), -(u - 8) / 2, T(-7)) == T(1.75)
end

# A circularly polarized wave exp(i*(k*z + w*t)) along a unit guide field, with magnetic
# amplitude b and ion velocity u. Each plane of constant z moves as a whole, so the
# transverse sums of the particle shape stay one. Along z, a deposition or a gather
# multiplies the wave by a = (3 + cos(2pi/nz))/4. Faraday's law and the Lorentz force give
#
#     w*b = k^2*b + k*a*u,    w*u = k*a*b + (a^2 - 1)*u.
#
# The equations are linear in the wave, so one RK4 step multiplies it by
# 1 + z + z^2/2 + z^3/6 + z^4/24 with z = i*w*h.
#
# The cells have unequal sides and a volume of 2, so that no wrong factor of a size is lost.
const SPACING, SHEAR, FIELD = (1 / 2, 2.0, 2.0), 1 / 4, 1 / 8
const LENGTHS = (3, 3, 5) .* SPACING
const VOLUME = prod(LENGTHS)
const K, SHAPE = 2pi / LENGTHS[3], (3 + cospi(2 / 5)) / 4
const FREQUENCY = (K^2 + SHAPE^2 - 1 + hypot(K^2 + SHAPE^2 - 1, 2K)) / 2
const SPEED = FIELD * K * SHAPE / (FREQUENCY + 1 - SHAPE^2)

wave_mesh() = PeriodicShearGrid(FourierGrid((3, 3, 5), LENGTHS); amplitude = SHEAR)

# Two populations of equal charge-to-mass ratio carry half of the charge each. `turn`
# rotates the ion velocity against the field.
function wave(; turn = 1)
    mesh = wave_mesh()
    species = [ParticleSet{3,Float64}(45; q, m = q) for q = 1:2]
    for p in species
        load_sheared_uniform!(p, mesh; number_density = 1 / 2p.q)
    end
    # The longitudinal field is zero, so the divergence test needs an absolute tolerance.
    st = ShearedPeriodicHybridPIC(mesh, species; Te = 0, div_atol = 1024eps())
    for (i, I) in enumerate(CartesianIndices((3, 3, 5)))
        slope = 2pi * SHEAR / LENGTHS[2] * cospi(2 * (I[2] - 1) / 3)
        phase = cispi(2 * (I[3] - 1) / 5)
        st.beta[1][I] = FIELD * (real(phase) - slope * imag(phase))
        st.beta[2][I] = FIELD * imag(phase)
        for p in species
            p.v[1][i], p.v[2][i] = SPEED .* reim(turn * phase)
        end
    end
    init!(st, species)
    return st, species
end

@testset "A circular wave follows its discrete dispersion relation" begin
    st, species = wave()
    start = map(p -> map(copy, p.x), species)
    h = 3 / 4
    step!(st, species, h)
    z = im * FREQUENCY * h
    growth = 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24
    @test (st.time, st.step, st.last_dt) == (h, 1, h)
    @test maximum(abs, st.fields.n .- 1) <= 64eps()
    for (i, I) in enumerate(CartesianIndices(st.g.n))
        phase = cispi(2 * (I[3] - 1) / 5)
        @test abs(complex(st.fields.B[1][I], st.fields.B[2][I]) - FIELD * growth * phase) <= 64eps()
        @test abs(st.fields.B[3][I] - 1) <= 64eps()
        moved = SPEED * phase * (growth - 1) / (im * FREQUENCY)
        for (p, x) in zip(species, start)
            @test abs(complex(p.v[1][i], p.v[2][i]) - SPEED * growth * phase) <= 64eps()
            @test max(abs(p.v[3][i]), abs(p.x[3][i] - x[3][i])) <= 64eps()
            @test abs(rem(p.x[2][i] - x[2][i] - imag(moved), LENGTHS[2], RoundNearest)) <= 64eps()
            # The x displacement passes through the curved map, which RK4 integrates with an
            # error near (w*h)^5/120 of the excursion u/w.
            physical(x, y) = x + SHEAR * sinpi(2y / LENGTHS[2])
            dx = physical(p.x[1][i], p.x[2][i]) - physical(x[1][i], x[2][i]) - real(moved)
            @test abs(rem(dx, LENGTHS[1], RoundNearest)) <= 1e-4
        end
    end
end

@testset "A gather rounds the exact sum over its stencil once" begin
    # On a node, the factors are 1/8, 3/4 and 1/8, whose sum is one. A sum of 27 rounded
    # products misses these values.
    st, (ions, _) = wave()
    E, B = (1, 2, 3) ./ 10, (4, 5, 6) ./ 10
    foreach(fill!, st.work.fields.E, E)
    foreach(fill!, st.work.fields.B, B)
    @test H._sheared_gather(st, ions, 1) == (E, B)
end

@testset "A quiet load divides each cell evenly" begin
    ions = ParticleSet{3,Float64}(8 * 45)
    options = (; number_density = 2, velocity = (1, 2, 3), particles_per_axis = 2)
    load_sheared_uniform!(ions, wave_mesh(); options...)
    # Along each axis, one ion lies a quarter of a cell before the node and one after it.
    sides, cells = CartesianIndices((2, 2, 2)), CartesianIndices((3, 3, 5))
    for d = 1:3
        place(side, cell) =
            mod((cell[d] - 1 + (side[d] == 1 ? -1 : 1) / 4) * SPACING[d], LENGTHS[d])
        @test ions.x[d] == vec([place(side, cell) for side in sides, cell in cells])
        @test all(==(d), ions.v[d])
    end
    @test all(==(2 * prod(SPACING) / 8), ions.weight)
end

# Ions with the common velocity u and the charge density 1 + a*cos(k*x) at the nodes, where
# k is a wave vector of the logical grid, in a uniform oblique field.
@testset "A density wave gives the pressure force and all sums" begin
    u, B, Te, k = (1 / 4, -1 / 2, 1 / 8), (1 / 8, 1 / 2, 1.0), 1 / 2, 2pi ./ LENGTHS
    phase = [sum(k .* SPACING .* (Tuple(I) .- 1)) for I in CartesianIndices((3, 3, 5))]
    mesh, ions = wave_mesh(), ParticleSet{3,Float64}(45; q = 2, m = 3)
    load_sheared_uniform!(ions, mesh; number_density = 1 / 2, velocity = u)
    ions.weight .*= 1 .+ vec(cos.(phase)) ./ 4
    st = ShearedPeriodicHybridPIC(mesh, [ions]; Te, B0 = B, div_atol = 1, div_rtol = 1 / 2)
    init!(st)
    # The shape factor of the deposition is 5/8 along an axis of three cells.
    a = (5 / 8)^2 * SHAPE / 4
    n = 1 .+ a .* cos.(phase)
    for I in CartesianIndices(n)
        slope = 2pi * SHEAR / LENGTHS[2] * cospi(2 * (I[2] - 1) / 3)
        force = Te * a * sin(phase[I]) / n[I] .* (k[1], k[2] - slope * k[1], k[3])
        E = (9 / 16, 15 / 64, -3 / 16) .+ force # The first part is -u x B.
        @test all(c -> abs(st.fields.E[c][I] - E[c]) <= 64eps(), 1:3)
        @test all(c -> abs(st.fields.B[c][I] - B[c]) <= 4eps(), 1:3)
    end
    report = sheared_hybrid_diagnostics(st)
    kinetic, magnetic = 3 * VOLUME / 2 * sum(abs2, u) / 2, VOLUME * sum(abs2, B) / 2
    free = Te * sum(x -> x * log(x), n) * prod(SPACING)
    @test report.number ≈ [VOLUME / 2] && report.charge ≈ [VOLUME]
    @test all(report.momentum .≈ 3 * VOLUME / 2 .* u)
    @test report.energy.kinetic ≈ kinetic && report.energy.magnetic ≈ magnetic
    @test report.energy.electron_free_energy ≈ free atol = 64eps()
    @test report.energy.total ≈ kinetic + magnetic + free
    @test report.minimum_density ≈ minimum(n) && report.maximum_shear ≈ k[2] * SHEAR
    @test abs(report.deposited_charge_defect) <= VOLUME * 4eps()
    @test all(report.mean_beta .≈ B)
    @test all(report.mean_cross_section_flux .≈ B .* VOLUME ./ LENGTHS)

    # One mode of a cosine has half its amplitude. The three terms of the divergence partly
    # cancel, but the norm that scales the relative tolerance adds their magnitudes.
    d = (1 / 4, -1 / 8, 1 / 4)
    foreach(c -> st.beta[c] .+= d[c] .* cos.(phase), 1:3)
    terms = k .* d ./ 2
    receipt = init!(st).last_report
    @test receipt.divergence ≈ abs(sum(terms)) && receipt.source_norm ≈ sum(abs, terms)
    @test receipt.tolerance ≈ 1 + sum(abs, terms) / 2
end

@testset "Diagnostics give the energy, charge and work of the wave" begin
    # With the velocity a quarter turn ahead, the field does work on the ions.
    st, species = wave(; turn = im)
    report = sheared_hybrid_diagnostics(st, species)
    @test report.energy.magnetic ≈ VOLUME * (1 + FIELD^2) / 2 rtol = 64eps()
    @test report.energy.kinetic ≈ VOLUME * SPEED^2 / 2 rtol = 64eps()
    @test report.charge ≈ [VOLUME / 2, VOLUME / 2] rtol = 64eps()
    @test maximum(abs, report.momentum) <= 64eps() * VOLUME
    @test report.quadrature_volume_defect == 0 && report.range_resolved
    work = K * FIELD * SHAPE * SPEED
    for current in (st.fields.Ji, st.fields.J)
        @test sum(sum(current[c] .* st.fields.E[c]) for c = 1:3) / 45 ≈ work rtol = 256eps()
    end
    @test abs(report.ion_work_pairing_defect) <= 256eps() * work * VOLUME
    @test abs(report.magnetic_curl_work_defect) <= 256eps() * work * VOLUME
end

@testset "A restart repeats the run, and a damaged file is refused" begin
    changed(changes) = state -> merge(state, changes)
    each_set(changes) = s -> merge(s, (; species = [merge(p, changes) for p in s.species]))
    check_restart(
        wave,
        (st, species) -> step!(st, species, 1 / 8);
        refused = [
            "keys/schema" => changed((; extra = 1)),
            "family/schema/phase" => changed((; schema = 1)),
            "configuration" => changed((; configuration = nothing)),
            "clock types" => changed((; step = 1.0)),
            "clock/completed interval" => changed((; time = 2.0, last_dt = 3.0)),
            "clock/completed interval" => changed((; time = 1 / 4, step = 1, last_dt = 1 / 8)),
            "clock/completed interval" =>
                changed((; time = nextfloat(0.0), step = 2, last_dt = nextfloat(0.0))),
            "field receipt" => changed((; last_report = nothing)),
            "malformed" => changed((; last_report = ShearedHybridFieldReport(2.0, 1.0, 1.0, true))),
            "malformed" => changed((; last_report = ShearedHybridFieldReport(0.0, 0.0, 0.0, true))),
            "divergence receipt" =>
                changed((; last_report = ShearedHybridFieldReport(0.0, 1.0, 1.0, true))),
            "population count" => changed((; species = [])),
            "keys/schema" => each_set((; extra = 1)),
            "ordinary population" => each_set((; q = 1)),
            "population inventory" => state -> (state.species[1].weight[1] = 2; state),
            "values must be finite" => state -> (state.species[1].v[1][1] = NaN; state),
            "half-open" => state -> (state.species[1].x[1][1] = -1; state),
            "precision/storage" => changed((; beta = nothing)),
            "finite matching arrays" => state -> (state.fields.ninv[1] = 0; state),
            "density/current" => state -> (state.fields.n[1] = 2; state),
            "refresh gate" => state -> (state.fields.E[1][1] = 2; state),
        ],
    )
end

@testset "The magnetic divergence ignores only line constants in $T" for T in (Float32, Float64)
    mesh = PeriodicShearGrid(FourierGrid((3, 3, 7), T.((3, 3, 3))); amplitude = 1 / 4)
    ions = ParticleSet{3,T}(63)
    load_sheared_uniform!(ions, mesh; number_density = 1)
    st = init!(ShearedPeriodicHybridPIC(mesh, [ions]; Te = 0))
    @test iszero(st.last_report.divergence) && iszero(st.last_report.source_norm)
    @test all(isone, st.beta[3])
    # Separate offsets on parallel lines are also in the null space.
    st.beta[3][1, 1, :] .= 2
    @test iszero(init!(st).last_report.divergence)
    st.beta[3][1, 1, 1] = nextfloat(T(2))
    @test_throws "divergence gate" init!(st)

    old = init!(ShearedPeriodicHybridPIC(mesh, [ions]; Te = 0, div_atol = 1024eps(T)))
    state = H._checkpoint_state(old, [ions])
    @test state.schema === 3
    legacy = merge(
        state,
        (;
            schema = 2,
            configuration = H._sh_configuration(old, 2),
            last_report = H._sheared_modal_receipt(old, state.beta),
        ),
    )
    @test_throws "configuration" H._validate_checkpoint_state(merge(state, (; schema = 2)), old)
    H._restore_checkpoint_state!(old, [ions], legacy)
    @test isequal(H._checkpoint_state(old, [ions]), state)

    # A constant in the pressure gradient or either curl can inject a
    # spurious Faraday rate even when the opening divergence is exactly zero.
    n = (7, 7, 7)
    cube = PeriodicShearGrid(FourierGrid(n, T.(n)); amplitude = 1 / 4)
    p = ParticleSet{3,T}(prod(n))
    load_sheared_uniform!(p, cube; number_density = 1)
    for B0 in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        quiet = init!(ShearedPeriodicHybridPIC(cube, [p]; Te = 1 / 2, B0))
        start = map(copy, quiet.beta)
        step!(quiet, [p], T(1 / 1024))
        @test quiet.beta == start
        @test all(a -> all(iszero, a), (quiet.fields.J..., quiet.fields.E..., p.v...))
    end
end

@testset "A relative block tolerance cannot erase positive pressure" begin
    function warm()
        mesh, ions = wave_mesh(), ParticleSet{3,Float64}(45)
        load_sheared_uniform!(ions, mesh; number_density = 1)
        # A dense peak makes a sign error at a quiet node fit the block tolerance.
        ions.weight[1] *= 16
        species = [ions]
        st = ShearedPeriodicHybridPIC(mesh, species; Te = 1 / 2, refresh_rtol = 1 / 2, div_atol = 1)
        return init!(st, species), species
    end
    erase(factor) = state -> begin
        pe = state.fields.pe
        @test 0 < 2 * minimum(pe) < maximum(pe) / 2
        pe[argmin(pe)] *= factor
        state
    end
    check_restart(
        warm,
        (st, species) -> step!(st, species, 1 / 256);
        refused = ["positive pressure" => erase(0), "positive pressure" => erase(-1)],
    )
    st, species = warm()
    erase(0)(st)
    @test_throws "positive pressure" step!(st, species, 0)
end

@testset "A stored electric peak must still resolve an underflowing product" begin
    # With no shear, v and B are uniform, so the two nonzero components
    # of -v × B are exactly -floatmin/2 and floatmin. Only the latter gives
    # the field a normal scale. Its predecessor lies within the refresh tolerance.
    a = sqrt(floatmin())
    mesh = PeriodicShearGrid(FourierGrid((3, 3, 3), (3.0, 3.0, 3.0)); amplitude = 0)
    ions = ParticleSet{3,Float64}(27)
    load_sheared_uniform!(ions, mesh; number_density = 1, velocity = (a, a / 2, 0))
    st = init!(ShearedPeriodicHybridPIC(mesh, [ions]; Te = 0, B0 = (0, 0, a)))
    @test all(==(-floatmin() / 2), st.fields.E[1])
    @test all(==(floatmin()), st.fields.E[2])
    in_directory() do directory
        path = joinpath(directory, "sheared")
        save_checkpoint(path, st)
        stored = deserialize(path)
        fill!(stored.fields.E[2], prevfloat(floatmin()))
        @test H._sh_relative_block(stored.fields.E, st.fields.E, st.refresh_rtol) === nothing
        serialize(path, stored)
        check_rejected("Ohm field underflows", st, st.owners) do
            load_checkpoint!(st, path)
        end
    end
end

@testset "Rejected steps change nothing, and invalid input is reported" begin
    st, species = wave()
    before = saved_state(st, species)
    step!(st, species, 0)
    @test isempty(differences(saved_state(st, species), before))
    check_rejected(() -> step!(st, species, -1 / 8), "nonnegative", st, species)
    check_rejected(() -> step!(st, species, Inf), "finite", st, species)
    check_rejected(() -> step!(st, species[1:1], 1 / 8), "count changed", st, species)
    check_rejected(() -> step!(st, reverse(species), 1 / 8), "order changed", st, species)
    check_rejected(() -> init!(st, reverse(species)), "order changed", st, species)
    step!(st, species, 1 / 8)
    check_rejected(() -> step!(st, species, eps() / 64), "advance the clock", st, species)
    # The first stage of this step is still finite, and a later one is not.
    check_rejected(() -> step!(st, species, 1e200), "finite", st, species)
    tiny_step = big"1e-400"
    check_rejected(() -> step!(st, species, tiny_step), "survive conversion", st, species)
    for (message, damage!) in (
        "leaf identities" => (st, p) -> p.v = map(copy, p.v),
        "values must be finite" => (st, p) -> p.v[1][1] = NaN,
        "half-open" => (st, p) -> p.x[1][1] = LENGTHS[1],
        "inventory changed" => (st, p) -> p.weight[1] = 0,
        "completed interval" => (st, p) -> st.time = -1,
        "positive actual density" => (st, p) -> st.fields.n[1] = 0,
    )
        damaged, populations = wave()
        damage!(damaged, first(populations))
        @test_throws message step!(damaged, populations, 1 / 8)
    end
    st.busy = true
    for use in (
        () -> init!(st),
        () -> step!(st, species, 1 / 8),
        () -> sheared_hybrid_diagnostics(st),
        () -> save_checkpoint("unused", st),
        () -> load_checkpoint!(st, "unused"),
        () -> archive_run("unused", st; rng_seed = 1),
        () -> load_archive!(st, "unused"),
    )
        @test_throws "already in use" use()
    end

    load!(ions; options...) =
        load_sheared_uniform!(ions, wave_mesh(); number_density = 1, options...)
    uniform(; q = 1, m = 1, options...) = load!(ParticleSet{3,Float64}(45; q, m); options...)
    model(ions; Te = 0, options...) = ShearedPeriodicHybridPIC(wave_mesh(), ions; Te, options...)
    unit_mesh(L, amplitude) = PeriodicShearGrid(FourierGrid((3, 3, 3), (L, L, L)); amplitude)
    windows(n) = ntuple(_ -> view(zeros(45), :), n)
    provenance = (UInt64.(1:45), zeros(UInt32, 45))
    views = ParticleSet{3,Float64}(windows(3), windows(3), windows(1)..., provenance..., 1, 1)
    short, shared, negative, weightless = uniform(), uniform(), uniform(), uniform()
    pop!(short.tag)
    shared.x = (shared.x[1], shared.x[1], shared.x[3])
    negative.weight[1] = -1
    weightless.weight .= 0
    second = view([uniform(), uniform()], Base.IdentityUnitRange(2:2))
    quiet, idle = ParticleSet{3,Float64}(8 * 45), model([uniform()])
    divergent, _ = wave()
    divergent.beta[3][1] = 2
    # The only nonzero product, of a tiny drift and a tiny field, is subnormal.
    tiny = sqrt(floatmin()) / 1024
    lost = model([uniform(; velocity = (tiny, 0, 0))]; B0 = (0, 0, tiny))
    check_inputs(
        "odd grid sizes" => () -> PeriodicShearGrid(FourierGrid((4, 5, 5), LENGTHS); amplitude = 0),
        "survive conversion" => () -> unit_mesh(1.0f0, 1e-60),
        "shear metric" => () -> unit_mesh(1.0, floatmax()),
        "existing particles" => () -> uniform(; particles_per_axis = 2),
        "requires three components" => () -> uniform(; velocity = (1, 2)),
        "number weight exceeds" =>
            () -> load!(quiet; number_density = nextfloat(0.0), particles_per_axis = 2),
        "ordinary Vector" => () -> load!(views),
        "independent storage" => () -> load!(shared),
        "ordinary host" => () -> model([views]),
        "counts differ" => () -> model([short]),
        "independent storage" => () -> model([shared]),
        "shear component" => () -> model([uniform()]; B0 = (floatmax(), -floatmax(), 0)),
        "finite positive stored" => () -> uniform(; q = -1),
        "finite positive stored" => () -> uniform(; m = 0),
        "finite nonnegative values" => () -> model([negative]),
        "requires three components" => () -> model([uniform()]; B0 = (0, 1)),
        "survive conversion" => () -> model([uniform()]; Te = big"1e-400"),
        "offset arrays" => () -> model(second),
        "at least one population" => () -> model(ParticleSet{3,Float64}[]),
        "positive full-f charge" => () -> model([weightless]),
        "initialize" => () -> step!(idle, idle.owners, 1 / 8),
        "initialize" => () -> sheared_hybrid_diagnostics(idle),
        "divergence gate" => () -> init!(divergent),
        "underflows" => () -> init!(lost),
    )
    for tolerances in ((; div_rtol = 1), (; div_rtol = 0), (; refresh_rtol = 1))
        @test_throws "positive allowance" model([uniform()]; tolerances...)
    end

    # The input of each result below is a number, but the result itself overflows or vanishes.
    # Here c is cos(k*x) with k > 4, so that a derivative along x exceeds its field.
    large = sqrt(floatmax())
    function extreme(change!; options...)
        population = uniform()
        change!(population, cospi.(2 .* population.x[1] ./ LENGTHS[1]))
        plasma = model([population]; options...)
        return () -> init!(plasma)
    end
    strong = model([uniform()])
    strong.beta[2] .= floatmax() / 2 .* cospi.(2 .* (0:2) ./ 3)
    check_inputs(
        "logical current is not finite" => () -> init!(strong),
        # Particles in one plane reach only three of the five cells along the third axis.
        "strictly positive" => extreme((p, c) -> p.x[3] .= 0),
        "charge density exceeds" => extreme((p, c) -> (p.x[3] .= 0; p.weight .= floatmax())),
        "ion current exceeds" => extreme((p, c) -> (p.weight .*= 2; p.v[1] .= floatmax())),
        "without losing positive pressure" =>
            extreme((p, c) -> p.weight ./= 4; Te = nextfloat(0.0)),
        "pressure gradient is not finite" =>
            extreme((p, c) -> p.weight .*= 1 .+ c; Te = 0.6floatmax()),
        "electric field is not finite" => extreme((p, c) -> p.v[1] .= 2large; B0 = (0, 0, large)),
        "magnetic rate is not representable" =>
            extreme((p, c) -> p.v[1] .= large .* c; B0 = (0, 0, large)),
    )

    # Beside a normal product, an underflowing one does not reduce the accuracy of -u x B.
    mixed = init!(model([uniform(; velocity = (tiny, 0, 1 / 8))]; B0 = (1, 0, tiny)))
    @test maximum(abs, mixed.fields.E[2] .+ 1 / 8) <= 128eps()
    # The divergence of a uniform field and its tolerance are both exactly zero.
    @test step!(mixed, mixed.owners, 0) === mixed

    mesh, ions = wave_mesh(), uniform()
    without_subnormals() do
        check_inputs(
            "gradual underflow" => () -> wave_mesh(),
            "gradual underflow" => () -> to_cartesian(mesh, (1, 1, 1)),
            "gradual underflow" => () -> load_sheared_uniform!(ions, mesh; number_density = 1),
            "gradual underflow" => () -> ShearedPeriodicHybridPIC(mesh, [ions]; Te = 0),
            "gradual underflow" => () -> init!(idle),
        )
    end
end

@testset "A plausible replacement clock cannot move the accepted shear wave" begin
    st, species = wave()
    step!(st, species, 1 / 32)
    st.time = st.last_dt = 1 / 16
    @test_throws "clock changed" sheared_hybrid_diagnostics(st)
    @test_throws "clock changed" step!(st, species, 1 / 64)
    @test st.step == 1
    st.time = st.last_dt = 1 / 32
    step!(st, species, 1 / 64)
    @test H._checkpoint_state(st, species).time == 3 / 64
end
