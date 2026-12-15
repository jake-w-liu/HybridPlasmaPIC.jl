# julia --startup-file=no --threads=1 --project=. benchmark/planar_ngp_calendar.jl
module PlanarNGPCalendar
using HybridPlasmaPIC

function control(::Type{T}) where {T}
    tol = 128eps(T)
    return (
        pair = :projected_euler_heun_v1,
        metric = :component_max_v1,
        domain = :ngp_planar_one_sided_v1,
        atol = (x = tol, v = tol, E = tol, B = tol, clock = tol),
        rtol = (x = zero(T), v = zero(T), E = zero(T), B = zero(T), clock = zero(T)),
        h_min = T(1 / 128),
        h_max = T(1 / 2),
        max_trials = 128,
        max_force_evals = 100_000,
        max_deposits = 1_000_000,
        max_fft_calls = 100_000,
        max_report_cells = 2_000_000,
    )
end

function reject(f, reason)
    try
        f()
    catch err
        err isa ArgumentError && occursin(reason, sprint(showerror, err)) || rethrow()
        return
    end
    error("expected rejection for $reason")
end

# The two unit charges leave node 1 in opposite directions. The fixed
# charge cancels their initial density, and the mean current vanishes.
# On the four unit cells the resulting density (-2,1,0,1) consists of
# -cos(πx/2) and a Nyquist component -cos(πx). Only the first contributes
# to the impulse, I = sin(πx/2)/(π/2). This predicts nonzero signed work.
function charged_pair(::Type{T}) where {T}
    g = FourierGrid((4,), (T(4),))
    a, b = ParticleSet{1,T}(2), ParticleSet{1,T}(1; q = -2)
    fill!(a.x[1], zero(T))
    b.x[1][1] = zero(T)
    a.v[1] .= (1, -1)
    a.id .= (11, 12)
    b.id[1] = 21
    species = [a, b]
    mobile = [true, false]
    field = zeros(T, 4)
    plan = empic1d_ngp_localize(g, species, nothing, field, field, one(T); mobile)
    half = T(1 / 2)
    @assert plan.duration == half && plan.phase.bracket == (half, half)
    @assert [r.exact for r in plan.phase.roots] == [1 // 2, 1 // 2]
    @assert [p.winding for p in plan.phase.positions[1].heun] == [0, -1]
    endpoint = deepcopy(species)
    endpoint[1].x[1] .= (half, T(7 / 2))
    jump = empic1d_charge_jump(g, field, endpoint, plan)
    owners = [[1, 1], [1]]
    left = (population = 1, particle = 2, id = UInt64(12), direction = -1)
    right = (population = 1, particle = 1, id = UInt64(11), direction = 1)
    group = empic1d_charge_jump(g, field, endpoint, owners, [left, right]; mobile)
    @assert isequal(jump, group)
    reject("repeats a particle") do
        empic1d_charge_jump(g, field, endpoint, owners, [left, left]; mobile)
    end
    @assert owners == [[1, 1], [1]] && all(iszero, field)
    @assert jump.owners_after == [[2, 4], [1]]
    @assert jump.charge_delta == jump.ideal_charge_delta == [-2, 1, 0, 1]
    expected = [0, 2 / π, 0, -2 / π]
    err = maximum(abs, jump.impulse .- expected)
    @assert err <= 8eps(T)
    @assert jump.electric_after == -jump.impulse
    energy = sum(abs2, Rational{BigInt}.(jump.impulse)) / 2
    @assert jump.work.field_change == energy == -jump.work.used
    @assert iszero(jump.work.field_defect)

    st = PlanarNGPEMPICStepper(g, species; mobile, error_control = control(T))
    init!(st)
    step!(st, half)
    obs = electromagnetic_diagnostics(st; macro_continuity = true)
    row = only(obs.last_ngp_macro.accepted)
    @assert row.crossings == jump.crossings && row.source_after == 1 // 2
    @assert a.x == endpoint[1].x && a.v == endpoint[1].v
    @assert obs.owners == jump.owners_after && st.inner.Ex == jump.electric_after
    @assert obs.work.coupling_defect == obs.work.total_defect == energy
    receipt = obs.macro_continuity
    @assert receipt.charge_delta == jump.ideal_charge_delta
    @assert receipt.impulse == jump.impulse && receipt.absolute <= receipt.bound
    @assert iszero(receipt.dc.impulse) && iszero(receipt.dc.charge_delta)
    @assert receipt.nyquist.charge_delta == -1 && iszero(receipt.nyquist.impulse)
    println((; T, case = :charged_pair, err, work = Float64(jump.work.used), receipt.relative))
end

# Two coincident counterstreams of opposite charge make the zero-field
# ballistic trajectory exact, even during simultaneous changes of owner.
function streams(::Type{T}; quantum = nothing) where {T}
    species = [ParticleSet{1,T}(2; q) for q in (1, -1)]
    for (s, ps) in enumerate(species)
        ps.x[1] .= (1 / 2, 7 / 2)
        ps.v[1] .= (1, -1)
        ps.id .= (10s + 1, 10s + 2)
    end
    return PlanarNGPEMPICStepper(
        FourierGrid((4,), (T(4),)),
        species;
        error_control = control(T),
        species_dt = T[1/2, 3/4],
        event_budget = 64,
        adaptive_nominal_quantum = quantum,
    )
end

function retimed(::Type{T}) where {T}
    st = streams(T)
    init!(st)
    half = T(1 / 2)
    step!(st, zero(T))
    @assert electromagnetic_diagnostics(st).owners == [[2, 1], [2, 1]]
    step!(st, half)
    obs = electromagnetic_diagnostics(st)
    tie = first(obs.last_ngp_macro.accepted)
    @assert iszero(tie.duration) && tie.smooth === nothing
    @assert [(r.from, r.to) for r in tie.crossings] == [(1, 4), (1, 4)]
    @assert obs.next_deadline == [1 // 2, 3 // 4]
    @assert obs.owners == [[2, 4], [2, 4]]

    # The first due decision and accepted interval fit. The second due
    # decision at 3/4 must reject the entire private macro.
    set_empic1d_schedule!(st; species_dt = T[3/4, 1/2], event_budget = 2)
    before = electromagnetic_diagnostics(st)
    @assert before.pending_species_dt == (half, T(3 / 4))
    reject(() -> step!(st, half), "nominal decision/interval budget exhausted")
    @assert isequal(before, electromagnetic_diagnostics(st))
    set_empic1d_schedule!(st; event_budget = 64)
    step!(st, half)
    obs = electromagnetic_diagnostics(st)
    @assert obs.clock.source_time == 1 && obs.next_deadline == [5 // 4, 5 // 4]
    @assert obs.last_deadline == [1 // 2, 3 // 4] && obs.owners == [[3, 3], [3, 3]]
    @assert obs.pending_species_dt == (T(3 / 4), half)
    restored = streams(T)
    mktempdir() do dir
        path = save_checkpoint(joinpath(dir, "retimed.chk"), st)
        load_checkpoint!(restored, path)
    end
    @assert isequal(obs, electromagnetic_diagnostics(restored))
    for state in (st, restored)
        step!(state, T(3))
        for ps in state.species
            @assert ps.x[1] == T[1/2, 7/2] && ps.v[1] == T[1, -1]
        end
        @assert iszero(charge_conservation_residual(state, T(3)))
    end
    obs = electromagnetic_diagnostics(st)
    @assert isequal(obs, electromagnetic_diagnostics(restored))
    @assert obs.clock.source_time == obs.clock.elapsed == obs.clock.time == 4
    @assert obs.owners == [[2, 4], [2, 4]] && all(iszero, values(obs.work))
    events = [row for row in obs.last_ngp_macro.accepted if !isempty(row.crossings)]
    @assert [row.source_after for row in events] == [2, 3, 4]
    @assert all(row -> length(row.crossings) == 4, events)
    @assert obs.next_deadline == [17 // 4, 17 // 4]
    println((; T, case = :retimed, obs.clock, obs.owners, obs.next_deadline))
end

function sampled(::Type{T}) where {T}
    tick = T(1 / 8)
    st = streams(T; quantum = tick)
    init!(st)
    step!(st, tick)
    obs = electromagnetic_diagnostics(st)
    @assert obs.next_deadline == [1 // 2, 1 // 2]
    @assert obs.nominal_sample == 2tick
    reject(() -> step!(st, tick / 2), "exact multiple of its quantum")
    @assert isequal(obs, electromagnetic_diagnostics(st))
    step!(st, 4tick)
    obs = electromagnetic_diagnostics(st)
    @assert obs.last_nominal_species_dt == obs.pending_species_dt == (2tick, 2tick)
    @assert obs.last_deadline == [1 // 2, 1 // 2] && obs.next_deadline == [3 // 4, 3 // 4]
    restored = streams(T; quantum = tick)
    mktempdir() do dir
        path = joinpath(dir, "sampled.run")
        archive_run(path, st; rng_seed = 0)
        load_archive!(restored, path)
    end
    @assert isequal(obs, electromagnetic_diagnostics(restored))
    println((; T, case = :sampled, obs.clock, obs.pending_species_dt, obs.next_deadline))
end

for T in (Float32, Float64)
    charged_pair(T)
    retimed(T)
    sampled(T)
end
end
