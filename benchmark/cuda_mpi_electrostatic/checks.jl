# Only the explicit qualification observations are assembled on rank zero.
# Each comparison uses a per-component absolute or relative roundoff budget.
error_limit(::Type{Float64}) = 4096eps(Float64)
gauss_limit(::Type{Float64}) = 1024eps(Float64)
error_limit(::Type{Float32}) = 64eps(Float32)
gauss_limit(::Type{Float32}) = 64eps(Float32)

function check_value(T, x, y)
    err = abs(x - y) / max(1.0, abs(y))
    @assert err <= error_limit(T) (x, y, err)
    return err
end

function check_values(T, xs, ys)
    @assert length(xs) == length(ys)
    return maximum(check_value(T, x, y) for (x, y) in zip(xs, ys))
end

function check_physics(T, actual, expected)
    err = max(
        check_values(T, actual.mesh.rho, expected.mesh.rho),
        check_values(T, actual.mesh.Ex, expected.mesh.Ex),
    )
    @assert length(actual.rows) == length(expected.rows)
    for (a, b) in zip(actual.rows, sort(expected.rows; by = p -> p.id))
        @assert (a.id, a.s, a.tag, a.w) === (b.id, b.s, b.tag, b.w)
        err = max(err, check_value(T, a.x, b.x), check_values(T, a.v, b.v))
    end
    return err
end

function check_source(case, snapshot, diag, ref, step)
    T = case.T
    if case.source == :bare
        return
    elseif case.source == :velocity_bath
        bath = diag.velocity_bath
        @assert isequal(bath, snapshot.phase.bath) && iszero(bath.epoch)
        check_values(T, (bath.last_work, bath.last_momentum...), ref.last_transfer)
        check_values(T, (bath.total_work, bath.total_momentum...), ref.total)
        return
    end
    src = getproperty(diag, case.source)
    phase = getproperty(snapshot.phase, case.source)
    cfg = case.source == :pair_supply ? PAIRS : PHOTO
    @assert src.initial_max_id == phase.initial_max_id == ref.origin
    @assert src.born == phase.born == ref.born
    @assert src.last_born == phase.last_born == ref.latest
    @assert src.remaining == cfg.capacity - ref.born
    @assert phase.last_opening == max(0, step - 1) * DT
    for (delta, n) in ((src.last_transfer, ref.latest), (src.total_transfer, ref.born))
        number = n * cfg.weight
        if case.source == :pair_supply
            mass = number * sum(MASSES)
            @assert delta.weight_per_species == number
            @assert delta.momentum == mass .* PAIRS.velocity
            @assert delta.kinetic_energy == mass * sum(abs2, PAIRS.velocity) / 2
        else
            @assert delta.neutral_number_removed == delta.photons_absorbed == number
            @assert delta.neutral_mass_removed == number * sum(MASSES)
            @assert delta.photon_energy_absorbed == number * PHOTO.photon_energy
            @assert delta.binding_energy == number * PHOTO.binding_energy
            @assert delta.kinetic_energy == number * (PHOTO.photon_energy - PHOTO.binding_energy)
            @assert iszero(delta.recoil_energy_rounding)
            @assert all(iszero, delta.recoil_momentum_rounding)
        end
    end
end

function check_snapshot(case, records, step, layout; moved = false)
    T = case.T
    ref = reference(case, step)
    ranks = length(records)
    @assert length(layout) == ranks
    @assert allunique([s.device_uuid for (s, _) in records])
    counts = [count(p -> p.s == i, ref.rows) for i = 1:2]
    energy = sum(p -> MASSES[p.s] * p.w * sum(abs2, p.v), ref.rows) / 2
    phase = first(records)[1].phase
    winding = get(first(records)[1], :winding, nothing)
    rows = Marker[]
    rho, Ex = Float64[], Float64[]
    optical = Tuple{Float64,UInt64}[]
    migrants = 0
    if moved
        previous = reference(case, step - 1)
        from = Dict(p.id => owner(p, layout) for p in previous.rows)
        to = Dict(p.id => owner(p, layout) for p in ref.rows)
    end
    for (i, (s, d)) in enumerate(records)
        rank = i - 1
        owned = (i == 1 ? 1 : layout[i-1] + 1, layout[i])
        width = owned[2] - owned[1] + 1
        @assert d.layout == layout
        @assert d.rank == s.rank == rank
        @assert d.owned == s.owned == owned
        @assert s.schema == case.schema && s.configuration.ranks == ranks
        @assert s.phase == phase && phase.initialized
        @assert s.phase.time isa T && s.phase.last_dt isa T
        @assert s.fields.Ex isa Vector{T} && s.fields.rho isa Vector{T}
        @assert phase.time == d.time == step * DT
        @assert phase.step == d.step == step
        @assert phase.last_dt == (step == 0 ? 0.0 : DT)
        @assert length(s.fields.Ex) == length(s.fields.rho) == width
        append!(rho, s.fields.rho)
        append!(Ex, s.fields.Ex)
        @assert length(s.species) == 2
        for (j, ps) in enumerate(s.species)
            @assert all(a -> a isa Vector{T}, (ps.x..., ps.v..., ps.weight))
            @assert (ps.q, ps.m) == (CHARGES[j], MASSES[j])
            for k in eachindex(ps.id)
                v = map(a -> a[k], ps.v)
                row = Marker(j, ps.id[k], ps.tag[k], only(ps.x)[k], v, ps.weight[k])
                @assert owner(row, layout) == rank
                push!(rows, row)
            end
        end
        if case.source == :photoionization
            @assert issorted(s.optical_stock)
            for (depth, id) in s.optical_stock
                @assert mod(id - 1, ranks) == rank
                check_value(Float64, depth, optical_depth(id))
            end
            append!(optical, s.optical_stock)
        end
        @assert d.global_counts == counts
        check_value(T, d.projected_mean_charge, sum(ref.mesh.rho) / CELLS)
        check_value(T, d.electric_mean, 0.0)
        check_value(T, d.kinetic_energy, energy)
        check_value(T, d.electric_energy, DX * sum(abs2, ref.mesh.Ex) / 2)
        @assert 0 <= d.projected_gauss_error <= gauss_limit(T)
        if case.migration == :arbitrary
            @assert s.winding == winding == (d.last_winding_charge, d.last_mean_current_impulse)
            check_values(T, winding, ref.winding)
        end
        sent = moved ? count(id -> from[id] == rank != to[id], keys(from)) : 0
        received = moved ? count(id -> from[id] != rank == to[id], keys(from)) : 0
        @assert s.transfer == (sent, received)
        @assert (d.last_local_migrants_sent, d.last_local_migrants_received) == s.transfer
        payload = T === Float64 ? 56 : 32
        @assert d.last_local_particle_payload_bytes == (payload * sent, payload * received)
        download = (payload + (case.migration == :arbitrary ? 8 : 0)) * sent
        @assert d.last_local_particle_host_staging ==
                (; download, exchange = payload * sent, upload = payload * received)
        migrants += sent
        check_source(case, s, d, ref, step)
    end
    if step == 1 && moved
        @assert migrants >= 2ranks
    end
    if case.source == :photoionization
        sort!(optical; by = last)
        @assert last.(optical) == 1:PHOTO.capacity
    end
    sort!(rows; by = p -> p.id)
    state = (; rows, mesh = (; rho, Ex), phase, winding, optical)
    err = check_physics(T, state, ref)
    staging = [d.last_local_particle_host_staging for (_, d) in records]
    println((; step, layout, markers = length(rows), migrants, staging, max_scaled_error = err))
    return state
end

function planned_layout(case, rows, ranks)
    width = case.shape isa CIC ? 1 : 2
    cuts = [0]
    for i = 1:(ranks-1)
        j = findfirst(1:CELLS) do k
            ranks * count(p -> cell(p) <= k, rows) >= i * length(rows)
        end
        push!(cuts, clamp(j, last(cuts) + width, CELLS - (ranks - i) * width))
    end
    return (cuts[2:end]..., CELLS)
end

function check_rebalance(T, receipts, rows, old, layout)
    ranks = length(old)
    changed = old != layout
    load(cuts, rank) = count(p -> owner(p, cuts) == rank, rows)
    peak(cuts) = maximum(rank -> load(cuts, rank), 0:(ranks-1))
    @assert changed == (peak(layout) < peak(old))
    for (i, r) in enumerate(receipts)
        rank = i - 1
        @assert r.changed == changed && r.total_markers == length(rows)
        @assert r.previous_layout == old && r.layout == layout
        @assert r.previous_max_load == peak(old) && r.max_load == peak(layout)
        cells(cuts) = ((i == 1 ? 0 : cuts[i-1])+1):cuts[i]
        size_before = length(cells(old))
        download = 8size_before
        exchange = rank == 0 ? 0 : download
        upload = 0
        if changed
            ncells = length(setdiff(cells(old), cells(layout)))
            np = count(p -> owner(p, old) == rank != owner(p, layout), rows)
            cell_bytes, row_bytes, packet = T === Float64 ? (16, 52, 56) : (8, 32, 32)
            download += cell_bytes * size_before + row_bytes * load(old, rank)
            exchange += cell_bytes * ncells + packet * np
            upload = cell_bytes * length(cells(layout)) + row_bytes * load(layout, rank) + 8ranks
        end
        @assert r.local_host_staging == (; download, exchange, upload)
        @assert r.local_host_staged_bytes == download + exchange + upload
    end
    println((; changed, staged_bytes = [r.local_host_staging for r in receipts]))
end
