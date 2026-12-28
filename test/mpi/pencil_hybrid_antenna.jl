# Source histories and the actual stored drive on the ranks.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
include("../support/pencil_hybrid.jl")
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

function driven(antenna)
    local_ions = share(ions(), MPI.Comm_size(MPI.COMM_WORLD))
    model = divided(local_ions, IsothermalElectrons(0.3); antenna, nfloor = 0.05)
    return init!(model, model.owners)
end
advance!(model) = step!(model, model.owners, 1 / 16; NB = 3)

@testset "The opening permits every earlier antenna interval" begin
    h = 2floatmin()
    pulse = (times = (0, 1), gains = (0, 0))
    power = (times = (h, 2h), powers = (1 / h, 1 / h))
    reservoir = (energy = 0, polarity = 1)
    model = driven((; envelope = pulse, reservoir, reservoir_power = power))
    step!(model, model.owners, h)
    step!(model, model.owners, h)
    advance!(model)
    source = model._antenna
    saved = source.history[]
    @test saved.time_before == 2h
    @test antenna_work(model).last_reservoir_supply == 0
    # The large final addition hides both openings. Counting the interval
    # from h instead of 2h would assign the earlier unit pulse to it again.
    source.history[] = merge(saved, (time_before = h,))
    @test_throws "differs from the main clock" antenna_work(model)
    source.history[] = saved
    @test antenna_work(model).cumulative_reservoir_supply == 1
end

@testset "A prescribed antenna checks the saved curl against its work" begin
    pulse = (times = (0, 1), gains = (-1, -1 / 2))
    fresh() = driven((; envelope = pulse))
    # Keep both endpoint energies and the checksum intact. An extra
    # 2^20 on one local cell would need a much larger opening field.
    function wrong_curl(record)
        record.fields.antenna_curl[1][1] += 2.0^20
        return record
    end
    message = "distributed antenna opening energy disagrees"
    check_restart(fresh, advance!; refused = [message => wrong_curl])
    model = advance!(fresh())
    source = model._antenna
    h = source.history[]
    w = h.work
    # A coordinated change on every rank still satisfies the signed
    # difference of the two recorded energies and the cumulative identity.
    work = merge(w, (energy_before = w.energy_before + 1, total = w.total - 1))
    source.history[] = merge(h, (; work))
    @test_throws message antenna_work(model)
end

@testset "All ranks reject a credit off the magnetic energy grid" begin
    pulse = (times = (0, 1 / 16, 2 / 16, 3 / 16), gains = (1, 0, 0, 1))
    model = driven((; envelope = pulse, reservoir = (energy = 1 / 8, polarity = 1)))
    advance!(model)
    advance!(model)
    source = model._antenna
    h = source.history[]
    w = h.work
    work = merge(w, (previous = w.previous - 1 // 3, total = w.total - 1 // 3))
    source.history[] = merge(h, (; work))
    @test_throws "magnetic energy grid" antenna_work(model)
    source.history[] = h
    advance!(model)
    @test antenna_work(model).steps == 3
end

@testset "All ranks must agree on the reservoir before the next exchange" begin
    model = driven((; reservoir = (energy = 1 / 8, polarity = 1)))
    advance!(model)
    advance!(model)
    source = model._antenna
    h = source.history[]
    if RANK == 1
        # This rank credits an extra unit to both cumulative balances.
        # The last work and both nonnegative energy checks still pass.
        w = h.work
        work = merge(w, (previous = w.previous - 1, total = w.total - 1))
        source.history[] = merge(h, (; work))
    end
    state() = contents(
        EXT._pencil_hybrid_checkpoint_live_fields(model),
        EXT._pencil_hybrid_saved_clock(model),
        model.owners,
    )
    held = state()
    message = on_rank(1, "configuration differs between MPI ranks")
    @test_throws message antenna_work(model)
    @test_throws message advance!(model)
    @test isempty(differences(state(), held))
    source.history[] = h
    advance!(model)
    @test antenna_work(model).steps == 3
end
