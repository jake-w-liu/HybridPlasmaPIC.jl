using HybridPlasmaPIC, Test
include(joinpath(pwd(), "test/support/TestSupport.jl"))
using Main.TestSupport
include(joinpath(pwd(), "test/support/pencil_fields.jl"))
include(joinpath(pwd(), "test/support/pencil_particles.jl"))
include(joinpath(pwd(), "test/support/pencil_hybrid.jl"))
const PULSE = (times = (0, 1 / 32, 1), gains = (1, -1 / 2, 2))
const SCHEDULE = (times = (0, 5 / 64, 1 / 8), powers = (0, 1, 1 / 2))
const ANTENNA =
    (; envelope = PULSE, reservoir = (energy = 1 / 8, polarity = -1), reservoir_power = SCHEDULE)
function fresh()
    grid = pencils(; comm = MPI.COMM_SELF, process_grid = (1, 1))
    m = divided(ions(), TransportElectrons(7 / 5); grid, nfloor = 0.05, η = 0.02, antenna = ANTENNA)
    init!(m, m.owners)
end
advance!(m, t = 1 / 16) = step!(m, m.owners, t; NB = 3)
@testset "Serial MPI antenna" begin
    m = fresh()
    d = m._antenna
    expected = advance!(fresh())
    in_directory() do dir
        file = save_mpi_checkpoint(dir, m)
        old = read(file)
        for (a, msg) in (
            (d.envelope.prefix, "exposure prefix changed"),
            (d.supply_power.prefix, "exposure prefix changed"),
            (d.configuration.envelope.gains, "envelope differs from its knots"),
            (d.configuration.reservoir_power.powers, "supply differs from its schedule"),
        )
            value = a[2]
            a[2] = value + 1
            @test_throws msg advance!(m)
            @test_throws msg advance!(m, 0)
            @test_throws msg antenna_work(m)
            @test_throws msg save_mpi_checkpoint(dir, m)
            @test_throws msg load_mpi_checkpoint!(m, dir)
            @test read(file) == old
            a[2] = value
        end
        advance!(m)
        @test isempty(differences(saved_state(m), saved_state(expected)))
        save_mpi_checkpoint(dir, m)
        other = fresh()
        load_mpi_checkpoint!(other, dir)
        @test isempty(differences(saved_state(other), saved_state(m)))
        advance!(m)
        advance!(other)
        @test isempty(differences(saved_state(other), saved_state(m)))
    end
end
