# mpiexec -n 4 julia --threads=1 --project=. benchmark/material_yee_pulses.jl
#
# Two neutral pulses cross all slabs, reflect from the right wall, pass
# through each other and are captured on the left. The field, wall work,
# impulse, charge, per-marker trajectory and event times are known exactly.
module MaterialYeePulses

using HybridPlasmaPIC
import MPI

const H = HybridPlasmaPIC
const DT = 1 / 8
const WIDTH = 3 / 4
const SPEED = 3 / 4
const LIGHT = 5 / 4
const CROSSING = 8 # WIDTH / (DT * SPEED)
const GAMMA = 5 // 4 # SPEED / LIGHT = 3/5
const MOMENTUM = GAMMA * (3 // 4)
const ENERGY = (GAMMA - 1) * (5 // 4)^2

identity_of(n, wave, i, s) = UInt64(2 * ((wave - 1) * n + i - 1) + s)

function build(n, comm)
    grid = YeeGrid((4, 2), (WIDTH, 1.0))
    species = [ParticleSet{2,Float64}(0; q, m = 1.0) for q in (-1, 1)]
    births = [
        (
            step = 1 + CROSSING * (wave - 1),
            population = s,
            axis = 1,
            side = -1,
            position = (0.0, (i - 0.5) / n),
            velocity = (SPEED, 0.0, 0.0),
            weight = 1 / n,
            id = identity_of(n, wave, i, s),
            tag = UInt32(wave),
        ) for wave = 1:2 for i = 1:n for s = 1:2
    ]
    laws = ((:capture, :specular), (:specular, :specular))
    serial = MaterialYeePIC(
        grid,
        species;
        dt = DT,
        c = LIGHT,
        relativistic = true,
        wall_laws = laws,
        births,
    )
    return distributed_material_yee_pic(serial; comm)
end

function inspect(model, n, k, comm)
    state = material_yee_snapshot(model)
    diag = material_yee_diagnostics(model)
    H._mpi_collective_stage(comm, "Material pulses", "ballistic solution") do
        @assert state.step == k && state.time == k * DT
        @assert all(iszero, state.charge) && all(iszero, state.surface)
        @assert all(a -> all(iszero, a), (state.fields.E..., state.fields.B..., state.current...))
        @assert iszero(diag.field_energy) && iszero(diag.work.particle_defect)
        @assert iszero(diag.work.field_defect) && iszero(diag.work.current_work)
        sent = min(2, cld(k, CROSSING))
        turned = min(2, k ÷ CROSSING)
        caught = max(0, k ÷ CROSSING - 1)
        @assert diag.issued == 2n * sent && diag.pending == 2n * (2 - sent)
        @assert diag.kinetic_energy == 2 * (sent - caught) * ENERGY
        left, right = diag.material[1]
        @assert left.energy == -diag.kinetic_energy && iszero(right.energy)
        @assert left.momentum == (-2 * (sent + caught) * MOMENTUM, 0, 0)
        @assert right.momentum == (4 * turned * MOMENTUM, 0, 0)
        @assert iszero(left.charge) && iszero(right.charge)
        for (s, ps) in enumerate(state.species)
            p = 0
            for wave = (caught+1):sent
                age = k - (wave - 1) * CROSSING
                drift = min(age, 2CROSSING - age) * DT * SPEED
                owner = min(state.ranks - 1, floor(Int, state.ranks * drift / WIDTH))
                owner == state.rank || continue
                for i = 1:n
                    p += 1
                    @assert ps.id[p] == identity_of(n, wave, i, s)
                    @assert ps.tag[p] == wave && ps.weight[p] == 1 / n
                    @assert ps.x[1][p] == drift && ps.x[2][p] == (i - 0.5) / n
                    @assert ps.v[1][p] == (age >= CROSSING ? -SPEED : SPEED)
                    @assert iszero(ps.v[2][p]) && iszero(ps.v[3][p])
                end
            end
            @assert p == nparticles(ps)
        end
        # Check the individual times and transfers in this four-step block.
        expected = Set{Tuple{UInt64,Symbol}}()
        for wave = 1:2, kind in (:birth, :return, :capture)
            offset = (wave - 1) * CROSSING
            step = offset + (kind == :birth ? 1 : kind == :return ? CROSSING : 2CROSSING)
            k - CROSSING ÷ 2 < step <= k || continue
            for i = 1:n, s = 1:2
                push!(expected, (identity_of(n, wave, i, s), kind))
            end
        end
        for event in diag.events
            key = (event.id, event.kind)
            @assert key in expected
            delete!(expected, key)
            birth, reflection = event.kind == :birth, event.kind == :return
            @assert event.step == (birth ? k - CROSSING ÷ 2 + 1 : k)
            @assert event.elapsed == (birth ? 0 : DT)
            @assert event.point[1] == (reflection ? WIDTH : 0)
            @assert event.momentum == ((reflection ? 2 : -1) * MOMENTUM / n, 0, 0)
            @assert event.energy == (reflection ? 0 : birth ? -1 : 1) * ENERGY / n
        end
        @assert isempty(expected)
    end
    return diag
end

function measure(comm, n, directory)
    model = build(n, comm)
    ranks = MPI.Comm_size(comm)
    peak = 0
    for k = (CROSSING÷2):(CROSSING÷2):(3CROSSING)
        MPI.Barrier(comm)
        cost = @timed step!(model; substeps = CROSSING ÷ 2)
        ms = MPI.Allreduce(1e3 * cost.time, max, comm)
        bytes = MPI.Allreduce(cost.bytes, max, comm)
        diag = inspect(model, n, k, comm)
        peak = max(peak, maximum(sum, diag.counts_by_rank))
        if k == CROSSING || k == 3CROSSING ÷ 2
            path = joinpath(directory, "pulse-$n-$k")
            other = build(n, comm)
            if k == CROSSING
                save_checkpoint(path, model)
                load_checkpoint!(other, path)
            else
                archive_run(path, model)
                load_archive!(other, path)
            end
            replay = inspect(other, n, k, comm)
            H._mpi_collective_stage(comm, "Material pulses", "restored events") do
                @assert isequal(diag, replay)
            end
            model = other
        end
        if MPI.Comm_rank(comm) == 0
            println((; ranks, n, k, ms, bytes, events = length(diag.events), peak))
            flush(stdout)
        end
    end
    @assert peak == 4n
    return nothing
end

ensure_mpi_initialized!()
comm = MPI.COMM_WORLD
MPI.Comm_size(comm) in (1, 2, 4) || error("Use one, two or four ranks")
root = MPI.Comm_rank(comm) == 0
directory = MPI.bcast(root ? mktempdir() : nothing, 0, comm)
try
    # Warm all six flight phases before timing the larger input.
    for n in (8, 1024)
        measure(comm, n, directory)
    end
finally
    root && rm(directory; recursive = true)
end

end
