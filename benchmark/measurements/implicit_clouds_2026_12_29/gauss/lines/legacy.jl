using HybridPlasmaPIC, Test, MPI, PencilFFTs, PencilArrays, Serialization
include(joinpath(pwd(), "test", "support", "pencil_fields.jl"))
const COMM = MPI.COMM_WORLD
const FOLDER = ENV["PENCIL_COMPARE"]
const READ = !isempty(ARGS)
function fields(st)
    f = st.fields
    (
        map(parent, (f.E..., f.B..., f.J..., f.Jraw..., f.rho_n, f.rho_np1))...,
        st.time[],
        st.step[],
        st.last_dt[],
        Tuple(getfield(st.last_report, i) for i = 1:fieldcount(typeof(st.last_report))),
    )
end
function testlegacy()
    n = (5, 5, 5)
    g = distributed_fourier_grid(n, Float64.(n); process_grid = (2, 1))
    for (index, shape) in enumerate((CIC(), TSC(), PCS())),
        forcing in (false, true),
        turns in (false, true)

        schema = 4(index - 1) + 2forcing + turns + 1
        dir = joinpath(FOLDER, "schema$schema")
        cached = joinpath(dir, "after-$RANK.bin")
        ps = ParticleSet{3,Float64}[]
        st = distributed_implicit_empic(
            g,
            ps;
            shape,
            component_forcing = forcing,
            reduce_turns = turns,
            c = 2,
            nonlinear_rtol = 0,
            nonlinear_atol = 1e-10,
        )
        if READ
            @test st.n_sub == 1
            load_mpi_checkpoint!(st, dir)
            @test st.time[] == 0.125 && st.step[] == 1
            step!(st, ps, 0.25)
            @test isequal(fields(st), deserialize(cached))
        else
            fill_cells!(cell -> cospi(2cell[2] / 5), st.fields.E[3])
            init!(st, ps)
            step!(st, ps, 0.125)
            manifest = save_mpi_checkpoint(dir, st)
            record = deserialize(IOBuffer(deserialize(manifest).payload))
            @test record.schema == schema && !haskey(record.configuration, :n_sub)
            step!(st, ps, 0.25)
            serialize(cached, fields(st))
        end
        RANK == 0 && println((; schema, READ))
        flush(stdout)
        MPI.Barrier(COMM)
    end
end
@testset "legacy" testlegacy()
