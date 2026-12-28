using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads()
include(joinpath(pwd(), "test/models/support/heated_annulus.jl"))
let src = read(joinpath(pwd(), "test/models/toroidal_annulus_ion_rf.jl"), String)
    include_string(
        @__MODULE__,
        "const STEP, SITE" * split(split(src, "const STEP, SITE")[2], "@testset")[1],
    )
end
function two_pairs()
    mesh = ring()
    p = ParticleSet{3,Float64}(4; q = 3, m = 5)
    entering = pair()
    for d = 1:3
        p.x[d][1:2] .= entering.x[d]
        p.v[d][1:2] .= entering.v[d]
        p.x[d][3:4] .= mesh.op.coordinates[d][(2, 2, 1)[d]]
        p.v[d][3:4] .= 0
    end
    p.weight[1:2] .= entering.weight
    p.weight[3:4] .= 1 / 128
    p.id .= 101:104
    edge = ntuple(d -> p.x[d][4] + (d == 1 ? mesh.dx[d] / 2 : 0), 3)
    reach = mesh.dx[1] / 1024
    chord = to_cartesian(mesh, edge .+ (reach, 0, 0)) .- to_cartesian(mesh, edge)
    speed = 1 / 4
    p.x[1][4] = edge[1] - 1.5 * STEP * speed * reach / hypot(chord...)
    for d = 1:3
        p.v[d][4] = speed * chord[d] / hypot(chord...)
    end
    return annulus(; others = [p], ion_rf_heating = source())
end
function trigger()
    run = two_pairs()
    for k = 1:2
        step!(run..., STEP)
        @show k report(run).pending_energy[2, 2, :] report(run).last_work.ideal
    end
    saved = H._checkpoint_state(run...)
    p = saved.ion_rf_phase
    @assert p.opening_pending[2, 2, :] == [0, RATE * STEP, RATE * STEP]
    @assert p.pending[2, 2, :] == [RATE * (LIMIT - STEP), RATE * LIMIT, RATE * LIMIT]
    for grid in (p.opening_pending, p.pending)
        grid[2, 2, 1] += RATE * Q(STEP) / 2
        grid[2, 2, 2] -= RATE * Q(STEP) / 2
    end
    @show p.opening_pending[2, 2, :]
    mktempdir() do path
        file = joinpath(path, "changed.chk")
        serialize(file, saved)
        restored = two_pairs()
        try
            load_checkpoint!(restored..., file)
        catch e
            @show e
            @assert occursin("pending", sprint(showerror, e))
            return
        end
        step!(run..., STEP)
        step!(restored..., STEP)
        @show report(run).last_work.ideal report(restored).last_work.ideal toroidal_annulus_diagnostics(
            restored...,
        ).accounting_defect
    end
end
trigger()
