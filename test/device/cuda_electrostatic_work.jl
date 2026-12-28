using HybridPlasmaPIC, Test, Serialization
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)

resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

# Two equal clouds at nodes zero and two produce only null modes.
# The cloud at one produces (-w/π, 0, w/π, 0). Choose w and dt so
# the first kick almost reverses both momenta and both drifts land
# on node one. The closing kick there vanishes. One further step
# exchanges the outer positions and undoes the work.
function reversal(v, w, dt, weight)
    c = 2.0^30
    function build()
        p = ParticleSet{1,Float64}(3; q = 1, m = 1)
        p.x[1] .= (0, 2, 1)
        p.v[1] .= (v, -v, 0)
        p.weight .= (weight, weight, w)
        ps = ParticleSet{1,Float64}(
            map(resident, p.x),
            map(resident, p.v),
            resident(p.weight),
            resident(p.id),
            resident(p.tag),
            p.q,
            p.m,
        )
        return init!(cuda_electrostatic_stepper((4,), (4.0,), ps; dt, relativistic_c = c))
    end
    snap = cuda_electrostatic_host_snapshot
    st = build()
    opening = snap(st)
    closing = snap(step!(st))
    @test only(closing.species).x[1] == ones(3)
    @test iszero(closing.fields.Ex[2])
    @test first(only(closing.proper)[1]) < -v
    expected = setprecision(256) do
        energy(u) = BigFloat(c)^2 * (sqrt(1 + (BigFloat(u) / c)^2) - 1)
        initial, final = only(opening.proper)[1], only(closing.proper)[1]
        Float64(
            sum(
                i -> only(closing.species).weight[i] * (energy(final[i]) - energy(initial[i])),
                1:3,
            ),
        )
    end
    # With c = 2^30 the scaled shells round to one. Allow one eps
    # per rounded sum, ratio or product in each equal contribution.
    @test closing.receipt.kick_work ≈ expected rtol = 16eps(Float64)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 0)
        final = snap(step!(st))
        @test only(final.species).x[1] == [2.0, 0.0, 1.0]
        @test final.proper == opening.proper
        @test final.receipt.kick_work ≈ -expected rtol = 16eps(Float64)
        for (read!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            target = build()
            @test isequal(snap(read!(target, path)), closing)
            @test isequal(snap(step!(target)), final)
        end
        receipt = merge(closing.receipt, (; kick_work = nextfloat(closing.receipt.kick_work)))
        serialize(raw, merge(closing, (; receipt)))
        @test_throws ArgumentError load_checkpoint!(st, raw)
        @test isequal(snap(st), final)
    end
end

@testset "Proper electric kick work near reversal" begin
    for (v, w, dt) in (
            (1.125, 5.301437602932778, 2.6666666666666656),
            (1.25, 6.544984694978739, 2.399999999999999),
            (1.5, 9.424777960769383, 1.9999999999999993),
            (1.625, 11.061024134514067, 1.8461538461538456),
            (1.75, 12.828170002158325, 1.714285714285714),
        ),
        weight in (1.0, 2.0^52)

        reversal(v, w, dt, weight)
    end
end
