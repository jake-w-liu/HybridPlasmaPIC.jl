include("angle_setup.jl")
function isotropic(T, cross)
    st = step!(init!(model(T, cross)))
    s = snap(st)
    D = cuda_electrostatic_host_diagnostics(st)
    @test iszero(D.integrated_grid_charge) && iszero(D.electric_energy)
    @test D.coulomb_source.pair_events == (cross ? 0 : M)
    @test D.coulomb_source.triplets == 0
    if cross
        @test D.coulomb_source.cross.pair_events == M
    end
    @test D.bath_source.last_work == -(cross ? 9 / 16 : 3 / 4) * M
    @test D.bath_source.last_momentum == (0.0, 0.0, 0.0)
    @test abs(D.coulomb_source.last_exact_work) < 64eps(T) * M
    @test maximum(abs, D.coulomb_source.last_exact_momentum) < 64eps(T) * M
    # Before cooling, 2/(2^3) or 1/(1.5^3) leaves a positive
    # mean cosine of at least 1-2v by the tangent formula. After
    # cooling, 2 or 1/(.75^3) gives isotropy and E(cosine)=0.
    q = cross ? 1 / 1.5^3 : 2 / 2^3
    @test 1 - 2q > 10 / sqrt(3M)
    velocity = map(v -> 2 .* Float64.(cross ? v : v[1:2:end]), s.species[1].v)
    @test maximum(abs.(sum(x -> x .^ 2, velocity) .- 1)) < 32eps(T)
    for (d, z) in enumerate(velocity)
        @test abs(sum(z) / M) < 5 / sqrt(3M)
        @test abs(sum(abs2, z) / M - 1 / 3) < 5sqrt(4 / (45M))
        w = cross ? s.species[2].v[d] : s.species[1].v[d][2:2:end]
        @test maximum(abs.(z .+ (cross ? 4 : 2) .* Float64.(w))) < 32eps(T)
    end
    @show T cross sum(velocity[3]) / M sum(abs2, velocity[3]) / M
    raw, arc, now, after = paths(T, cross)
    save_checkpoint(raw, st)
    archive_run(arc, st; rng_seed = 73)
    serialize(now, s)
    serialize(after, snap(step!(st)))
    flush(stdout)
end
@testset "Cold drag switches the angular regime" for (T, cross) in
                                                     ((Float64, true), (Float32, false))
    isotropic(T, cross)
end
