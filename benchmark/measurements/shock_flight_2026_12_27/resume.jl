# Call with "save DIRECTORY" then "resume DIRECTORY" in a new process.
using HybridPlasmaPIC, Random
function run(mode, directory, T)
    sh = PerpShock(5, one(T); Te = 0, η = 0, τ = 0, B0 = 0)
    ps = ParticleSet{1,T}(1)
    ps.x[1][1], ps.v[1][1] = prevfloat(one(T)), 3eps(T) / 4
    init_shock!(sh, ps)
    bath(seed) =
        LeroyBoundary(Xoshiro(seed); V1 = 1, vthi = 0, V2 = 1, vth2 = 0, B_down = 0, p_up = 1)
    options = (; dt = one(T), NB = 2, reinjection = :remaining_drift)
    raw, archive = joinpath(directory, "raw-$T"), joinpath(directory, "archive-$T")
    if mode == "save"
        bc = bath(5)
        save_checkpoint(raw, sh, ps, bc; options...)
        archive_run(archive, sh, ps, bc; options..., rng_seed = 5)
    elseif mode == "resume"
        expected = Xoshiro(5)
        rand(expected, T)
        randn(expected, T)
        randn(expected, T)
        for (restore!, file) in ((load_checkpoint!, raw), (load_archive!, archive))
            bc = bath(12)
            restored = ParticleSet{1,T}(0)
            restore!(sh, restored, bc, file; options...)
            @assert bc.rng == Xoshiro(5)
            step_leroy_shock!(sh, restored, one(T); bc, reinjection = :remaining_drift)
            @assert only(restored.x[1]) == T(2 // 3) && only(restored.v[1]) == -1
            @assert bc.rng == expected
        end
    else
        throw(ArgumentError("pass save or resume followed by a directory"))
    end
    println((; VERSION, T, mode))
end
for T in (Float32, Float64)
    run(ARGS[1], mkpath(ARGS[2]), T)
end
