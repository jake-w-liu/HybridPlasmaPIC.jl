include("suite.jl")
include("history.jl")
@testset "Old incompatible histories refuse replay" begin
    files = readdir(joinpath(ARGS[2], "hist"); join = true)
    append!(files, readdir(joinpath(ARGS[2], "incidenthist"); join = true))
    @test length(files) == 15
    for file in files
        saved = deserialize(file)
        cfg = saved.configuration
        ps = only(saved.species)
        p = ParticleSet{1,Float64}(0; q = ps.q, m = ps.m)
        devp = ParticleSet{1,Float64}(
            map(device, p.x),
            map(device, p.v),
            device(p.weight),
            device(p.id),
            device(p.tag),
            p.q,
            p.m,
        )
        target = cuda_yee_pec_em_stepper(
            cfg.n,
            cfg.L,
            devp;
            c = cfg.c,
            dt = cfg.dt,
            left_electric = cfg.left_electric,
            implicit = get(cfg, :implicit, nothing),
            relativistic = haskey(cfg, :relativistic_mover),
        )
        before = cuda_yee_em_host_snapshot(target)
        @test_throws ArgumentError load_checkpoint!(target, file; resize = true)
        @test isequal(cuda_yee_em_host_snapshot(target), before)
    end
end
