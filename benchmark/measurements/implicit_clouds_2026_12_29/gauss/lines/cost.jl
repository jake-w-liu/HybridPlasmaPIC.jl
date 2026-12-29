function cost(n)
    g = distributed_fourier_grid((n, n, n), (1.0, 2.0, 3.0); process_grid = (2, 1))
    ps = ParticleSet{3,Float64}[]
    s = distributed_implicit_empic(g, ps)
    init!(s, ps)
    for f in (s.fields.E..., s.fields.B...)
        fill_cells!(cell -> sin(sum(cell)) + cos(2cell[1] + cell[2] - cell[3]), f)
    end
    run() = EXT._implicit_divergences!(s, s.fields, 0.5)
    for i = 1:3
        run()
    end
    for i = 1:7
        MPI.Barrier(COMM)
        stats = @timed for repeat = 1:12
            run()
        end
        ms = MPI.Allreduce(stats.time * 1e3 / 12, max, COMM)
        bytes = MPI.Allreduce(stats.bytes / 12, max, COMM)
        p((; n, i, ms, bytes, peak = Sys.maxrss()))
    end
end
for n in (9, 25)
    cost(n)
end
