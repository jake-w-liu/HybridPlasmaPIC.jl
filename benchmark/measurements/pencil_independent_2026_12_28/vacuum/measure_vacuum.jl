function measure_vacuum(grid, c, h)
    st = distributed_implicit_empic(grid, ParticleSet{3,Float64}[]; c)
    st.work.h = h
    invop = HybridPlasmaPIC._implicit_pic_right_preconditioner(st)
    n = length(parent(st.fields.rho_n))
    input = zeros(6n)
    out = similar(input)
    for i = 1:n
        input[n+i] = cospi(2mod(i - 1, 3) / 3)
        input[4n+i] = sinpi(2mod(i - 1, 3) / 3)
    end
    mul!(out, invop, input)
    MPI.Barrier(MPI.COMM_WORLD)
    times = Float64[]
    sizes = Int[]
    for _ = 1:11
        timed = @timed mul!(out, invop, input)
        push!(times, MPI.Allreduce(timed.time, max, MPI.COMM_WORLD))
        push!(sizes, MPI.Allreduce(timed.bytes, max, MPI.COMM_WORLD))
        @test all(isfinite, out)
    end
    if rank == 0
        println((;
            c,
            h,
            bytes = sort(sizes)[6],
            seconds = sort(times)[6],
            peak = Int(Sys.maxrss()),
        ))
        flush(stdout)
    end
end
let g = distributed_fourier_grid((3, 5, 5), (3.0, 5.0, 5.0); process_grid = (ranks, 1))
    for (c, h) in ((1.0, 1.0), (2.0^57, 2.0^(-114)), (2.0^-990, 2.0^(-100)))
        measure_vacuum(g, c, h)
    end
end
MPI.Barrier(MPI.COMM_WORLD)
