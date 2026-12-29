include("base.jl")
function bench(f, grid, opening, nstep)
    GC.gc(true)
    t = @timed f(grid, opening, 0.5, nstep)
    return t.value,
    (; ms = t.time * 1e3, bytes = t.bytes, gc = t.gctime * 1e3, compile = t.compile_time * 1e3)
end
function paired(name, g, y)
    a = Old._continuous_motion
    b = Candidate._continuous_motion
    # Reuse exact opening snapshots for the three plasma planes. The line
    # and box controls use the independent physical-space seed.
    first = bench(a, g, y, 128)
    second = bench(b, g, y, 128)
    @assert isequal(first[1], second[1])
    ratios = Float64[]
    table = NamedTuple[]
    for (j, nstep) in enumerate((1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 2048, 4096))
        if isodd(j)
            x, old = bench(a, g, y, nstep)
            z, candidate = bench(b, g, y, nstep)
        else
            z, candidate = bench(b, g, y, nstep)
            x, old = bench(a, g, y, nstep)
        end
        @assert isequal(x, z)
        if startswith(name, "plane") && nstep == 4096
            for h in exp2.(-4.0:-1.0:-8.0)
                endpoint = deserialize(joinpath(folder, "$(name)-$(h).bin")).endpoint
                err = Seeds.rms((; L = g.L), endpoint, z)
                @assert abs(err - Seeds.sweeps[(name, "step", h)]) < 1e-13
            end
        end
        if nstep == 1024
            push!(ratios, candidate.ms / old.ms)
        end
        push!(
            table,
            (;
                name,
                j,
                nstep,
                old_ms = old.ms,
                new_ms = candidate.ms,
                old_bytes = old.bytes,
                new_bytes = candidate.bytes,
                old_gc = old.gc,
                new_gc = candidate.gc,
                old_compile = old.compile,
                new_compile = candidate.compile,
            ),
        )
    end
    println((;
        name,
        fac = prod(g.n) * length(g.n) / sum(g.n),
        median_ratio = median(ratios),
        full_old = table[end].old_ms,
        full_new = table[end].new_ms,
        delta_bytes = table[end].new_bytes - table[end].old_bytes,
        peak = Sys.maxrss(),
    ))
    flush(stdout)
    table
end
function main()
    println((; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
    winding()
    stress()
    open(joinpath(folder, "reference_tensor.tsv"), "w") do io
        for name in (
            "plane_cic",
            "plane_tsc",
            "plane_pcs",
            "box_pcs",
            "line_cic",
            "line_tsc",
            "line_pcs",
            "line_ngp",
        )
            g, y = problem(name)
            table = paired(name, g, y)
            name == "plane_cic" && println(io, join(keys(first(table)), '	'))
            for r in table
                println(io, join(values(r), '	'))
            end
            flush(io)
        end
    end
end
@time main()
