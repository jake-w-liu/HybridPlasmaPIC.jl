include("setup.jl")
function speed(n)
    st, ps = model(Float64; n)
    for i = 1:10
        step!(st, ps, 1 / 512)
    end
    function batch()
        for j = 1:24
            step!(st, ps, ifelse(isodd(j), 1 / 512, 1 / 1024))
        end
        nothing
    end
    batch()
    GC.gc()
    times = Float64[]
    alloc = Int[]
    for t = 1:11
        m = @timed batch()
        push!(times, m.time * 1e6 / 24)
        push!(alloc, m.bytes ÷ 24)
    end
    println((;
        n,
        median_us = sort(times)[6],
        allocation = sort(alloc)[6],
        times,
        alloc,
        peak_rss = Int(Sys.maxrss()),
    ))
    flush(stdout)
end
function probe(target)
    st, ps = model(Float64)
    f = st.inner.fields
    g = st.grid
    cell = st.workspace.populations[1]
    function sub(A)
        st.workspace.populations[1] = typeof(cell)(
            (A, cell.velocity[2], cell.velocity[3]),
            cell.cell,
            cell.index,
            cell.offset,
            cell.cursor,
        )
    end
    if target === :public
        f.B = (copyto!(cell.velocity[1], f.B[1]), f.B[2], f.B[3])
    elseif target === :kfull
        sub(g.kfull[1])
    elseif target === :kvec
        sub(g.kvec[1])
    elseif target === :midx
        st.workspace.populations[1] =
            typeof(cell)(cell.velocity, cell.cell, cell.index, cell.offset, g.midx[1])
    elseif target === :rk4
        f.B = (copyto!(st.inner.k1[1], f.B[1]), f.B[2], f.B[3])
    elseif target === :inner
        st.inner.Ep = (f.B[1], st.inner.Ep[2], st.inner.Ep[3])
    elseif target === :public_grid
        f.B = (copyto!(g.kfull[1], f.B[1]), f.B[2], f.B[3])
    elseif target === :phase
        sub(st.phase_work[1])
    elseif target === :gather
        sub(st.inner.Ep[1])
    end
    measures() = deepcopy((;
        kfull = g.kfull,
        kvec = g.kvec,
        midx = g.midx,
        x = map(p -> p.x, ps),
        v = map(p -> p.v, ps),
        rng = st.rng,
        B = f.B,
        phase = st.phase,
        time = st.source_time,
    ))
    prior = measures()
    err = try
        step!(st, ps, 1 / 64)
        nothing
    catch e
        sprint(showerror, e)
    end
    post = measures()
    changed = [k for k in keys(post) if !isequal(post[k], prior[k])]
    println((;
        target,
        err,
        changed,
        Bx = f.B[1],
        nphase = length(st.phase_work[1]),
        ngather = length(st.inner.Ep[1]),
    ))
    flush(stdout)
end
for target in (:public, :kfull, :kvec, :midx, :rk4, :inner, :phase, :gather)
    probe(target)
end
for n in (4, 256, 4096)
    speed(n)
end
