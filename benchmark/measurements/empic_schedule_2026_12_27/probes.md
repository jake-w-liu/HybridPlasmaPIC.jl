# Supplementary reproductions

Run each block as its own Julia file. Use Julia 1.13.5 with
`--startup-file=no --threads=1` and select the indicated package with
`--project`. These probes read or write only local temporary files.

## Corrupting one number at a time

Use the first block once on `953278e9` and again on the candidate. Compare
[the original output](baseline-witness.txt) to the final eight lines
of [the corrected output](legacy-reader.txt). The checked-in tests also
exercise live diagnostics, a changed proposal, rollback, valid loads and
the first and last reported continuity entries.

```julia
using HybridPlasmaPIC, Serialization
const H=HybridPlasmaPIC
function makepair(Model,T,persistent)
    g=FourierGrid((4,), (T(4),))
    p=[ParticleSet{1,T}(4; q, m=1) for q in (-1,1)]
    for (i,ps) in enumerate(p)
        ps.weight .= one(T)
        ps.x[1] .= (0:3) .+ 0.25
    end
    opts = persistent ? (species_dt=T[1/8,3/16],event_budget=20) : (species_stride=[1,2],)
    s=Model(g,p;n_sub=2,opts...)
    fill!(s isa EMPIC ? s.E[2] : s.Ey,T(1/4))
    init_empic!(s,p)
    return s,p
end
function witness(Model,T,persistent)
    a,p=makepair(Model,T,persistent)
    step_empic!(a,p,1/4)
    f=tempname()
    save_checkpoint(f,a,p)
    w=deserialize(f)
    if persistent
        w.event_phase.report.continuity[1] = T(1/2)
    else
        w.last_species_dt[2] = T(3/16)
    end
    serialize(f,w)
    b,q=makepair(Model,T,persistent)
    try
        load_checkpoint!(b,q,f)
    catch ex
        println((Model,T,persistent,ex));return
    end
    if persistent
        println((Model,T,persistent,reported=electromagnetic_diagnostics(b,q).last_schedule_report.continuity,reference=electromagnetic_diagnostics(a,p).last_schedule_report.continuity))
    else
        step_empic!(a,p,1/4);step_empic!(b,q,1/4)
        println((Model,T,persistent,changed=maximum(abs,p[2].v[2]-q[2].v[2]),forged=q[2].v[2][1],ref=p[2].v[2][1]))
    end
end
for Model in (EMPIC,EMPIC1D), T in (Float64,Float32), persistent in (false,true)
    witness(Model,T,persistent)
end
```

## Comparing the count search with a direct loop

Run on the candidate. A direct sum gives the earliest possible clock for
each field count. Counts are small enough here that distinct divisors
produce distinct intervals. The [raw counts](history-probe.txt) give the
number of comparisons for both precisions.

```julia
using HybridPlasmaPIC, Random
const H=HybridPlasmaPIC
function history(T)
    rng = Xoshiro(0x52)
    good, stale, short = 0, 0, 0
    lo = exponent(floatmin(T)) + 12
    hi = exponent(floatmax(T)) - 5
    for m in 1:256, j in 1:4
        dt = ldexp(one(T) + rand(rng,T), rand(rng,lo:hi))
        fast = dt/m
        clock = foldl((t,_) -> t + fast, 1:m; init = zero(T))
        rows = [dt/k for k in 1:m if iszero(m%k)]
        @assert H._empic_dividing_history(rows,dt,fast,clock)
        good += 1
        @assert !H._empic_dividing_history(rows,dt,fast,prevfloat(clock))
        short += 1
        for k in 1:m
            iszero(m%k) && continue
            @assert !H._empic_dividing_history((dt/k,),dt,fast,clock)
            stale+=1
        end
    end
    println((;T,good,stale,short))
end
foreach(history,(Float32,Float64))
```

## Repeat on one logical CPU

On this Windows machine the main thread was restricted to logical CPU 3
for a second pair of processes. Invoke this wrapper with arguments
`benchmark/empic_schedule_audit.jl measure DIR2 DIR3` and two new
directories for each writer. The process runs all profiles twice with
identical options. The wrapper leaves other processes alone.

```julia
thread = ccall((:GetCurrentThread,"kernel32"), Ptr{Cvoid}, ())
mask = UInt(1) << 3
previous = ccall((:SetThreadAffinityMask,"kernel32"), UInt,(Ptr{Cvoid},UInt),thread,mask)
iszero(previous) && error("Could not select CPU 3")
println("CPU 3, previous mask ", previous)
file = popfirst!(ARGS)
extra = pop!(ARGS)
include(file)
println("Repeat")
measure_all(extra)
```

## Raw load follow-up

Use the before and after projects in separate processes, on the same
logical CPU. Pass the path to `benchmark/empic_schedule_audit.jl` and the
path to the original `EMPIC-dividing-two` file. This block reads just
the setup part of the driver so that it can reuse the same constructor.
Each measured load gets a newly constructed independent destination.
Comparisons of every stored leaf happen outside the timed operation.

```julia
thread = ccall((:GetCurrentThread,"kernel32"), Ptr{Cvoid}, ())
previous = ccall((:SetThreadAffinityMask,"kernel32"), UInt,(Ptr{Cvoid},UInt),thread,UInt(1)<<3)
iszero(previous) && error("Could not select CPU 3")
file, path = ARGS
source = first(split(read(file,String),"function measure_all("))
source = replace(source,"include(\"source_restart.jl\")"=>"include(joinpath(@__DIR__, \"source_restart.jl\"))")
Base.include_string(Main, source, file)
profile = (EMPIC, :dividing, :two)
expected = deserialize(path)
function load_once()
    task = build(profile)
    t = @timed load_checkpoint!(task..., path)
    same(expected, H._checkpoint_state(task...)) || error("Saved state changed")
    return stamp(t)
end
println((;cpu=3, julia=VERSION, input=bytes2hex(open(sha256,path))))
for _ in 1:3
    load_once()
end
GC.gc()
samples = [load_once() for _ in 1:21]
println(samples)
println((;median_ms=sort(getproperty.(samples,:ms))[11],median_bytes=sort(getproperty.(samples,:bytes))[11]))
```
