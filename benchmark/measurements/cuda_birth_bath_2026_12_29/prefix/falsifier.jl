using HybridPlasmaPIC, Test, Serialization
import CUDA
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1 && ENV["OPENBLAS_NUM_THREADS"] == "1"
@assert !haskey(ENV, "PMI_RANK")
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC) Threads.nthreads()
flush(stdout)
include("reference.jl")
const snap = cuda_electrostatic_host_snapshot
const diag = cuda_electrostatic_host_diagnostics
leaf(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function trial(T, law, order, temp; empty = false, rate = RATE)
    r = initial(T; empty)
    rows = map(1:2) do i
        p = r[i]
        ParticleSet{1,T}(
            (leaf(p.x),),
            map(leaf, p.v),
            leaf(p.w),
            leaf(p.ids),
            leaf(p.tags),
            T(CHARGE[i]),
            T(MASS[i]),
        )
    end
    bath = (; frequency = rate, temperature = temp, seed = SYN)
    return init!(
        cuda_electrostatic_stepper(
            (K,),
            (T(K),),
            rows;
            dt = H,
            background_charge = BGS,
            velocity_bath = bath,
            shape = CIC(),
            source_order = order,
            law...,
        ),
    )
end
function transfers(state, ref)
    Q = Rational{BigInt}
    birth = zeros(Q, 4)
    bath = zeros(Q, 4)
    for s = 1:2
        row = state.species[s]
        for k in eachindex(row.id), d = 1:3
            m = Q(row.weight[k]) * Q(row.m)
            a = Q(state.bath_opening[s][d][k])
            b = Q(row.v[d][k])
            if k > ref.cutoff[s]
                birth[1] += m * a * a / 2
                birth[1+d] += m * a
            end
            bath[1] += m * (b * b - a * a) / 2
            bath[1+d] += m * (b - a)
        end
    end
    return (; birth = Tuple(birth), bath = Tuple(bath))
end

function compare(T, law, order, temp, path)
    c0, stream = CUDA.context(), CUDA.stream()
    st = trial(T, law, order, temp)
    r = initial(T)
    t0 = snap(st)
    @test CUDA.context() == c0 && CUDA.stream() == stream
    @test t0.schema == (law === PAIR ? 14 : 15) + 2Int(order === :birth_then_bath)
    @test t0.bath_opening === nothing
    @test isequal(t0, snap(step!(st; dt = 0)))
    @test maximum(abs, t0.fields.E[1] .- grid(r).E) <= 8eps(T)
    prev = t0.bath_source
    agg = (0 // 1, 0 // 1, 0 // 1, 0 // 1)
    issued = 0
    xerr = verr = ferr = berr = soft = 0.0
    a0 = initial(T)
    for j = 1:12
        ref = refstep!(r, T, law, order, j, temp, START)
        issued += length(ref.births)
        t = snap(step!(st))
        @test t.step == j && t.time == j * H
        now = t.bath_source
        @test now.previous_work === prev.total_work
        @test now.previous_momentum === prev.total_momentum
        prev = now
        @test isequal(snap(step!(st; dt = 0)), t)
        @test all(u -> all(iszero, u), t.fields.E[2:3])
        ferr = max(
            ferr,
            maximum(abs, t.fields.E[1] .- ref.f.E),
            maximum(abs, t.fields.rho .- ref.f.rho),
        )
        @test ferr < 64eps(T)
        for s = 1:2
            a = t.species[s]
            p = r[s]
            @test a.id == p.ids && a.weight == p.w && a.tag == p.tags
            xerr = max(xerr, maximum(abs, a.x[1] .- p.x))
            @test xerr < 64eps(T)
            for d = 1:3
                verr = max(
                    verr,
                    maximum(abs, a.v[d] .- p.v[d]),
                    maximum(abs, t.bath_opening[s][d] .- ref.raw[s].v[d]),
                )
                @test verr < 64eps(T)
            end
            for k = (ref.cutoff[s]+1):length(a.id)
                @test a.x[1][k] === p.x[k]
                if T === Float32
                    @test t.offsets[s][1][k] === 0.0
                end
                @test all(d -> t.bath_opening[s][d][k] === ref.raw[s].v[d][k], 1:3)
                @test order === :bath_then_birth ?
                      all(d -> a.v[d][k] === t.bath_opening[s][d][k], 1:3) :
                      any(d -> a.v[d][k] != t.bath_opening[s][d][k], 1:3)
            end
        end
        @test t.species[1].v[2][2] === a0[1].v[2][2] # zero weight, transverse
        @test t.species[1].v[3][2] === a0[1].v[3][2]
        td = transfers(t, ref)
        agg = agg .+ td.birth
        d = diag(st)
        @test d.bath_source === now
        tr = law === PAIR ? d.pair_source : d.photoionization
        @test tr.born == issued && tr.last_born == length(ref.births)
        for (got, exp) in ((tr.last_transfer, td.birth), (tr.total_transfer, agg))
            p = law === PAIR ? got.momentum : got.recoil_momentum_rounding
            @test (got.kinetic_energy, p...) == exp
            if law === PHOTO
                @test got.recoil_energy_rounding == 0
                @test got.photon_energy_absorbed == got.kinetic_energy + got.binding_energy
            end
        end
        berr = max(berr, maximum(abs, (now.last_work, now.last_momentum...) .- Float64.(td.bath)))
        @test berr <= 128eps(Float64)
        @test d.projected_gauss_error < 64eps(T)
        if j == 3 || j == 10
            save_checkpoint(path, st)
            fresh = trial(T, law, order, temp; empty = true)
            @test isequal(snap(load_checkpoint!(fresh, path)), t)
            archive_run(path, st; rng_seed = 643)
            @test isequal(snap(load_archive!(fresh, path)), t)
            st = fresh
        end
    end
    @test issued == (law === PHOTO ? PHCAP : PAIRCAP)
    @test CUDA.context() == c0 && CUDA.stream() == stream
    gcost = ntuple(i -> (CUDA.@timed step!(st)).gpu_bytes, 3)
    @test all(iszero, gcost)
    println((; T, kind = first(keys(law)), order, temp, issued, xerr, verr, ferr, berr, gcost))
    flush(stdout)
end
function checktail(T, law, order, temp, path)
    st = trial(T, law, order, temp)
    while true
        step!(st)
        st.pair_supply.last_born > 0 && break
        @assert st.step < 12
    end
    t = snap(st)
    prepare(v) = (a = Array(v); a[end] += 1; copyto!(v, a))
    v = st.motion[2].bath.before[3]
    original = Array(v)
    save_checkpoint(path, st)
    bytes = read(path)
    prepare(v)
    @test_throws ArgumentError save_checkpoint(path, st)
    @test read(path) == bytes
    function accepts(f)
        try
            f()
            true
        catch e
            e isa ArgumentError || rethrow()
            false
        end
    end
    no_step = accepts(() -> step!(st; dt = 0))
    diagnostic = accepts(() -> snap(st))
    after = accepts(() -> step!(st))
    @show T order first(keys(law)) no_step diagnostic after
    if !after
        copyto!(v, original)
        @test isequal(snap(st), t)
    end
    if order === :birth_then_bath || get(ENV, "STRICT_TAIL", "0") == "1"
        @test !(no_step || diagnostic || after)
    end
    # Corrupt the accepted velocity separately and retry, then restore the bits.
    st = load_checkpoint!(st, path)
    v = st.species[2].v[3]
    original = Array(v)
    prepare(v)
    @test_throws ArgumentError step!(st)
    @test_throws ArgumentError step!(st; dt = 0)
    copyto!(v, original)
    @test isequal(snap(st), t)
    good = trial(T, law, order, temp; empty = true)
    good = load_checkpoint!(good, path)
    @test isequal(snap(step!(st)), snap(step!(good)))
end
function checkzero(T, law, order, path)
    # Every occupied row starts at rest, generated pairs are at rest, the cold
    # bath receives identically zero, and a uniform background is projected out.
    rest =
        law === PAIR ? (; pair_supply = (; law.pair_supply..., velocity = (0, 0, 0))) :
        (; photoionization = (; law.photoionization..., photon_energy = 1))
    st = trial(T, rest, order, 0.0; empty = true)
    for _ = 1:5
        step!(st)
    end
    t = snap(st)
    @test all(p -> all(x -> all(iszero, x), p.v), t.species)
    @test all(x -> all(iszero, x), t.fields.E)
    b = t.bath_source
    @test b.total_work == 0 && all(iszero, b.total_momentum)
    forged = (; b..., previous_work = -1.0, total_work = -1.0)
    serialize(path, (; t..., bath_source = forged))
    took = false
    try
        load_checkpoint!(st, path)
        took = true
    catch e
        e isa ArgumentError || rethrow()
    end
    println((; T, kind = first(keys(law)), order, accepted_older_transfer = took))
    if took
        @test st.bath.total_work == -1.0
    end
end
mktempdir(@__DIR__) do d
    path = joinpath(d, "payload")
    @testset "Direct periodic field and independent phase controls" begin
        for T in (Float32, Float64), law in (PAIR, PHOTO), order in ORDERS
            @testset "$T $(first(keys(law))) $order" begin
                for temp in (0.0, 0.25)
                    compare(T, law, order, temp, path)
                end
                checktail(T, law, order, 0.25, path)
                checkzero(T, law, order, path)
            end
        end
    end
end
@show Sys.maxrss()
