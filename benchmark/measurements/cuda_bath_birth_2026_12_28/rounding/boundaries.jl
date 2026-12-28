@testset "A174 scalar input boundaries, exact multiprecision controls" begin
    for T in (Float32, Float64)
        for b in (24, 25, 32, 52, 53, 54, 61),
            i in (-11, -3, -1, 0, 1, 3, 9),
            j in (-5, -1, 0, 1, 5, 9)

            x = ((1 << b) + i) // ((1 << b) + j)
            ctl = T(BigFloat(numerator(x)) / BigFloat(denominator(x)))
            @test HI._ch_round_input(T, x) === ctl
            @test HI._cex_scalar(T, x, "control") === ctl
            if T === Float64
                @test HI._ces_signed(x, "rate") === ctl
                @test HI._cye_signed(x, "speed") === ctl
                @test HI._ch_duration(x) === ctl
                @test HI._ch_duration(x, ctl) === ctl
                @test_throws ArgumentError HI._ch_duration(x, nextfloat(ctl))
            end
        end
        x =
            big(1) // big(2)^(-exponent(floatmin(T))) -
            big(1) // big(2)^(precision(T) - exponent(floatmin(T)))
        gap = big(1) // big(2)^(precision(T) - exponent(floatmin(T)) + 40)
        @test HI._cex_scalar(T, x + gap, "control") === floatmin(T)
        @test HI._cex_scalar(T, x, "control") === floatmin(T)
        @test_throws ArgumentError HI._cex_scalar(T, x - gap, "control")
        if T === Float64
            @test_throws "must be zero or normal Float64" HI._ces_signed(x - gap, "rate")
            @test_throws "must be zero or normal Float64" HI._cye_signed(x - gap, "speed")
            @test HI._ch_duration(x) === floatmin(T)
            @test_throws ArgumentError HI._ch_duration(x - gap)
        end
        for x in (Inf, NaN, 1 // 0, big(1) // big(2)^2300, big(2)^1200 // 1)
            @test_throws ArgumentError HI._cex_scalar(T, x, "control")
            @test_throws ArgumentError HI._ces_signed(x, "rate")
            @test_throws ArgumentError HI._ch_duration(x)
        end
    end
end
function bound174(T, photo)
    bath = (frequency = (1.0, 3.0), temperature = 0.125, seed = 800)
    function construct(N, maxbatch; kw...)
        opts =
            photo ?
            (;
                photoionization = (;
                    capacity = N,
                    weight = 1 // 512,
                    birth_limit = maxbatch,
                    hazard = 1024,
                    photon_energy = 1,
                    binding_energy = 1,
                    seed = 5,
                )
            ) :
            (;
                pair_supply = (;
                    capacity = N,
                    weight = 1 // 512,
                    birth_limit = maxbatch,
                    rate = 4096,
                    seed = 5,
                )
            )
        return make174(2, T; velocity_bath = bath, source_order = :bath_then_birth, opts..., kw...)
    end
    prior = CUDA.context()
    stream = CUDA.stream()
    empty = construct(0, 0)
    for _ = 1:3
        step!(empty)
        @test iszero(empty.pair_supply.born) && iszero(empty.bath.total_work)
    end
    mktempdir(root174) do d
        path = joinpath(d, "a.raw")
        save_checkpoint(path, empty)
        loaded = load_checkpoint!(construct(0, 0; counts = (1, 2)), path)
        @test isequal(snap174(loaded), snap174(empty))
        @test isequal(snap174(step!(loaded)), snap174(step!(empty)))
    end
    limited = construct(3, 2; counts = (2, 1))
    prev = snap174(limited)
    for _ = 1:3
        @test_throws ArgumentError step!(limited)
        @test isequal(snap174(limited), prev)
        @test CUDA.context() == prior && CUDA.stream() === stream
    end
    high = typemax(UInt64) - UInt64(2)
    setid = (t, r) -> t == 1 && (r.id[1] = high)
    full = construct(1, 1; counts = (1, 0), fill! = args -> setid(args...))
    step!(full)
    @test only(snap174(full).species[2].id) == typemax(UInt64)
    @test_throws ArgumentError construct(2, 2; counts = (1, 0), fill! = args -> setid(args...))
    orig = snap174(full)
    m = full.motion[1]
    full.motion[1] = merge(m, (; bath = merge(m.bath, (; spare = full.species[1].v))))
    for h in (0, full.dt)
        @test_throws ArgumentError step!(full; dt = h)
    end
    full.motion[1] = m
    @test isequal(snap174(full), orig)
    try
        full.busy[] = true
        @test_throws ArgumentError step!(full)
        @test_throws ArgumentError snap174(full)
    finally
        full.busy[] = false
    end
    @test isequal(snap174(full), orig)
    @test step!(full).step == 2
    @test CUDA.context() == prior && CUDA.stream() === stream
end
@testset "A174 stock, namespace, alias, lock and stream boundaries" begin
    for T in (Float32, Float64), photo in (false, true)
        bound174(T, photo)
    end
end
