# Public-step witnesses and the cost of ordinary and deliberately
# ill-conditioned inputs. Reinitialization is outside each timing.
using HybridPlasmaPIC, LinearAlgebra, Random, Statistics
BLAS.set_num_threads(1)
HybridPlasmaPIC.FFTW.set_num_threads(1)

function resize_particles!(ps, n)
    for array in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
        resize!(array, n)
    end
end

function sample(name, T, prepare!, step!, checked)
    try
        for i = 1:3
            prepare!()
            step!()
        end
        prepare!()
        bytes = @allocated step!()
        times = map(1:15) do _
            prepare!()
            1e6 * @elapsed step!()
        end
        pass = checked()
        println((; name, T, pass, bytes, median_us = median(times), times))
        return pass
    catch err
        println((; name, T, pass = false, reason = sprint(showerror, err)))
        return false
    end
end

function boundary(T, wall)
    sh = PerpShock(9, one(T); Te = 0, η = 0, τ = 0, B0 = 0)
    ps = ParticleSet{1,T}(128)
    bc = LeroyBoundary(Xoshiro(5); V1 = 1, vthi = 0, V2 = 1, vth2 = 0, B_down = 0, p_up = 1)
    function prepare!()
        resize_particles!(ps, 128)
        fill!(ps.x[1], prevfloat(one(T)))
        fill!(ps.v[1], 3eps(T) / 4)
        fill!(ps.v[2], 0)
        fill!(ps.v[3], 0)
        fill!(ps.weight, 1)
        ps.id .= 1:128
        fill!(ps.tag, 0)
        init_shock!(sh, ps)
    end
    function advance!()
        if wall
            step_shock!(sh, ps, 1)
        else
            step_leroy_shock!(sh, ps, 1; bc, reinjection = :remaining_drift)
        end
    end
    function checked()
        wall && return isempty(ps.id)
        return nparticles(ps) == 128 && all(==(T(2 // 3)), ps.x[1]) && all(==(-1), ps.v[1])
    end
    return sample(
        wall ? "128 hidden wall exits" : "128 hidden Leroy exits",
        T,
        prepare!,
        advance!,
        checked,
    )
end

function pressure(T, large)
    Te = large ? floatmax(T) : one(T)
    sh = PerpShock(9, T(8); Te, η = 0, τ = 0, B0 = 0, closure = :energy, κe = 0.02)
    ps = ParticleSet{1,T}(8)
    ps.x[1] .= (1:8) .- 0.5
    bc = LeroyBoundary(
        Xoshiro(5);
        V1 = 1,
        vthi = 0,
        V2 = 1,
        vth2 = 0,
        B_down = 0,
        p_up = 1,
        pe_down = Te,
    )
    prepare!() = init_shock!(sh, ps)
    advance!() = step_leroy_shock!(sh, ps, 0.125; bc, fixed_states = :both)
    checked() = all(==(Te), sh.pe) && all(iszero, sh.Ex)
    return sample(large ? "maximum pressure" : "unit pressure", T, prepare!, advance!, checked)
end

function inlet(T, large)
    speed = large ? floatmax(T) : one(T)
    ps = ParticleSet{1,T}(0)
    rng = Xoshiro(1)
    acc, id = Ref(0.0), Ref(UInt64(1))
    expected = T(Rational{BigInt}(speed) * (1 - 2Rational{BigInt}(rand(copy(rng), T))))
    function prepare!()
        resize_particles!(ps, 0)
        copy!(rng, Xoshiro(1))
        acc[], id[] = 0.0, UInt64(1)
    end
    advance!() = inject_face_1d!(ps, rng, speed, -1, 0.5, speed, 0, (0, 0), 0, 2, speed, acc, id)
    checked() = only(ps.x[1]) == expected && only(ps.v[1]) == -speed && id[] == 2
    return sample(large ? "full slab overflow" : "unit slab speed", T, prepare!, advance!, checked)
end

println((; VERSION, cpu = Sys.CPU_NAME, threads = Threads.nthreads()))
results = [
    trial(T, flag) for T in (Float32, Float64) for trial in (boundary, pressure, inlet) for
    flag in (false, true)
]
println((; accepted = count(results), total = length(results), peak = Sys.maxrss()))
exit(all(results) ? 0 : 1)
