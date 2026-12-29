include("device.jl")
function run(T, D, axis, m)
    n = ntuple(d -> d == axis ? m : 3, D)
    p = dps(ParticleSet{D,T}(0; q = 0, m = 1))
    st = init!(cuda_implicit_empic(n, T.(n), p; dt = 1 / 8))
    tol = Float64(st.configuration.constraint_atol)
    fails = 0
    total = 0
    bad = 0
    for fam in (:E, :B),
        sign in (1, -1),
        lev in (256.0, 1024.0, 4096.0, 0x1p20),
        amp in (128, 256, 320, 512, 1024, 8192),
        line in (1, 2),
        blade in (1, 2),
        pos in (1, 2)

        line == blade && continue
        mag = T(lev * eps(T) / eps(Float64))
        pulse = T(sign * amp * eps(T))
        val = zeros(T, n)
        for I in CartesianIndices(n)
            o = I[mod1(axis + 1, D)]
            val[I] = o == line ? mag : o == blade && I[axis] == pos ? pulse : 0
        end
        comp = getproperty(st.fields, fam)[axis]
        copyto!(comp, val)
        ref = abs(Float64(pulse)) * pi / (m * sinpi(1 / m))
        total += 1
        okay = try
            step!(st; dt = 0)
            true
        catch e
            e isa ArgumentError && occursin("constraint residual", e.msg) || rethrow()
            false
        end
        if okay != (ref <= tol)
            fails += 1
            bad += okay
            if okay && bad <= 2
                rho = cert(st, 0.0)
                long = try
                    cert(st, 0x1p-80)
                catch e
                    e
                end
                println(
                    "Bad accepted ",
                    (; T, D, axis, m, fam, mag, pulse, line, blade, pos, ref, tol, rho, long),
                )
            end
        end
        fill!(comp, 0)
    end
    first(ARGS) == "after" && @test iszero(fails)
    println("SUMMARY ", (; T, D, axis, m, total, bad, fails))
    flush(stdout)
end
for T in (Float64, Float32), D in (2, 3), axis = 1:D, m in (3, 7, 9, 11)
    run(T, D, axis, m)
end
@show Sys.maxrss()
