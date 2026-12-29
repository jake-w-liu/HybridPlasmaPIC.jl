include("device.jl")
function derivative(v, m)
    out = zeros(BigFloat, size(v))
    for I in CartesianIndices(v), j = 1:size(v, m)
        if I[m] != j
            ix = CartesianIndex(ntuple(k -> k == m ? j : I[k], ndims(v)))
            out[I] +=
                (BigFloat(v[ix]) - v[I]) * big(pi) * (-1)^abs(I[m] - j) /
                (size(v, m) * sinpi((I[m] - j) / BigFloat(size(v, m))))
        end
    end
    out
end
function publicprobe(T)
    n = (3, 3)
    tol = 256eps(T)
    np = 0
    nev = 0
    aborted = 0
    trials = 0
    maxratio = 0.0
    for family in (:E, :B),
        axis = 1:2,
        line = 1:3,
        lev in (256, 1024, 4096, 65536),
        amp in (192, 224, 248, 256, 320, 480, 512, 1024, 2048),
        sign in (-1, 1)

        trials += 1
        mag = T(lev * eps(T) / eps(Float64))
        pulse = T(sign * amp * eps(T))
        p = dps(ParticleSet{2,T}(0; q = 0, m = 1))
        seed = ntuple(_ -> zeros(T, n), 3)
        for I in CartesianIndices(n)
            o = I[3-axis]
            seed[axis][I] = o == line ? mag : o == mod1(line + 1, 3) && I[axis] == 1 ? pulse : 0
        end
        kws = NamedTuple{(family,)}((map(dev, seed),))
        s = cuda_implicit_empic(n, T.(n), p; dt = 1 / 8, kws...)
        vals = try
            cuda_implicit_em_host_snapshot(init!(s))
        catch err
            err isa ArgumentError && occursin("constraint residual", err.msg) || rethrow()
            aborted += 1
            continue
        end
        np += 1
        f = getproperty(vals.fields, family)
        ref = Float64(maximum(abs, derivative(f[1], 1) + derivative(f[2], 2)))
        if ref > tol
            nev += 1
            if ref / tol > maxratio
                maxratio = ref / tol
                got = cert(s, 0.0)
                println(
                    "false public ",
                    (;
                        T,
                        family,
                        axis,
                        line,
                        mag,
                        pulse,
                        ref,
                        tol,
                        got,
                        ratio = ref / tol,
                        fx = f[1],
                        fy = f[2],
                    ),
                )
                flush(stdout)
                mktempdir() do dir
                    save_checkpoint(joinpath(dir, "state"), s)
                    load_checkpoint!(s, joinpath(dir, "state"))
                    @assert isequal(cuda_implicit_em_host_snapshot(s), vals)
                end
            end
        end
    end
    first(ARGS) == "after" && @test iszero(nev)
    println("PUBLIC SUMMARY ", (; T, trials, np, nev, aborted, maxratio))
    flush(stdout)
end
function stored(T)
    n = (3, 3)
    tol = 256eps(T)
    mag = T(2^16 * eps(T) / eps(Float64))
    p = dps(ParticleSet{2,T}(0; q = 0, m = 1))
    st = init!(cuda_implicit_empic(n, T.(n), p; dt = 1 / 8))
    for amp in (128, 256, 512, 1024, 2048, 4096, 8192)
        pulse = amp * eps(T)
        f = zeros(T, n)
        f[:, 1] .= mag
        f[1, 2] = pulse
        ref = Float64(pulse) * pi / (3sinpi(1 / 3))
        for mode in (:E, :B, :J)
            h = mode == :J ? 1.0 : 0x1p-80
            el = getproperty(st.fields, mode)[1]
            copyto!(el, f)
            r = try
                cert(st, h)
            catch err
                err isa ArgumentError || rethrow()
                nothing
            end
            println("Stored ", (; T, mag, pulse, mode, h, tol, ref, r))
            flush(stdout)
            fill!(el, 0)
        end
    end
end
for T in (Float64, Float32)
    stored(T)
    publicprobe(T)
end
@show Sys.maxrss()
