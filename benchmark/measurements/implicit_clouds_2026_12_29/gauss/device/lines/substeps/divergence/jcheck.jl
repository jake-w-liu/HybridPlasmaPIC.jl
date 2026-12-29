include("device.jl")
function Jtest(T, D, a)
    n = ntuple(_ -> 3, D)
    p = dps(ParticleSet{D,T}(0; q = 0, m = 1))
    s = init!(cuda_implicit_empic(n, T.(n), p; dt = 1))
    foreach(g -> fill!(g, zero(T)), (s.opening.E..., s.opening.B..., s.opening.rho))
    mag = T(1024 * eps(T) / eps())
    tol = Float64(s.configuration.constraint_atol)
    for amp in (-256, 128, 256)
        pulse = T(amp * eps(T))
        f = zeros(T, n)
        for I in CartesianIndices(n)
            o = I[mod1(a + 1, D)]
            f[I] = o == 1 ? mag : o == 2 && I[a] == 1 ? pulse : zero(T)
        end
        copyto!(s.fields.J[a], f)
        copyto!(s.opening.E[a], f ./ 2)
        copyto!(s.fields.E[a], -f ./ 2)
        result = try
            X._ces_scope(s) do
                fill!(s.status, 0)
                X._cpem_certificate!(s, s.opening, s.fields, 1.0, 1.0)
            end
        catch err
            err isa ArgumentError && occursin("constraint residual", err.msg) || rethrow()
            nothing
        end
        ref = abs(Float64(pulse)) * pi / (3sinpi(1 / 3))
        ok = (ref <= tol) == (result !== nothing)
        @assert ok
        println("Jcheck ", (; T, D, a, amp, ref, tol, result, ok))
        flush(stdout)
    end
end
for T in (Float64, Float32), D in (2, 3), a = 1:D
    Jtest(T, D, a)
end
