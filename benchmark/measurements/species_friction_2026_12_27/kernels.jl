using HybridPlasmaPIC: _SpeciesFriction, _set_friction_species!, _mix_friction!, _carry_friction!
function costs(T, arrangement)
    cells = (32768,)
    vector() = ntuple(_ -> zeros(T, cells), 3)
    qs = arrangement == :single ? [1] : [1, 3, 5]
    w = _SpeciesFriction{1,T}(cells; recoil = [vector() for _ in qs], coulomb = true)
    _set_friction_species!(w, [(q = T(q), m = T(q)) for q in qs])
    n = zeros(T, cells)
    for i in eachindex(n), s in eachindex(qs)
        den = arrangement == :sparse && i % 3 + 1 != s ? zero(T) : T(i % 7 + 1) * T(s)
        n[i] += den
        w.density[s][i] = den
        for c = 1:3
            w.flux[s][c][i] = den * (arrangement == :coflow ? T(c) / 8 : T(c * (s + i % 9)) / 8)
        end
    end
    w.resistivity .= T(0.125)
    J, common = vector(), vector()
    function run()
        _mix_friction!(w, one(T))
        _carry_friction!(w, common, J, n, zero(T))
    end
    run()
    alloc = @allocated run()
    timed() = @elapsed begin
        for _ = 1:12
            run()
        end
    end
    times = sort([timed() * 1000 / 12 for i = 1:5])
    println((; T, arrangement, alloc, times))
end
for T in (Float64, Float32), arrangement in (:single, :mixture, :sparse, :coflow)
    costs(T, arrangement)
end
