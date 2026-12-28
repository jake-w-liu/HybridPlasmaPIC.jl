include("setup.jl")
function collect_global(field, n)
    NR == 1 && return field
    localf = PencilArrays.global_view(field)
    full = zeros(eltype(field), n)
    for c in CartesianIndices(localf)
        full[c] = localf[c]
    end
    return MPI.Allreduce(full, +, COMM)
end
function collect_marker(ps, values, n)
    data = zeros(eltype(values), n)
    for (id, v) in zip(ps.id, values)
        data[id] = v
    end
    return NR == 1 ? data : MPI.Allreduce(data, +, COMM)
end
function audit(T, axis, shift, power)
    serial = NR == 1
    model, ps = streaming(T, serial, axis, shift, power)
    step!(model, ps, T(6))
    n = model.g.n
    f = model.fields
    mobile = first(model.owners)
    E, J, R, A = map(a -> collect_global(a, n), (f.E[axis], f.J[axis], f.rho_np1, f.Jraw[axis]))
    V = collect_marker(mobile, mobile.v[axis], n)
    X = collect_marker(mobile, mobile.x[axis], n)
    e = eps(T)
    # Exact plane averages and a direct three-sample inverse derivative.
    function planes(a)
        [
            sum(I -> BigFloat(a[I]), Iterators.filter(I -> I[axis] == i, CartesianIndices(a))) / 9
            for i = 1:3
        ]
    end
    D(x) = (circshift(x, -1) - circshift(x, 1)) / (sqrt(big(3)) * (2big(pi) / 3))
    jj = sum(planes(A)) / 3 .+ D(planes(R)) ./ 6
    axial = maximum(abs, planes(J) - jj) / e
    physical = maximum(abs, planes(E) + 6jj) / e
    exactamp = maximum(abs, BigFloat.(E) + 6BigFloat.(J)) / e
    function marker(I)
        i = I[axis]
        v0 = mod1(i + shift, 3) == 3 ? -1 : 1
        vm = BigFloat(T((v0 + BigFloat(V[I])) / 2))
        image(h) = T(mod(BigFloat(i - 1) + h * vm, 3))
        @assert X[I] == (image(6) == 3 ? 0 : image(6))
        y = BigFloat(image(3))
        a = floor(Int, y)
        frac = y - a
        node(j) = E[CartesianIndex(ntuple(k -> k == axis ? mod1(j, 3) : I[k], 3))]
        half = ((1 - frac) * node(a + 1) + frac * node(a + 2)) / 2
        kick = v0 + 6half / 2^(power + 12)
        abs(kick - BigFloat(V[I])) / e
    end
    v = maximum(marker, CartesianIndices(X))
    @assert max(axial, exactamp, v) <= 128
    return Float64.((; axial, physical, exactamp, v) |> values)
end
@testset "Accepted sources and orbit in independent three-plane arithmetic" begin
    for T in (Float32, Float64), p in (7, 8)
        allrows = [audit(T, d, sh, p) for d = 1:3, sh = 0:2]
        maxima = ntuple(i -> maximum(x -> x[i], allrows), 4)
        println((; T, p, axes = length(allrows), maxima))
        @test length(allrows) == 9
    end
end
@testset "Velocity perturbation active on just one rank" begin
    T = Float32
    model, ps = streaming(T, NR == 1, 1, 0, 7)
    H._implicit_em_stage!(model, ps, T(6))
    w = model.work
    H._implicit_em_residual!(w.residual, model, w.z, false)
    nv = 3length(w.Ep[1])
    p = zeros(T, length(w.z))
    p[nv+1] = 1
    RANK == 0 && (p[1] = T(2)^-10)
    A = H._ImplicitHybridJacobian(model)
    A.scale .= 1
    probes = map((false, true)) do resolve
        H._implicit_pic_jv!(w.action, A, p, resolve)
        @test all(isfinite, w.action)
        (w.probe[nv+1], (w.probe[1] - w.z[1]) / eps(T))
    end
    println((; RANK, probes))
    old, new = probes
    @test new[1] > old[1]
    @test new[1] <= old[1] / sqrt(sqrt(eps(T)))
    @test RANK == 0 ? new[2] > old[2] > 0 : new[2] == old[2] == 0
    @test MPI.Allreduce(new[1], min, COMM) == MPI.Allreduce(new[1], max, COMM)
end
@testset "No line budget refuses the stalled correction" begin
    s, ps = streaming(Float64, NR == 1, 1, NR == 1 ? 1 : 0, 8; max_backtrack = 0)
    old = deepcopy(ps[1].v)
    @test_throws "backtrack_limit" step!(s, ps, 6.0)
    @test s.step[] == 0 && s.last_report === nothing && !s.busy && ps[1].v == old
end
