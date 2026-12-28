# The x axis is undecomposed. The two transverse waves are in quadrature.
# For E=(0, cos(kx), 0), B=(0, sin(kx), 0), the exact inverse retains
# both y components divided by 1+t² and adds the two z components.
function check_vacuum_scales(T, build, root)
    hpic = HybridPlasmaPIC
    far = T(2)^(T == Float32 ? 28 : 57)
    huge = T(2)^(T == Float32 ? 64 : 512)
    tiny = T(2)^(T == Float32 ? -80 : -600)
    for (c, h, electric, magnetic, strength) in (
        (far, inv(far)^2, 1, 1, 1),
        (inv(far), 1, 1, 1, 1),
        (tiny, tiny, inv(tiny), 1, 1),
        (huge, inv(huge), 1, huge, inv(huge) / huge),
        (2, floatmax(T) / 2, 1, 1, 1),
    )
        st = build(ParticleSet{3,T}[]; c)
        w = st.work
        w.h, w.electric_scale, w.magnetic_scale = T(h), T(electric), T(magnetic)
        inverse = hpic._implicit_pic_right_preconditioner(st)
        n = length(parent(st.fields.rho_n))
        input, want = zeros(T, 6n), zeros(T, 6n)
        r = BigFloat(c) * magnetic / electric
        t = BigFloat(h) * c * st.g.kvec[1][2] / 2
        scale = inv(1 + t^2)
        for i = 1:n
            angle = 2mod(i - 1, 3) / 3
            u, v = T(cospi(angle)), T(sinpi(angle))
            input[i] = want[i] = u
            input[n+i] = u
            input[4n+i] = strength * v
            want[n+i] = scale * u
            want[4n+i] = scale * strength * v
            want[2n+i] = scale * t * r * strength * u
            want[5n+i] = scale * t / r * v
        end
        output = hpic.mul!(similar(input), inverse, input)
        @test maximum(abs, output - want) <= 64eps(T)
    end

    # c is normal, but h*c*k/2 may be subnormal or round to zero.
    # A transverse electric input of amplitude 1/h makes -h*curl(E)/2
    # order one in the magnetic equation, even for these small products.
    c = T(2)^(T == Float32 ? -120 : -990)
    for power in (T == Float32 ? (29, 40) : (84, 100))
        h = T(2)^(-power)
        st = build(ParticleSet{3,T}[]; c)
        st.work.h = h
        inverse = hpic._implicit_pic_right_preconditioner(st)
        n = length(parent(st.fields.rho_n))
        input, want = zeros(T, 6n), zeros(T, n)
        for i = 1:n
            angle = 2mod(i - 1, 3) / 3
            input[n+i] = T(cospi(angle)) / h
            want[i] = T(sinpi(angle)) * st.g.kvec[1][2] / 2
        end
        output = hpic.mul!(similar(input), inverse, input)
        @test maximum(abs, output[5n+1:end] - want) <= 64eps(T)

        # Swap h and c so the same small t now enters the electric row.
        st = build(ParticleSet{3,T}[]; c = h)
        st.work.h, st.work.magnetic_scale = c, inv(c)
        inverse = hpic._implicit_pic_right_preconditioner(st)
        for i = 1:n
            input[4n+i] = -input[n+i] / h
            input[n+i] = zero(T)
        end
        hpic.mul!(output, inverse, input)
        @test maximum(abs, output[2n+1:3n] - want) <= 64eps(T)
    end

    # With zero weight the tracer cannot source either field. The rotation
    # is a unit Boris step for every c, even when c*maxabs(B) overflows.
    p = ParticleSet{3,T}(Int(root); q = 1, m = 1)
    fill!(p.weight, zero(T))
    foreach(x -> fill!(x, T(1 / 2)), p.x)
    fill!(p.v[1], one(T))
    st = build([p]; c = huge, nonlinear_rtol = 0, nonlinear_atol = 64eps(T))
    fill!(parent(st.fields.B[3]), huge)
    init!(st, st.owners)
    @test step!(st, st.owners, inv(huge)) === st
    @test implicit_em_diagnostics(st).last_report.current_work == 0
    if root
        @test [only(v) for v in p.v] ≈ T[0.6, -0.8, 0] atol = 256eps(T)
    end
end
