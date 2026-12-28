function clock146(T, cartesian)
    n = (4,)
    p = fixture(T, n, 1)
    foreach(a -> fill!(a, zero(T)), p.v)
    fill!(p.weight, one(T))
    m = HybridModel(IsothermalElectrons(zero(T)))
    launch(h) = cuda_camcl_stepper(n, T.(n), m, [device(p)]; dt = h, NB = 2, cartesian)
    st = init_camcl!(launch(T(1 / 32)))
    a = HP._checkpoint_state(st)
    bad = (; a..., core = (; a.core..., time = -zero(T)))
    try
        HP._restore_checkpoint_state!(st, bad)
        @test isequal(snap(st), bad)
        step_camcl!(st)
        try
            HP._checkpoint_state(st)
            log146((; T, cartesian, negzero = :accepted_and_resavable))
        catch e
            log146((; T, cartesian, negzero = :accepted_then_unsavable, e))
        end
    catch e
        log146((; T, cartesian, negzero = :rejected, e))
    end
    HP._restore_checkpoint_state!(st, a)
    step_camcl!(st)
    step_camcl!(st)
    b = HP._checkpoint_state(st)
    @assert b.receipt.bootstrap === :persistent
    tiny = prevfloat(4floatmin(T))
    forged = (;
        b...,
        core = (; b.core..., time = tiny + b.core.last_dt),
        receipt = (; b.receipt..., opening_time = tiny),
    )
    try
        HP._restore_checkpoint_state!(st, forged)
        log146((;
            T,
            cartesian,
            impossible_persistence = :accepted,
            sub_dt = forged.receipt.sub_dt,
            opening = forged.receipt.opening_time,
        ))
    catch e
        log146((; T, cartesian, impossible_persistence = :rejected, e))
    end
    try
        tr = init_camcl!(launch(tiny))
        step_camcl!(tr)
        log146((; T, cartesian, minimum_default = :accepted))
    catch e
        log146((; T, cartesian, minimum_default = :rejected, e))
    end
end
for (T, cartesian) in ((Float32, true), (Float64, true), (Float64, false))
    clock146(T, cartesian)
end
