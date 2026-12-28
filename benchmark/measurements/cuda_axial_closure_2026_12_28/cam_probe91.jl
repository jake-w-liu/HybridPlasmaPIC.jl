function cam_probe91()
    make(; kw...) = init_camcl!(
        cuda_camcl_stepper(
            (8,),
            (8.0,),
            HybridModel(IsothermalElectrons(0.25)),
            [dev91(ions91(8))];
            dt = 0.125,
            B = map(dev91, (ones(8), zeros(8), zeros(8))),
            kw...,
        ),
    )
    for k = 0:1, field in (:E, :weight, :pair)
        st = make()
        k == 1 && step_camcl!(st)
        path = "cam-original91.chk"
        save_checkpoint(path, st)
        old = read(path)
        v =
            field === :E ? st.fields.E[1] :
            field === :weight ? st.species[1].weight : st.accepted.pair.lag[2]
        fill!(v, 0.25)
        CUDA.synchronize()
        print("CAM k=", k, " field=", field, " ")
        probe91("save", () -> (save_checkpoint(path, st); true))
        println("file replaced ", old != read(path))
        probe91("load", () -> (load_checkpoint!(st, path); true))
    end
    try
        make(shape = NGP())
    catch e
        println("CAM shape NGP refusal ", typeof(e))
    end
end
cam_probe91()
