using MPI
n = parse(Int, ARGS[1])
command = `$(MPI.mpiexec()) -n $n $(Base.julia_cmd()) --startup-file=no -t1 --check-bounds=yes --project=$(dirname(Base.active_project())) $(ARGS[2:end])`
run(command)
