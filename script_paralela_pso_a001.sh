#PBS -N mainpsoa1
#PBS -q paralela
#PBS -l nodes=2:ppn=128
#PBS -e outputs/erros_pso_a001
#PBS -o outputs/saidas_pso_a001
#PBS -m abe
#PBS -M g229780@dac.unicamp.br

module load mpich/4.1.1-gcc-9.4.0

cd $PBS_O_WORKDIR

# PSO alone (no CPLEX) for 5C, 10C and 20C, alpha 0.01.
mpirun poetry run python -m mpi4py.futures main.py --experiments pso_5c_a001,pso_10c_a001,pso_20c_a001
