#PBS -N mainpso
#PBS -q paralela
#PBS -l nodes=2:ppn=128
#PBS -e outputs/erros_pso
#PBS -o outputs/saidas_pso
#PBS -m abe
#PBS -M g229780@dac.unicamp.br

module load mpich/4.1.1-gcc-9.4.0

cd $PBS_O_WORKDIR

# PSO alone (no CPLEX) for 5C, 10C and 20C, alpha 0.99 (constants.ALPHA).
mpirun poetry run python -m mpi4py.futures main.py --experiments pso_5c,pso_10c,pso_20c
