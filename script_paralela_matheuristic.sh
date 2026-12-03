#PBS -N mainmat
#PBS -q paralela
#PBS -l nodes=2:ppn=128
#PBS -e outputs/erros_matheuristic_pure
#PBS -o outputs/saidas_matheuristic_pure
#PBS -m abe
#PBS -M g229780@dac.unicamp.br

module load mpich/4.1.1-gcc-9.4.0

cd $PBS_O_WORKDIR

# Matheuristic alone for 20C, both alphas.
mpirun poetry run python -m mpi4py.futures main.py --experiments matheuristic_pure_20c
