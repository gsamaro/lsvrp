#PBS -N cutsa001
#PBS -q par128
#PBS -l nodes=1:ppn=128
#PBS -e outputs/erros_base_cuts_a001
#PBS -o outputs/saidas_base_cuts_a001
#PBS -m abe
#PBS -M g229780@dac.unicamp.br

module load mpich/4.1.1-gcc-9.4.0

cd $PBS_O_WORKDIR

# 20C of the base model with the extra cuts, alpha 0.01.
# 33 processes = 1 master + 32 tasks at a time. The whole node stays reserved so
# that each task has about 15 GB of its 488 GB.
mpirun -np 33 poetry run python -m mpi4py.futures main.py --experiments base_cuts_20c_a001
