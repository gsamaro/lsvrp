#PBS -N cuts10c
#PBS -q paralela
#PBS -l nodes=2:ppn=128
#PBS -e outputs/erros_base_cuts_10c
#PBS -o outputs/saidas_base_cuts_10c
#PBS -m abe
#PBS -M g229780@dac.unicamp.br

module load mpich/4.1.1-gcc-9.4.0

cd $PBS_O_WORKDIR

# 10C of the base model with the extra cuts, alpha 0.01 and 0.99.
mpirun poetry run python -m mpi4py.futures main.py --experiments base_cuts_10c
