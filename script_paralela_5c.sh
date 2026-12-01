#PBS -N main5c
#PBS -q paralela
#PBS -l nodes=2:ppn=128
#PBS -e outputs/erros_paralela_5c
#PBS -o outputs/saidas_paralela_5c
#PBS -m abe
#PBS -M g229780@dac.unicamp.br

module load mpich/4.1.1-gcc-9.4.0

cd $PBS_O_WORKDIR

# 5C of the base model only; the other experiments have their own scripts.
mpirun poetry run python -m mpi4py.futures main.py --experiments base_mip_5c
