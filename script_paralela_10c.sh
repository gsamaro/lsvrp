#PBS -N main10c
#PBS -q paralela
#PBS -l nodes=2:ppn=128
#PBS -e outputs/erros_paralela_10c
#PBS -o outputs/saidas_paralela_10c
#PBS -m abe
#PBS -M g229780@dac.unicamp.br

module load mpich/4.1.1-gcc-9.4.0

cd $PBS_O_WORKDIR

# 10C of the base model only; 20C runs on memshort (alpha 0.01) and memlong (alpha 0.99).
mpirun poetry run python -m mpi4py.futures main.py --experiments base_mip_10c
