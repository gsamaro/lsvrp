#PBS -N main
#PBS -q memshort
#PBS -l nodes=1:ppn=128
#PBS -e outputs/erros_memshort
#PBS -o outputs/saidas_memshort
#PBS -m abe
#PBS -M g229780@dac.unicamp.br

module load mpich/4.1.1-gcc-9.4.0

cd $PBS_O_WORKDIR

# 20C of the base model with alpha 0.01; alpha 0.99 runs on memlong.
mpirun poetry run python -m mpi4py.futures main.py --experiments base_mip_20c_a001
