#PBS -N mainhyb
#PBS -q memshort
#PBS -l nodes=1:ppn=128
#PBS -e outputs/erros_memshort_hybrid
#PBS -o outputs/saidas_memshort_hybrid
#PBS -m abe
#PBS -M g229780@dac.unicamp.br

module load mpich/4.1.1-gcc-9.4.0

cd $PBS_O_WORKDIR

# 3rd memshort submission (about 30 h), after checking the MIP results: PSO + MIP and matheuristic + MIP.
mpirun poetry run python -m mpi4py.futures main.py --experiments pso_mip_20c,matheuristic_mip_20c
