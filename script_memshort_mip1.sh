#PBS -N mainmip1
#PBS -q memshort
#PBS -l nodes=1:ppn=128
#PBS -e outputs/erros_memshort_mip1
#PBS -o outputs/saidas_memshort_mip1
#PBS -m abe
#PBS -M g229780@dac.unicamp.br

module load mpich/4.1.1-gcc-9.4.0

cd $PBS_O_WORKDIR

# 1st memshort submission (about 30 h): MIP without vehicle index, then with undirected routes, both with the extra cuts.
mpirun poetry run python -m mpi4py.futures main.py --experiments mip_agg_20c,mip_sym_20c
