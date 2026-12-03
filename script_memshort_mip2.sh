#PBS -N mainmip2
#PBS -q memshort
#PBS -l nodes=1:ppn=128
#PBS -e outputs/erros_memshort_mip2
#PBS -o outputs/saidas_memshort_mip2
#PBS -m abe
#PBS -M g229780@dac.unicamp.br

module load mpich/4.1.1-gcc-9.4.0

cd $PBS_O_WORKDIR

# 2nd memshort submission (about 30 h): facility location, then the same with the extra cuts.
mpirun poetry run python -m mpi4py.futures main.py --experiments mip_fl_20c,mip_fl_cuts_20c
