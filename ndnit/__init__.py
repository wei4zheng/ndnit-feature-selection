"""Feature selection by neighborhood dependency and non-inferiority testing."""
import os
for _key in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'   # one thread per worker process; must be set before NumPy loads

SEED = 20261216
