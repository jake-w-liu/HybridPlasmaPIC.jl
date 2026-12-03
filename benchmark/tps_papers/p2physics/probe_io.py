"""Read exactly one headerless Julia probe array in column-major order."""
import math
import os
import numpy as np


def read_probe(path, dtype, shape):
    count=math.prod(shape)
    with path.open('rb') as stream:
        if os.fstat(stream.fileno()).st_size!=count*np.dtype(dtype).itemsize:
            raise ValueError(f'incorrect probe byte count: {path.name}')
        a=np.fromfile(stream,dtype=dtype,count=count)
        if a.size!=count or stream.read(1):
            raise ValueError(f'incomplete or trailing probe data: {path.name}')
    return a.reshape(shape,order='F')
