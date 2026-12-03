import tempfile
import unittest
from pathlib import Path
import numpy as np
from probe_io import read_probe


class ProbeReader(unittest.TestCase):
    def test_exact_fortran_array_including_partial_elements(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'probe'
            for dtype in ('<f8','<c16'):
                x=np.array([[1,2],[3,4],[5,6]],dtype=dtype); raw=x.tobytes(order='F')
                path.write_bytes(raw); np.testing.assert_array_equal(read_probe(path,dtype,x.shape),x)
                for bad in (raw[:-1],raw+b'!',raw+bytes(x.itemsize)):
                    path.write_bytes(bad)
                    with self.assertRaisesRegex(ValueError,'byte count'): read_probe(path,dtype,x.shape)


if __name__=='__main__': unittest.main()
