"""Independent manufactured electric field, including antisymmetric face corruptions."""
import unittest
import numpy as np
from verify import check_electric


class ElectricField(unittest.TestCase):
    def test_one_sided_stencils(self):
        x=np.linspace(-2,2,33); phi=x**4-3*x*x; electric=-(4*x**3-6*x)/52**2
        self.assertLess(check_electric(phi,electric,x[1]-x[0]),1e-14)
        for i in (0,1):
            with self.subTest(edge=i):
                wrong=electric.copy(); wrong[i]+=1e-5; wrong[-i-1]-=1e-5
                with self.assertRaisesRegex(ValueError,'electric field'):
                    check_electric(phi,wrong,x[1]-x[0])


if __name__=='__main__': unittest.main()
