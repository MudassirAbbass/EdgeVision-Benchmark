import unittest, tempfile, json
from pathlib import Path
import main as m


class Tests(unittest.TestCase):
    def test_quantize(self):
        inp = dict(dtype=m.np.uint8,quantization=(.1,2))
        x = m.convert(m.np.array([-5,0,.2,80]),inp)
        self.assertEqual(x.tolist(),[0,2,4,255])

    def test_measure(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = m.measure(*m.demo(4,Path(tmp)),2,1)
        self.assertEqual(result['measured_calls'],128)
        self.assertGreater(result['process_peak_mib'],0)
        self.assertGreaterEqual(result['p95_ms'],result['median_ms'])

    def test_bad_scale(self):
        with self.assertRaises(ValueError):
            m.convert(m.np.array([1]),dict(dtype=m.np.int8,quantization=(0,0)))
