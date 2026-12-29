"""Small signal/chronology checks; these do not use or rerun an RF experiment."""
import unittest
import numpy as np
from uclada.signal_processing import subband_power,fit_occupancy,chronological_split


class SignalChecks(unittest.TestCase):
    def test_simultaneous_subband_tone_localization(self):
        rate=2048000; offsets=np.arange(-800000,800001,200000)
        samples=np.exp(2j*np.pi*400000*np.arange(1024*4)/rate)
        power=subband_power(samples,rate,1024,offsets)
        self.assertEqual(power.shape,(4,9))
        self.assertTrue((power.argmax(axis=1)==6).all())
        self.assertTrue((power[:,6]>.99*power.sum(axis=1)).all())

    def test_threshold_excludes_future_and_matches_calibration_length(self):
        split=chronological_split(46000,20)
        self.assertEqual(len(split['train']),27580)
        power=np.full((100,9),-40.); power[:30]=-50.
        _,first=fit_occupancy(power,np.arange(30))
        power[30:]=100.
        labels,second=fit_occupancy(power,np.arange(30))
        self.assertEqual(first['threshold_relative_db'],second['threshold_relative_db'])
        self.assertEqual(labels[:30].sum(),0)
        self.assertEqual(labels[30:].sum(),70*9)


if __name__=='__main__':unittest.main()
