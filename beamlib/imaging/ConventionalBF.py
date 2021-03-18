#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""


c0: speed of sound, m/s


"""

import numpy as np

from .beamformer import BeamformerBase


class ConventionalBF(BeamformerBase):
                 
    def __init__(self,array,grid,frequency,c0=343):
        """
        
        ???
        
        Building the steering and weighted steering vectors
        
        """
        
        self.number_microphones = len(array)
        self.number_scan_points = len(grid)
        
        
        # calc_steering
        self.steering, self.weighted = self.calc_steering(
            grid.coordinates,array.coordinates,frequency,c0=343)
        
    
    
    def solve(self,CSM):
        
        # source autopower
        self.A = np.zeros((self.number_scan_points,1), dtype=np.complex128)
        
        for n in range(self.number_scan_points):
            self.A[n,] = np.matmul(
                np.matmul(self.weighted[:,n].conj().T,CSM),
                    self.weighted[:,n],
                )
        
        A_real = np.real(self.A)
        self.level = 10*np.log10(A_real/np.nanmax(A_real))
        
        
        return self.A