#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""


N sources of N frequencies.

    sources: list of tuples with coordinates of the sources [x,y,z]
    frequencies: single value or list indicating the frequency of each source
    amplitudes: single value or list indicating the amplitude of each source.
                Optional, 1.0 (all sources with unitary amplitude) as default
    

"""

import numpy as np

class TonalMonopole():
                 
    def __init__(self,array,sources,frequencies,amplitudes=1.0,c0=343):
        """
        
        ???
        
        """
        
        
        sources = np.array(sources)
        number_sources = sources.shape[0]
        number_microphones = len(array)
        
        
        if type(frequencies) is not list or len(frequencies) == 1:
            frequencies = [frequencies]*number_sources
        if type(amplitudes) is not list or len(amplitudes) == 1:
            amplitudes = [amplitudes]*number_sources
        
        
        # microphones spectral pressure
        signal = np.zeros( (number_microphones,1), dtype=np.complex128 )
    
        # generating the sources signal (spectral)
        for source_index, (source, frequency, amplitude) in enumerate(
                zip(sources,frequencies,amplitudes)):
            for mic_index, microphone in enumerate(array.coordinates):
                # distance from source to microphone
                r = np.sqrt( np.sum( (source - microphone)**2 ) )
                # time delay
                delta_t = r/c0
                # monopole source spectra
                source_pressure = amplitude*np.exp(
                    -1j*2*np.pi*frequency*delta_t)/(4*np.pi*r)
                
                signal[mic_index,] += source_pressure
            
        self.signal = signal
        self.coordinates = sources
    
    
    def __call__(self,):
        return self.signal