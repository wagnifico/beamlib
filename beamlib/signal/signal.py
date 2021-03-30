#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Base functions and classes used by the signal generation scripts

"""

import numpy as np
import scipy.signal

import matplotlib.pyplot as plt

class SignalBase():
    
    def __init__(self,array,sources,amplitudes=1.0,c0=343,rho0=1.225,
                 data=None,**kwargs):
        """ Initiaing and calling the signal generation methods
        
        ARGUMENTS
        ----------
        
            array: Array class containing the position of the microphones
            sources: list of tuples with the position of the sources in
                     meter in form [x,y,z]
            amplitudes: list with the amplitudes of each source. If 
                        single value, all sources will be given the same
                        amplitude. Default is 1.0.
            c0: sound speed in m/s. Optional, default is 343 m/s.
            rho0: fluid density in kg/m3. Optional, default is 1.225 kg/m3.
            data: array with the sound generated. If defined, data is not 
                  recalculated. This allows to create a dummy Signal class
                  from recorded or previously generated signals.
                  Optional is None (data is generated)
            **kwargs: arguments passed to each specific class
        
        RETURNS
        ----------
        
            ##none##
        
        """
        
        self.coordinates = np.array(sources)
        self.number_sources = self.coordinates.shape[0]
        
        self.number_microphones = len(array)
        self.array = array
        
        if type(amplitudes) is not list or len(amplitudes) == 1:
            amplitudes = [amplitudes]*self.number_sources
        self.amplitudes = amplitudes
        
        self.c0 = c0
        self.rho0 = rho0
        
        # call the method for calculating the signals
        if data is None:
            self._generate(**kwargs)
        else:
            self.signal = data
            # use the kwargs variables to set the remaining attributes
            # defined in the case of a default signal generation
            for key, value in kwargs.items():
                setattr(self,key,value)
    
    
    def calc_CSM(self,frequency=None,nfft=None):
        """ Calculate the cross-spectral matrix (CSM)
        
        It considers the attribute `domain` to performe the calculation
        considering a signal that is already in the spectral domain
        (freq) or in the time domain (time).
        
        
        ARGUMENTS
        ----------
        
            frequency: selected frequency for the calculation of the
                       CSM. If not directly present in the list of
                       calculated frequencies, closest value is selected
            nfft: number of points used in the  cross power spectra.
                  Only used for time signals.
        
        RETURNS
        ----------
        
            the CSM
        
        """
        
        if self.domain == 'freq':
            # calculate the cross-spectral matrix
            self.CSM = np.matmul(self.signal,self.signal.conj().T)
        else:
            # selecting the frequency of interest
            freq_bins = np.fft.fftfreq(nfft)*self.sampling_frequency
            index_freq = np.argmin(np.abs(frequency - freq_bins))
            
            # calculating the CSM
            # TODO: this calculation takes a lot of time! one must optimize
            #       and remove the loops
            print('\nCalculating the CSM matrix from a time signal...')
            self.CSM = np.zeros(
                (self.number_microphones,self.number_microphones),
                dtype=np.complex128)
            
            for mic_1 in range(self.number_microphones):
                
                if mic_1 % 10 == 0:
                    print(f'\t microphone {mic_1}/{self.number_microphones-1}')
                
                for mic_2 in range(self.number_microphones):
                    _, CSD = scipy.signal.csd(
                        self.signal[mic_1,:],
                        self.signal[mic_2,:],
                        fs=self.sampling_frequency,
                        window='hanning', 
                        noverlap=int(0.9*nfft),
                        nperseg=nfft,
                        return_onesided=True,
                        scaling='spectrum',
                        average='mean')
                    # extracting only one frequency
                    self.CSM[mic_1,mic_2] = CSD[index_freq]
            print('Done.')
        
        return self.CSM
    
    
    def update(self,new_sources,**kwargs):
        """ Recalculate signals for different sources. """
        
        self.coordinates = np.array(new_sources)
        self.number_sources = self.coordinates.shape[0]
        
        self._generate(**kwargs)
    
    
    def plot(self,ax=None):
        """ Function for plotting the sources positions. """
        if ax is None: ax = plt.gca()
        
        microphones_artist = ax.plot(
            self.coordinates[:,0], self.coordinates[:,1],
            marker='x',linestyle='',color='g',
            linewidth=1.5,
            markerfacecolor='none',
            )
        
        return microphones_artist
    