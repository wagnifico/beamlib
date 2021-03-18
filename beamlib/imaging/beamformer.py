#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""


Base class defining methods shared by all the beamforming solvers


"""

import numpy as np

class BeamformerBase():
                 
    def __init__(self):
        pass
    
    
    def plot(self):
        
        # source autopower
        self.A 
        return self.A
    
    
    def calc_steering(self,scan_coords,mic_coords,frequency,c0=343):
        """ Calculating the free-field steering vector at a given frequency
        
        ARGUMENTS
        ----------
        
            scan_coords: numpy array with coordinates of scan points. N by 3
                    array with [x,y,z] coordinates in meters
            mic_coords: numpy array with coordinates of microphones. M by 3
                    array with [x,y,z] coordinates in meters
            frequency: frequency to be analyzed in Hz
            c0: sound speed. Optional, default is 343 m/s
        
        RETURNS
        ----------
        
            e: steering vectors, [M,N] array, each row corresponds to a
               microphone
            w: weighted steering vector
        
        """
        
        N = scan_coords.shape[0]
        M = mic_coords.shape[0]
        
        e = np.zeros( (M,N), dtype=np.complex128 )
        w = e.copy()
        
        for n, scan in enumerate(scan_coords):
            for m, microphone in enumerate(mic_coords):
                r = np.sqrt( np.sum((microphone - scan)**2) )
                e[m,n] = Green_free_field(r,frequency,c0=c0)
        
            # weighted steering vector
            # proportional contribution of each steering vector regarding
            # the sum of the “length” of all steering vectors
            
            # considering all microphones for one scan point
            g = np.expand_dims(e[:,n],1)
            gg_vec = g.conj()*g
            gg_array = gg_vec.T*gg_vec
            # ignoring self influence (same microphone)
            np.fill_diagonal(gg_array,0.0)
            
            sum_steering = np.sum(gg_array)
            
            w[:,n] = e[:,n]/np.sqrt(sum_steering)
        
        return e, w
        
def Green_free_field(r,f,c0=343):
    """ Free field Green function for a monopole, isotropic propagation
    
    ARGUMENTS
    ----------
    
        r: distance from source to microphone
        f: frequency of source in Hz
        c0: sound speed. Optional, default is 343 m/s
        
    RETURNS
    ----------
    
        Green function result
    
    """
    
    return np.exp(-1j*2*np.pi*f*r/c0)/(4*np.pi*r)