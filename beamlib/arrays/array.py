#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Base functions and classes used to build the array

"""

import xml.etree.ElementTree as ET

import numpy as np
import matplotlib.pyplot as plt

class ArrayBase():
        
    def __init__(self,filename=None):
        if filename is not None:
            self.load(filename)
    
    def __call__(self):
        return self.coordinates, self.number_microphones
    
    def __len__(self):
        return self.number_microphones
    
    def plot(self,ax=None):
        """ Function for plotting the array of microphones """
        if ax is None: ax = plt.gca()
        
        microphones_artist = ax.plot(
            self.coordinates[:,0], self.coordinates[:,1],
            marker='.',linestyle='',color='b',
            markerfacecolor='none',
            )
        
        return microphones_artist
        
    def export(self, filename):
        """ Exporting in xml format to be used by acoular library """
        
        header = '<?xml version="1.0" encoding="utf-8"?>\n' + \
                f'<MicArray name="{self.name}">\n'
        with open(filename,'w') as f:
            f.write(header)
            for mic_index, coords in enumerate(self.coordinates):
                f.write(f'\t<pos Name="Point\t{mic_index}" '
                        f'x="{coords[0]:0.6f}" y="{coords[1]:0.6f}" z="{coords[2]:0.6f}"/>\n'
                        )
            f.write('</MicArray>')
    
    def load(self, filename):
        """ Loading array information in xml format """
        
        data = ET.parse(filename)
        root = data.getroot()
        
        self.name = root.attrib['name']
        self.number_microphones = len(root)
        self.coordinates = np.zeros((self.number_microphones,3),)
        
        for m, microphone in enumerate(root):
            self.coordinates[m,:] = \
                [microphone.attrib[dim] for dim in ('x','y','z')]
                
                
def array_response(array,grid,frequency,source,c0=343):
    """ Calculate the array response for a given grid
    
    Used to estimate the beamwidth and the Maximun Sidelobe Level (MSL).
    Formulation from:
    
        Underbrink, James R. (2002). “Aeroacoustic Phased Array Testing in
        Low Speed Wind Tunnels”. Aeroacoustic Measurements. Ed. by
        Thomas J. Mueller. Berlin: Springer. Chap. 3, pp. 98–217.
        ISBN: 3-540-41757-5.

    ARGUMENTS
    ----------
    
        array: array instance
        
        grid: grid instance
        
        frequency: frequency position
        
        source: tuple with the source coordinates
        
        c0: speed of sound in m/s. Optional, default is 343 m/s
    
    RETURNS
    ----------
    
        W: 1D array with the effect of the beamformer on the signal spectrum.
            Format (grid.N,1), complex
    
    """
    
    n_mics = array.number_microphones
    n_grid = grid.N
    
    omega = 2*np.pi*frequency # angular frequency
    
    distance = lambda v1, v2: np.sqrt(np.sum((v1 - v2)**2,axis=1))
    
    # forcing convert to numpy array and copying it to
    # vectorize operations
    source = np.array(source)
    origin = np.sum(array.coordinates,axis=0)
    
    # distance from source to origin (n_grid,3)
    rs = distance(source*np.ones((n_grid,1)),origin*np.ones((n_grid,1)))
    
    # distance from origin to focus points (n_grid,3)
    rp = distance(origin*np.ones((n_grid,1)),grid.coordinates)
    
    # distance from microphones to source (n_mics,3)
    rn = distance(source*np.ones((n_mics,1)),array.coordinates)
    
    # complex array response (n_grid,n_mics), contributions of all mics
    # (on axis 1) are summed later
    W = np.zeros((n_grid,n_mics),dtype=np.complex128)
    
    # loop of focus points
    for index_grid, focus_coords in enumerate(grid.coordinates):
        # distance from microphones to focus point
        rn_ = distance(array.coordinates,focus_coords*np.ones((n_mics,1)))
        W[index_grid,:] = (rs[index_grid]/rn)*np.exp(
            1j*(omega/c0)*(
                (rs[index_grid] - rp[index_grid]) - (rn - rn_)
                )
            )

    W = np.sum(W,axis=1)

    return W