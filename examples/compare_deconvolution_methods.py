#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Script comparing different deconvolution methods. Consider a synthetic signal
with non-coherent monopoles as sources.

"""

import sys

import numpy as np

sys.path.append('./../')
import beamlib

if __name__ == '__main__':
    
    # Defining the microphone array
    # Underbrink with 65 microphones, placed at 1.2 meters from
    # the focal plan
    array = beamlib.arrays.Underbrink(
        Na=8, Nm=8, v=5*np.pi/16, r0=0.1, rmax=0.5,
        array_center=[0,0], z=1.2, center_mic=True,
        )
    
    # Defining the the scanning grid
    # Uniform square mesh, from -0.5 to 0.5 with 15 points on each side
    grid = beamlib.scan.Uniform(
        n=15,x=[-0.5,0.5],y=[-0.5,0.5],z=0.0)
    
    # reproducing the source distribution as in Figure 12 of
    # Xu et al. 2021
    sources = [[  grid.x[0], grid.y[-1],  .0],
               [  grid.x[4],  grid.y[0],  .0],
               [  grid.x[7],  grid.y[0],  .0],
               [  grid.x[9],  grid.y[3],  .0],
               [ grid.x[-2],  grid.y[2],  .0],
               [ grid.x[-1],  grid.y[1],  .0]]
    
    
    # uncoherent sources of constant amplitude
    sound = beamlib.signal.UncoherentMonopole(
        array,sources,amplitudes=1.0,
        )
    # calculate cross-spectral matrix (CSM)
    sound.calc_CSM(nfft=512,frequency=2000)
    
    
    # Selecting the beamforming technique to be used
    # the necessary vectors (such as the steering vetors) are calculated on
    # instancing, so its is not necessary to recalculate when considering
    # different signals associated with the same microphone array and
    # scan points
    
    method_args = dict(array=array,grid=grid,frequency=2000)
    
    for method in [
            beamlib.imaging.ConventionalBF(**method_args),
            beamlib.imaging.DAMAS(**method_args),
            beamlib.imaging.CLEAN_PSF(**method_args),
            beamlib.imaging.CLEAN_SC(**method_args),
            ]:
        # performing the beamforming calculation
        beamforming_map = method.solve(sound.CSM)
    
        # plotting the result
        fig, ax, mappable = beamlib.visualize.surface.plot_grid(
            grid.x,grid.y,method.level)
        cbar = beamlib.visualize.surface.add_colorbar(
            fig, mappable, label=r'$\Delta$ source power, dB')
        
        # plotting the array of microphones
        array.plot()
        sound.plot()
        # defining the colomap/colorbar limits
        mappable.set_clim([-15,0])
    