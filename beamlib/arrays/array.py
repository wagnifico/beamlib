#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Base functions and classes used to build the array

"""

import matplotlib.pyplot as plt

class ArrayBase():
        
    def __init__(self):
        pass
    
    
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
                        f'x="{coords[0]:0.3f}" y="{coords[1]:0.3f}" z="{coords[2]:0.3f}"/>\n'
                        )
            f.write('</MicArray>')