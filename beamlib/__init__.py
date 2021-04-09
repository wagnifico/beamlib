#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
"""

from .arrays import __init__

from .grid import __init__

from .imaging import __init__

from .signal import __init__

from .visualize import __init__



import os
from multiprocessing import current_process

def check_version():
    is_main = current_process().name == 'MainProcess' 
    if is_main:
        VERSION = os.popen(
            'git --git-dir={:}/../.git describe --tags'.format(
                os.path.dirname(__file__))
                ).read()
        # displays deconvnetlib's version on the terminal
        print(f'\nBeamlib version: {VERSION}')
