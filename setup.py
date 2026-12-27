"""Builds finished programs:  python setup.py build_apps"""

import os
import numpy
from setuptools import setup

# NumPy loads some parts from C later on - so name all modules explicitly
numpy_dir, module = os.path.dirname(numpy.__file__), []
for o, _, files in os.walk(numpy_dir):
    rel = os.path.relpath(o, os.path.dirname(numpy_dir)).replace(os.sep, '.')
    if any(x in rel for x in ('tests', 'f2py', 'testing', 'distutils', '_pyinstaller', '_examples')):
        continue
    module += [
        rel + '.' + d[:-3] for d in files if d.endswith('.py') and d not in ('__init__.py', 'conftest.py', 'setup.py')
    ]

setup(
    name='KronosKorridor',
    version='4.6',
    options={
        'build_apps': {
            'gui_apps': {'KronosKorridor': 'main.py'},
            'include_patterns': ['data/*', 'data/levels/*', '*.md', 'docs/*', 'LICENSE*'],
            'platforms': ['win_amd64'],
            'plugins': ['pandagl', 'p3openal_audio'],
            'include_modules': {'*': ['numpy'] + module},
            'exclude_modules': {'*': ['numpy.f2py*', 'numpy.testing*', 'bpy', 'PIL']},
            'log_filename': '$USER_APPDATA/KronosKorridor/log.txt',
            'log_append': False,
        }
    },
)
