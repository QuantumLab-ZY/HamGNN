'''
Descripttion: 
version: 
Author: Yang Zhong
Date: 2024-10-29 21:19:36
LastEditors: Yang Zhong
LastEditTime: 2025-09-24 00:15:49
'''

import os.path
import codecs
from setuptools import setup, find_packages


setup(
    name="HamGNN",
    version='2.3.0',
    description="Hamiltonian prediction via Graph Neural Network",
    download_url="",
    author="Yang Zhong",
    python_requires=">=3.9",
    # The Uni-HamGNN scripts are installed as they are, in hamgnn/uni_hamgnn.
    packages=find_packages() + ['hamgnn.uni_hamgnn'],
    package_dir={'hamgnn.uni_hamgnn': 'Uni-HamGNN'},
    package_data={
        '': ['*.npz', '*.json'],
        'hamgnn.uni_hamgnn': ['Input.yaml'],
        # Sources for DFT_interfaces.openmx.build_postprocess, which has the
        # same patterns. The prebuilt programs next to them are left out.
        'DFT_interfaces.openmx': [
            'openmx_postprocess/makefile',
            'openmx_postprocess/*.c',
            'openmx_postprocess/*.h',
            'openmx_postprocess/*.f90',
            'openmx_postprocess/elpa-2018.05.001/*.F90',
            'openmx_postprocess/elpa-2018.05.001/*.h',
        ],
    },
    entry_points={
        "console_scripts": [
            "HamGNN2.0 = hamgnn.main:HamGNN",
            "band_cal = DFT_interfaces.openmx.band_cal:main",
            "graph_data_gen = DFT_interfaces.openmx.graph_data_gen:main",
            "poscar2openmx = DFT_interfaces.openmx.poscar2openmx:main",
            "build_openmx_postprocess = DFT_interfaces.openmx.build_postprocess:main"
        ]
    },
    install_requires=[
        "numpy",
        "torch",
        "lightning>=2.5,<2.6",
        "torch_geometric",
        "e3nn",
        "pymatgen",
        "tqdm",
        "tensorboard",
        "natsort",
        "numba",
        "lmdb"
    ],
    license="MIT",
    license_files=["LICENSE"],
    zip_safe=False,
)
