"""
Interfaces for ABACUS DFT software.

This module provides tools for:
    - Converting POSCAR files to ABACUS input format
    - Generating graphs from ABACUS calculations
    - Predicting scalar real-space Hamiltonians from raw cases or H0/S0 exports

Main Scripts:
    - poscar2abacus: Convert structure files to ABACUS format
    - graph_data_gen_abacus: Generate graph data from ABACUS outputs
    - read_abacus: Read ABACUS Hamiltonian files
    - build_graph_from_coordinates: Build graph directly from coordinates
    - hamgnn_memory: Run H0Lite and HamGNN without intermediate CSR or graph files
    - hamgnn_from_abacus: Load a model and predict from existing H0/S0 files

The abacus_H0_export directory contains the standalone H0Lite source distribution.
"""
