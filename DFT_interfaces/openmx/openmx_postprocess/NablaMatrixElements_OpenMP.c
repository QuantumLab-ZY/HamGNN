/**********************************************************************
  NablaMatrixElements_OpenMP.c:

    Calc_NabraMatrixElements() of NabraMatrixElements.c for one MPI rank,
    threaded over atoms (build with NABLA=openmp).

    Orbital gradients are kept on the grid for one batch of atoms, one per
    thread, instead of for all atoms. Each matrix element is still summed
    over the grid points in the original order, so its value is the same for
    any number of threads.

***********************************************************************/

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#include "mpi.h"
#include "openmx_common.h"

double Set_dOrbitals_Grid_range(int kind, int axis, int first, int last);

static void *pao_allocate(size_t count, size_t size)
{
  void *memory;
  if (size != 0 && count > SIZE_MAX / size) {
    fprintf(stderr, "PAO gradient allocation size overflow.\n");
    MPI_Abort(mpi_comm_level1, 1);
    exit(EXIT_FAILURE);
  }
  memory = calloc(count == 0 ? 1 : count, size);
  if (memory == NULL) {
    fprintf(stderr, "Insufficient memory for PAO gradient integration.\n");
    MPI_Abort(mpi_comm_level1, 1);
    exit(EXIT_FAILURE);
  }
  return memory;
}

void Calc_NabraMatrixElements(void)
{
  int ranks, rank, atom, local, axis, first, last, batch_size;
  size_t gradient_peak_values = 0;
  double grid_start, grid_stop, integration_stop;
  double grid_seconds = 0.0, integration_seconds = 0.0;
  double **gradients;

  MPI_Comm_size(mpi_comm_level1, &ranks);
  MPI_Comm_rank(mpi_comm_level1, &rank);
  if (ranks != 1 || Matomnum != atomnum) {
    fprintf(stderr, "PAO gradient export requires one MPI rank owning every atom.\n");
    MPI_Abort(mpi_comm_level1, 1);
    exit(EXIT_FAILURE);
  }
  for (atom = 1; atom <= atomnum; atom++) {
    if (G2ID[atom] != rank) {
      fprintf(stderr, "PAO gradient export found a non-local atom.\n");
      MPI_Abort(mpi_comm_level1, 1);
      exit(EXIT_FAILURE);
    }
  }

  gradients = pao_allocate((size_t)Matomnum + 1, sizeof(*gradients));
  MME_allorb = pao_allocate((size_t)atomnum + 1, sizeof(*MME_allorb));
  for (local = 1; local <= Matomnum; local++) {
    int neighbor, i, j;
    int center = M2G[local];
    int orbitals = Spe_Total_CNO[WhatSpecies[center]];
    MME_allorb[center] = pao_allocate(
      (size_t)FNAN[center] + 1, sizeof(*MME_allorb[center]));
    for (neighbor = 0; neighbor <= FNAN[center]; neighbor++) {
      int other = natn[center][neighbor];
      int other_orbitals = Spe_Total_CNO[WhatSpecies[other]];
      MME_allorb[center][neighbor] = pao_allocate(
        orbitals, sizeof(*MME_allorb[center][neighbor]));
      for (i = 0; i < orbitals; i++) {
        MME_allorb[center][neighbor][i] = pao_allocate(
          other_orbitals, sizeof(*MME_allorb[center][neighbor][i]));
        for (j = 0; j < other_orbitals; j++) {
          MME_allorb[center][neighbor][i][j] = pao_allocate(3, sizeof(double));
        }
      }
    }
  }

  batch_size = omp_get_max_threads();
  if (batch_size > Matomnum) batch_size = Matomnum;
  dtime(&grid_start);
  /* Neighbours outside each batch need the reference normal-grid evaluator. */
  Set_dOrbitals_Grid_xyz(Global_Cnt_kind, 0);
  dtime(&grid_stop);
  grid_seconds += grid_stop - grid_start;
  for (first = 1; first <= Matomnum; first += batch_size) {
    size_t batch_values = 0;
    last = first + batch_size - 1;
    if (last > Matomnum) last = Matomnum;
    for (local = first; local <= last; local++) {
      int center = M2G[local];
      size_t values = (size_t)GridN_Atom[center]
        * (size_t)Spe_Total_CNO[WhatSpecies[center]];
      gradients[local] = pao_allocate(values, 3 * sizeof(double));
      batch_values += 3 * values;
    }
    if (batch_values > gradient_peak_values) gradient_peak_values = batch_values;
    dtime(&grid_start);
    for (axis = 1; axis <= 3; axis++) {
      Set_dOrbitals_Grid_range(Global_Cnt_kind, axis, first, last);
      #pragma omp parallel for schedule(static)
      for (local = first; local <= last; local++) {
        int point, i;
        int center = M2G[local];
        int orbitals = Spe_Total_CNO[WhatSpecies[center]];
        size_t count = (size_t)GridN_Atom[center] * (size_t)orbitals;
        double *target = gradients[local] + (size_t)(axis - 1) * count;
        for (point = 0; point < GridN_Atom[center]; point++) {
          for (i = 0; i < orbitals; i++) {
            target[(size_t)point * orbitals + i] = Orbs_Grid[local][point][i];
          }
        }
      }
    }
    Set_dOrbitals_Grid_range(Global_Cnt_kind, 0, first, last);
    dtime(&grid_stop);
    grid_seconds += grid_stop - grid_start;

    #pragma omp parallel for schedule(dynamic, 1)
    for (local = first; local <= last; local++) {
      int neighbor;
      int center = M2G[local];
      int orbitals = Spe_Total_CNO[WhatSpecies[center]];
      size_t count = (size_t)GridN_Atom[center] * (size_t)orbitals;
      const double *gx = gradients[local];
      const double *gy = gx + count;
      const double *gz = gy + count;
      double started, stopped;
      dtime(&started);
      for (neighbor = 0; neighbor <= FNAN[center]; neighbor++) {
        int point, i, j;
        int other = natn[center][neighbor];
        int other_local = F_G2M[other];
        int other_orbitals = Spe_Total_CNO[WhatSpecies[other]];
        size_t entries = (size_t)orbitals * other_orbitals;
        double sx[entries], sy[entries], sz[entries];
        double values[other_orbitals];
        for (i = 0; i < orbitals; i++) {
          for (j = 0; j < other_orbitals; j++) {
            size_t index = (size_t)i * other_orbitals + j;
            sx[index] = sy[index] = sz[index] = 0.0;
          }
        }
        /* Keep each pair's original grid reduction order across threads. */
        for (point = 0; point < NumOLG[local][neighbor]; point++) {
          int left = GListTAtoms1[local][neighbor][point];
          int right = GListTAtoms2[local][neighbor][point];
          for (j = 0; j < other_orbitals; j++) {
            values[j] = Orbs_Grid[other_local][right][j];
          }
          for (i = 0; i < orbitals; i++) {
            size_t position = (size_t)left * orbitals + i;
            double x = gx[position], y = gy[position], z = gz[position];
            size_t row = (size_t)i * other_orbitals;
            #pragma omp simd
            for (j = 0; j < other_orbitals; j++) {
              sx[row + j] += x * values[j];
              sy[row + j] += y * values[j];
              sz[row + j] += z * values[j];
            }
          }
        }
        for (i = 0; i < orbitals; i++) {
          for (j = 0; j < other_orbitals; j++) {
            size_t index = (size_t)i * other_orbitals + j;
            MME_allorb[center][neighbor][i][j][0] = sx[index] * GridVol;
            MME_allorb[center][neighbor][i][j][1] = sy[index] * GridVol;
            MME_allorb[center][neighbor][i][j][2] = sz[index] * GridVol;
          }
        }
      }
      dtime(&stopped);
      time_per_atom[center] += stopped - started;
    }
    dtime(&integration_stop);
    integration_seconds += integration_stop - grid_stop;
    for (local = first; local <= last; local++) {
      free(gradients[local]);
      gradients[local] = NULL;
    }
  }
  free(gradients);
#ifdef HAMGNN_PHASE_TIMINGS
  printf("HAMGNN_GRADIENT {\"grid_wall_s\":%.9f,"
         "\"integration_wall_s\":%.9f,\"gradient_bytes\":%zu,"
         "\"omp_max_threads\":%d}\n",
         grid_seconds, integration_seconds,
         gradient_peak_values * sizeof(double), omp_get_max_threads());
  fflush(stdout);
#endif
}
