/**********************************************************************
  Dump_NablaMatrixElements.c:

    Writes < nabla orbital i | orbital j > (1/Bohr) and < orbital i | orbital j >
    in double precision for every pair of overlapping atoms.

    File layout (native byte order, no padding):
      char[8] "NABLA2", int32 version (2), int32 atoms, int64 records
      per record: int32 atom_i, atom_j, Rx, Ry, Rz, orbital_i, orbital_j
                  double gradient[3], overlap
    Atoms and orbitals count from 0; R is the lattice translation of atom_j.

***********************************************************************/

#include <stdint.h>
#include <stdio.h>

#include "mpi.h"
#include "openmx_common.h"

void Dump_NablaMatrixElements(const char *path)
{
  int myid;
  int Gc_AN, Mc_AN, h_AN, Gh_AN, Cwan, Hwan;
  int i, j, tno0, tno1, Rn;
  int32_t version = 2;
  int32_t atoms = atomnum;
  int64_t records = 0;
  const char magic[8] = {'N', 'A', 'B', 'L', 'A', '2', '\0', '\0'};
  FILE *stream;

  MPI_Comm_rank(mpi_comm_level1, &myid);
  if (myid != Host_ID) {
    return;
  }

  for (Gc_AN = 1; Gc_AN <= atomnum; Gc_AN++) {
    if (G2ID[Gc_AN] != Host_ID) {
      fprintf(stderr, "PAO gradient/overlap export requires one MPI rank.\n");
      MPI_Abort(mpi_comm_level1, 1);
    }
    Cwan = WhatSpecies[Gc_AN];
    tno0 = Spe_Total_CNO[Cwan];
    for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
      Gh_AN = natn[Gc_AN][h_AN];
      Hwan = WhatSpecies[Gh_AN];
      tno1 = Spe_Total_CNO[Hwan];
      records += (int64_t)tno0 * (int64_t)tno1;
    }
  }

  stream = fopen(path, "wb");
  if (stream == NULL) {
    fprintf(stderr, "Could not open %s for writing.\n", path);
    MPI_Abort(mpi_comm_level1, 1);
  }

  fwrite(magic, sizeof(char), 8, stream);
  fwrite(&version, sizeof(int32_t), 1, stream);
  fwrite(&atoms, sizeof(int32_t), 1, stream);
  fwrite(&records, sizeof(int64_t), 1, stream);

  for (Gc_AN = 1; Gc_AN <= atomnum; Gc_AN++) {
    Mc_AN = F_G2M[Gc_AN];
    Cwan = WhatSpecies[Gc_AN];
    tno0 = Spe_Total_CNO[Cwan];
    for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
      int32_t atom_i = Gc_AN - 1;
      int32_t atom_j;
      int32_t tx, ty, tz;

      Gh_AN = natn[Gc_AN][h_AN];
      Hwan = WhatSpecies[Gh_AN];
      tno1 = Spe_Total_CNO[Hwan];
      Rn = ncn[Gc_AN][h_AN];
      atom_j = Gh_AN - 1;
      tx = atv_ijk[Rn][1];
      ty = atv_ijk[Rn][2];
      tz = atv_ijk[Rn][3];

      for (i = 0; i < tno0; i++) {
        for (j = 0; j < tno1; j++) {
          int32_t orbital_i = i;
          int32_t orbital_j = j;
          double gradient[3];
          double overlap = Cnt_switch == 0
            ? OLP[0][Mc_AN][h_AN][i][j]
            : CntOLP[0][Mc_AN][h_AN][i][j];

          gradient[0] = MME_allorb[Gc_AN][h_AN][i][j][0];
          gradient[1] = MME_allorb[Gc_AN][h_AN][i][j][1];
          gradient[2] = MME_allorb[Gc_AN][h_AN][i][j][2];

          fwrite(&atom_i, sizeof(int32_t), 1, stream);
          fwrite(&atom_j, sizeof(int32_t), 1, stream);
          fwrite(&tx, sizeof(int32_t), 1, stream);
          fwrite(&ty, sizeof(int32_t), 1, stream);
          fwrite(&tz, sizeof(int32_t), 1, stream);
          fwrite(&orbital_i, sizeof(int32_t), 1, stream);
          fwrite(&orbital_j, sizeof(int32_t), 1, stream);
          fwrite(gradient, sizeof(double), 3, stream);
          fwrite(&overlap, sizeof(double), 1, stream);
        }
      }
    }
  }

  if (ferror(stream) || fclose(stream) != 0) {
    fprintf(stderr, "Could not write %s completely.\n", path);
    MPI_Abort(mpi_comm_level1, 1);
  }
  printf(" Wrote PAO gradient and overlap matrices to %s\n", path);
  fflush(stdout);
}
