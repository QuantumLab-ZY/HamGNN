"""The gradient kernel and the nabla.bin writer, compiled against small stubs."""

import os
import shutil
import struct
import subprocess

import numpy as np
import pytest

from DFT_interfaces.openmx.build_postprocess import SOURCES

RECORD = np.dtype(
    [
        *((name, "i4") for name in ("atom_i", "atom_j", "Rx", "Ry", "Rz", "i", "j")),
        ("gradient", "f8", 3),
        ("overlap", "f8"),
    ]
)


def beside_stubs(directory, name):
    """Copy a source file next to the stub headers, away from the real ones."""
    return str(shutil.copy(SOURCES / name, directory))


@pytest.fixture(params=["float", "double"])
def kernel_driver(tmp_path, request):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("C compiler is unavailable")
    (tmp_path / "mpi.h").write_text(
        "int MPI_Comm_size(int,int*); int MPI_Comm_rank(int,int*); "
        "int MPI_Abort(int,int);\n"
    )
    (tmp_path / "openmx_common.h").write_text(
        "#pragma once\n"
        "extern int Matomnum, atomnum, Host_ID, Cnt_switch, Global_Cnt_kind;\n"
        "extern int mpi_comm_level1, *M2G, *F_G2M, *G2ID, *WhatSpecies;\n"
        "extern int *Spe_Total_CNO, *FNAN, *GridN_Atom;\n"
        "extern int **natn, **ncn, **atv_ijk, **NumOLG;\n"
        "extern int ***GListTAtoms1, ***GListTAtoms2;\n"
        f"extern {request.param} ***Orbs_Grid;\n"
        "extern double *****MME_allorb, *****OLP, *****CntOLP;\n"
        "extern double GridVol, *time_per_atom;\n"
        "void dtime(double *); double Set_dOrbitals_Grid_xyz(int,int);\n"
    )
    driver = r"""
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include "openmx_common.h"
int Matomnum=2,atomnum=2,Host_ID=0,Cnt_switch=0,Global_Cnt_kind=0;
int mpi_comm_level1=0,ranks=1,evaluated_atoms=0;
int local_map[]={0,2,1},global_map[]={0,2,1},owners[]={0,0,0};
int species[]={0,0,1},orbitals[]={2,3},fan[]={0,2,1},grids[]={0,3,4};
int *M2G=local_map,*F_G2M=global_map,*G2ID=owners,*WhatSpecies=species;
int *Spe_Total_CNO=orbitals,*FNAN=fan,*GridN_Atom=grids;
int links1[]={1,2,2},links2[]={2,1},*links[]={NULL,links1,links2};
int shifts1[]={0,0,1},shifts2[]={0,0},*shifts[]={NULL,shifts1,shifts2};
int shift0[]={0,0,0,0},shift1[]={0,1,0,0},*translations[]={shift0,shift1};
int **natn=links,**ncn=shifts,**atv_ijk=translations,**NumOLG;
int ***GListTAtoms1,***GListTAtoms2;
TYPE ***Orbs_Grid;
double *****MME_allorb,*****OLP,*****CntOLP,GridVol=0.125;
double times[]={0,0,0},*time_per_atom=times;
int MPI_Comm_size(int c,int *n) { *n=ranks; return 0; }
int MPI_Comm_rank(int c,int *n) { *n=0; return 0; }
int MPI_Abort(int c,int n) { exit(n); return n; }
void dtime(double *value) { *value=omp_get_wtime(); }
double Set_dOrbitals_Grid_range(int kind,int axis,int first,int last) {
  int m,p,i;
  for(m=first;m<=last;m++) {
    evaluated_atoms++;
    int g=M2G[m],n=Spe_Total_CNO[WhatSpecies[g]];
    for(p=0;p<GridN_Atom[g];p++) for(i=0;i<n;i++)
      Orbs_Grid[m][p][i]=(TYPE)(
        axis==0 ? (g*16+p*4+i)/31.0 : (axis*5+g*3+p*2+i)/17.0);
  }
  return 0;
}
double Set_dOrbitals_Grid_xyz(int kind,int axis) {
  return Set_dOrbitals_Grid_range(kind,axis,1,2);
}
void Calc_NabraMatrixElements(void);
void Dump_NablaMatrixElements(const char *);
int main(int argc,char **argv) {
  int m,h,i,j,p;
  omp_set_num_threads(atoi(argv[2]));
  ranks=atoi(argv[3]);
  Orbs_Grid=calloc(3,sizeof(*Orbs_Grid));
  NumOLG=calloc(3,sizeof(*NumOLG));
  GListTAtoms1=calloc(3,sizeof(*GListTAtoms1));
  GListTAtoms2=calloc(3,sizeof(*GListTAtoms2));
  OLP=calloc(1,sizeof(*OLP)); OLP[0]=calloc(3,sizeof(*OLP[0]));
  for(m=1;m<=2;m++) {
    int g=M2G[m],n=Spe_Total_CNO[WhatSpecies[g]];
    Orbs_Grid[m]=calloc(GridN_Atom[g],sizeof(*Orbs_Grid[m]));
    for(p=0;p<GridN_Atom[g];p++)
      Orbs_Grid[m][p]=calloc(n,sizeof(TYPE));
    NumOLG[m]=calloc(FNAN[g]+1,sizeof(*NumOLG[m]));
    GListTAtoms1[m]=calloc(FNAN[g]+1,sizeof(*GListTAtoms1[m]));
    GListTAtoms2[m]=calloc(FNAN[g]+1,sizeof(*GListTAtoms2[m]));
    OLP[0][m]=calloc(FNAN[g]+1,sizeof(*OLP[0][m]));
    for(h=0;h<=FNAN[g];h++) {
      int other=natn[g][h],no=Spe_Total_CNO[WhatSpecies[other]];
      int count=(g==1 && h==2) ? 0 : 3;
      NumOLG[m][h]=count;
      GListTAtoms1[m][h]=calloc(count,sizeof(int));
      GListTAtoms2[m][h]=calloc(count,sizeof(int));
      for(p=0;p<count;p++) {
        GListTAtoms1[m][h][p]=p%GridN_Atom[g];
        GListTAtoms2[m][h][p]=(2-p)%GridN_Atom[other];
      }
      OLP[0][m][h]=calloc(n,sizeof(*OLP[0][m][h]));
      for(i=0;i<n;i++) {
        OLP[0][m][h][i]=calloc(no,sizeof(double));
        for(j=0;j<no;j++) OLP[0][m][h][i][j]=0.1;
      }
    }
  }
  Calc_NabraMatrixElements();
  Dump_NablaMatrixElements(argv[1]);
  printf("evaluated_atoms=%d\n",evaluated_atoms);
  return 0;
}
""".replace("TYPE", request.param)
    (tmp_path / "driver.c").write_text(driver)
    executable = tmp_path / "kernel"
    subprocess.run(
        [
            compiler,
            "-std=c99",
            "-O2",
            "-fopenmp",
            "-I",
            str(tmp_path),
            str(tmp_path / "driver.c"),
            beside_stubs(tmp_path, "NablaMatrixElements_OpenMP.c"),
            beside_stubs(tmp_path, "Dump_NablaMatrixElements.c"),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return executable, np.float32 if request.param == "float" else np.float64


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_parallel_gradient_preserves_periodic_pair_reductions(
    tmp_path, kernel_driver, threads
):
    executable, dtype = kernel_driver
    output = tmp_path / "nabla.bin"
    result = subprocess.run(
        [str(executable), str(output), str(threads), "1"],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_DYNAMIC": "FALSE"},
    )
    assert "evaluated_atoms=10" in result.stdout
    records = np.fromfile(output, dtype=RECORD, offset=24)
    expected = []
    for atom, links in [(1, [1, 2, 2]), (2, [2, 1])]:
        for h, other in enumerate(links):
            for i in range(2 if atom == 1 else 3):
                for j in range(2 if other == 1 else 3):
                    gradient = []
                    for axis in (1, 2, 3):
                        value = 0.0
                        for point in range(0 if atom == 1 and h == 2 else 3):
                            left = float(
                                dtype((axis * 5 + atom * 3 + point * 2 + i) / 17)
                            )
                            right = float(
                                dtype((other * 16 + (2 - point) * 4 + j) / 31)
                            )
                            value += left * right
                        gradient.append(value * 0.125)
                    expected.append(gradient)
    np.testing.assert_array_equal(records["gradient"], expected)


def test_parallel_gradient_refuses_distributed_export(tmp_path, kernel_driver):
    executable, _ = kernel_driver
    result = subprocess.run(
        [str(executable), str(tmp_path / "nabla.bin"), "2", "2"],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "one MPI rank" in result.stderr


@pytest.mark.parametrize("contracted", [False, True])
def test_native_writer_retains_double_precision_overlap(tmp_path, contracted):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("C compiler is unavailable")
    (tmp_path / "mpi.h").write_text(
        "#pragma once\nint MPI_Comm_rank(int, int *);\nint MPI_Abort(int, int);\n"
    )
    (tmp_path / "openmx_common.h").write_text(
        "#pragma once\n"
        "extern int atomnum, Host_ID, Cnt_switch, mpi_comm_level1;\n"
        "extern int *WhatSpecies, *Spe_Total_CNO, *FNAN, *F_G2M, *G2ID;\n"
        "extern int **natn, **ncn, **atv_ijk;\n"
        "extern double *****OLP, *****CntOLP, *****MME_allorb;\n"
    )
    writer = beside_stubs(tmp_path, "Dump_NablaMatrixElements.c")
    source = tmp_path / "driver.c"
    source.write_text(
        r"""
#include <stdlib.h>
#include "mpi.h"
#include "openmx_common.h"
int atomnum = 1, Host_ID = 0, Cnt_switch = 0, mpi_comm_level1 = 0;
int species[] = {0, 0}, counts[] = {1}, fan[] = {0, 0};
int mapping[] = {0, 1}, owners[] = {0, 0};
int *WhatSpecies = species, *Spe_Total_CNO = counts, *FNAN = fan;
int *F_G2M = mapping, *G2ID = owners;
int neighbor[] = {1}, shift[] = {0}, translation[] = {0, 0, 0, 0};
int *neighbors[] = {NULL, neighbor}, *shifts[] = {NULL, shift};
int *translations[] = {translation};
int **natn = neighbors, **ncn = shifts, **atv_ijk = translations;
double s = 1.0000000001234568, cs = 1.0000000002469136;
double *s_i[] = {&s}, **s_h[] = {s_i}, ***s_atoms[] = {NULL, s_h};
double ****s_components[] = {s_atoms};
double *****OLP = s_components;
double *cs_i[] = {&cs}, **cs_h[] = {cs_i}, ***cs_atoms[] = {NULL, cs_h};
double ****cs_components[] = {cs_atoms};
double *****CntOLP = cs_components;
double gradient[] = {1, 2, 3};
double *g_j[] = {gradient}, **g_i[] = {g_j}, ***g_h[] = {g_i};
double ****g_atoms[] = {NULL, g_h};
double *****MME_allorb = g_atoms;
int MPI_Comm_rank(int communicator, int *rank) { *rank = 0; return 0; }
int MPI_Abort(int communicator, int status) { exit(status); return status; }
"""
        + f'\n#include "{writer}"\n'
        + """
int main(int argc, char **argv) {
  Cnt_switch = argc > 2;
  Dump_NablaMatrixElements(argv[1]);
  return 0;
}
"""
    )
    executable = tmp_path / "writer"
    subprocess.run(
        [compiler, "-std=c99", "-I", str(tmp_path), str(source), "-o", str(executable)],
        check=True,
        capture_output=True,
        text=True,
    )
    output = tmp_path / "nabla.bin"
    subprocess.run(
        [str(executable), str(output), *(["contracted"] if contracted else [])],
        check=True,
        capture_output=True,
        text=True,
    )
    values = struct.unpack("<8siiq7i4d", output.read_bytes())
    assert values[:4] == (b"NABLA2\0\0", 2, 1, 1)
    assert values[-4:-1] == (1, 2, 3)
    assert values[-1] == (1.0000000002469136 if contracted else 1.0000000001234568)
    # A full disk must not leave a truncated file that looks complete.
    if os.path.exists("/dev/full"):
        full = subprocess.run(
            [str(executable), "/dev/full"], capture_output=True, text=True
        )
        assert full.returncode != 0 and "completely" in full.stderr
