#ifndef FKPT2_SYMMETRON_FULL_H
#define FKPT2_SYMMETRON_FULL_H
#include "fkpt2_addon.h"
/* Internal equation diagnostics. Squared comoving momenta in (h/Mpc)^2.
 * pair2[i] = |k_j+k_l|^2, excluding i. Euler source = gamma_n prod(delta).
 * No n! in these symmetrized SPT vertices. */
double fkpt2_symmetron_gamma2(struct cmdline_data *, struct global_data *,
                              double eta, double k12, double k22, double total2);
double fkpt2_symmetron_gamma3(struct cmdline_data *, struct global_data *,
                              double eta, const double k2[3],
                              const double pair2[3], double total2);
#endif
