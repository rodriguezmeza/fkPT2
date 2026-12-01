#ifndef FKPT2_ADDON_H
#define FKPT2_ADDON_H

#include "globaldefs.h"
#include "fkpt2.h"

struct fkpt2_model_option {
    const char *name;
    real default_value;
};

/* Symmetrized Eulerian kernels, with velocity divided by f(0, zout).
 * The third-order callback returns F3/G3(k,p,-p) and F2/G2(k,-p). */
struct fkpt2_kernels2 { real F2, G2; };
struct fkpt2_kernels3 { real F3, G3, F2minus, G2minus; };

struct fkpt2_gravity_model {
    const char *name;
    const char *description;
    /* Unspecified hooks use the built-in LCDM implementation. */
    struct fkpt2_gravity_hooks hooks;
    /* Values in gd->model_options follow the order of this array. */
    const struct fkpt2_model_option *options;
    size_t option_count;
    /* Optional initialization. Set cmd->error_message and return FAILURE on error. */
    int (*initialize)(struct cmdline_data *cmd, struct global_data *gd);
    /* Opt in if growth hooks can run concurrently with private copies of gd.
     * cmd and all pointed-to run and model state must be treated as read-only. */
    bool parallel_growth;
    /* Optional fit for f(k, eta) / f_LCDM(eta) in a flat LCDM background. */
    real (*growth_rate_ratio)(const struct cmdline_data *, const struct global_data *,
                              real eta, real k);
    /* Keep the scale-dependent rates but use EdS coefficients in the loop kernels. */
    bool eds_loop_kernels;
    /* Integrate the velocity variance separately for the no-wiggle spectrum. */
    bool separate_velocity_dispersion;
    /* Use LCDM time-dependent nonlinear coefficients with this model's growth,
     * and exact k=0 growth for spectrum normalization and f0. This describes
     * an explicit fk approximation, rather than full MG kernels. */
    bool lcdm_loop_kernels;
    /* Optional eta at which an ODE step must end before continuing.
     * Values outside the integration interval are ignored. Must be read-only. */
    real (*integration_breakpoint)(const struct cmdline_data *, const struct global_data *);
    /* Full one-loop path. Prepare once before parallel loop quadrature.
     * Callbacks must treat shared pointed-to state as read-only. */
    void (*prepare_kernels)(struct cmdline_data *, struct global_data *);
    struct fkpt2_kernels2 (*kernels2)(struct cmdline_data *, struct global_data *,
                                     real k1, real k2, real cosine);
    struct fkpt2_kernels3 (*kernels3)(struct cmdline_data *, struct global_data *,
                                     real k, real p, real cosine);
    bool exact_zero_growth;
};

struct fkpt2_table_producer {
    int (*enabled)(const struct cmdline_data *);
    int (*validate)(struct cmdline_data *);
    int (*compute)(struct cmdline_data *, struct global_data *, fkpt2_result *);
};

struct fkpt2_addon {
    const char *name;
    const struct fkpt2_gravity_model *model;
    /* Optional scalar diagnostic, keyed by the addon name. */
    int (*analyze)(const fkpt2_result *result, double *value, char *error);
    const struct fkpt2_table_producer *tables;
    /* Supply run-owned arrays in h units and synchronize the input cosmology. */
    int (*linear_spectrum)(struct cmdline_data *, const double **k, const double **power,
                           size_t *count);
};

/* Add an owned row-major table. Name and column labels must have static storage. */
double *fkpt2_alloc_addon_table(fkpt2_result *result, const char *name, size_t rows,
                               size_t columns, const char *const column_names[]);

#endif
