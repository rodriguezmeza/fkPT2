#ifndef FKPT2_EMULATOR_H
#define FKPT2_EMULATOR_H

#include "fkpt2.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fkpt2_emulator fkpt2_emulator;

enum { FKPT2_EMULATOR_VECTOR = 0, FKPT2_EMULATOR_GSM = 1 };

/* All pointers in this view belong to the immutable, loaded model. */
typedef struct {
    size_t parameters, outputs, networks, workspace_size;
    int kind;
    size_t separations, multipoles;
    const double *s;
    const unsigned int *ells;
    const char *metadata;                 /* UTF-8 JSON provenance */
} fkpt2_emulator_info;

/* Load once, then reuse for the chain. No Python, BLAS, GSL or solver state is
 * needed. error is optional, otherwise provide FKPT2_ERROR_SIZE bytes. */
int fkpt2_emulator_load(const char *path, fkpt2_emulator **model, char *error);
void fkpt2_emulator_free(fkpt2_emulator *model);
const fkpt2_emulator_info *fkpt2_emulator_get_info(const fkpt2_emulator *model);
const char *fkpt2_emulator_parameter(const fkpt2_emulator *model, size_t index,
                                     double *minimum, double *maximum);

/* Parameter order is the file's order; GSM outputs are multipole-major:
 * xi_ell0(s[0..Ns-1]), xi_ell1(s[0..Ns-1]), ... . Bounds are inclusive and
 * extrapolation is rejected. On failure, output may be partially written.
 * Supply workspace_size doubles. Buffers must not overlap. Independent
 * workspaces make concurrent predictions on one model safe. No allocation or
 * I/O occurs in this function. */
int fkpt2_emulator_predict(const fkpt2_emulator *model,
                           const double *parameters, size_t parameter_count,
                           double *output, size_t output_count,
                           double *workspace, size_t workspace_count, char *error);

/* Reverse derivative of dot(cotangent, prediction) in physical parameter
 * coordinates. Whitening/PCA folded into the weights are differentiated too.
 * Allocate the separate workspace count returned below. No allocation, I/O or
 * mutable model state is used; use a private workspace for concurrent calls.
 * ReLU/clamped positive targets use the zero derivative at their kink. */
size_t fkpt2_emulator_vjp_workspace_size(const fkpt2_emulator *model);
int fkpt2_emulator_vjp(const fkpt2_emulator *model,
                       const double *parameters, size_t parameter_count,
                       const double *cotangent, size_t output_count,
                       double *gradient, size_t gradient_count,
                       double *workspace, size_t workspace_count, char *error);

/* Unnormalized Gaussian log likelihood: -0.5 ||L^-1 (data - prediction)||^2.
 * L is the row-major lower Cholesky factor of the covariance. indices maps
 * each data row to a prediction element (NULL means the first count outputs).
 * Supply count scratch doubles. The covariance normalization is omitted.
 * This also works with predictions transformed by survey/AP operators. */
int fkpt2_emulator_gaussian(const double *prediction, size_t output_count,
                            const size_t *indices, const double *data,
                            const double *lower, size_t count,
                            double *scratch, double *loglike, char *error);

#ifdef __cplusplus
}
#endif
#endif
