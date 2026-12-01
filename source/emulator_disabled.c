/* Keep the public/Python API linkable when the optional addon is omitted. */
#include "fkpt2_emulator.h"
#include <stdio.h>

static int disabled(char *error)
{
    if (error != NULL) snprintf(error, FKPT2_ERROR_SIZE,
        "The emulator addon is disabled in this build (enable ADDONSON=1 EMULATORON=1)");
    return FKPT2_INVALID_INPUT;
}
int fkpt2_emulator_load(const char *p, fkpt2_emulator **m, char *e)
{ (void)p; if (m != NULL) *m = NULL; return disabled(e); }
void fkpt2_emulator_free(fkpt2_emulator *m) { (void)m; }
const fkpt2_emulator_info *fkpt2_emulator_get_info(const fkpt2_emulator *m)
{ (void)m; return NULL; }
const char *fkpt2_emulator_parameter(const fkpt2_emulator *m, size_t i, double *a, double *b)
{ (void)m; (void)i; (void)a; (void)b; return NULL; }
int fkpt2_emulator_predict(const fkpt2_emulator *m, const double *p, size_t n,
    double *o, size_t k, double *w, size_t z, char *e)
{ (void)m; (void)p; (void)n; (void)o; (void)k; (void)w; (void)z; return disabled(e); }
int fkpt2_emulator_gaussian(const double *p, size_t n, const size_t *i, const double *d,
    const double *l, size_t k, double *w, double *v, char *e)
{ (void)p; (void)n; (void)i; (void)d; (void)l; (void)k; (void)w; (void)v; return disabled(e); }
size_t fkpt2_emulator_vjp_workspace_size(const fkpt2_emulator *m)
{ (void)m; return 0; }
int fkpt2_emulator_vjp(const fkpt2_emulator *m, const double *p, size_t n,
    const double *c, size_t k, double *g, size_t z, double *w, size_t nw, char *e)
{ (void)m; (void)p; (void)n; (void)c; (void)k; (void)g; (void)z; (void)w; (void)nw; return disabled(e); }
