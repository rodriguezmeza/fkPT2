#include "fkpt2_emulator.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    fkpt2_emulator *m = NULL;
    char error[FKPT2_ERROR_SIZE];
    if (argc != 2 || fkpt2_emulator_load(argv[1], &m, error)) return 1;
    const fkpt2_emulator_info *info = fkpt2_emulator_get_info(m);
    double *p = calloc(info->parameters, sizeof(double));
    double *y = calloc(info->outputs, sizeof(double));
    double *w = calloc(info->workspace_size, sizeof(double));
    if (!p || !y || !w) return 2;
    for (size_t i = 0; i < info->parameters; ++i) {
        double a, b;
        if (!fkpt2_emulator_parameter(m, i, &a, &b)) return 3;
        p[i] = (a+b)/2;
    }
    if (fkpt2_emulator_predict(m, p, info->parameters, y, info->outputs,
                              w, info->workspace_size-1, NULL) != FKPT2_INVALID_INPUT) return 4;
    if (fkpt2_emulator_predict(m, p, info->parameters, y, info->outputs,
                              w, info->workspace_size, error)) return 5;
    for (size_t i = 0; i < info->outputs; ++i) printf("%.17g\n", y[i]);
    p[0] = NAN;
    if (fkpt2_emulator_predict(m, p, info->parameters, y, info->outputs,
                              w, info->workspace_size, error) != FKPT2_INVALID_INPUT) return 6;
    size_t indices[] = {1, 0};
    double prediction[] = {3, 1}, data[] = {4, 2};
    double lower[] = {2, 0, 1, 3}, scratch[2], like;
    if (fkpt2_emulator_gaussian(prediction, 2, indices, data, lower, 2,
                               scratch, &like, error)) return 7;
    if (fabs(like + 0.5*(2.25+6.25/9)) > 1e-14) return 8;
    indices[0] = 99;
    if (fkpt2_emulator_gaussian(prediction, 2, indices, data, lower, 2,
                               scratch, &like, NULL) != FKPT2_INVALID_INPUT) return 9;
    fkpt2_emulator_free(m); fkpt2_emulator_free(NULL);
    free(p); free(y); free(w);
    return 0;
}
