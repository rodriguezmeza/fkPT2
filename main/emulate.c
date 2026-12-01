/* A small native inference client. Model storage remains resident for all rows
 * read from stdin; arguments instead predict one row. */
#include "fkpt2_emulator.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "Usage: fkpt2-emulate MODEL.fkem [parameter ...]\n"
                        "Without parameters, read whitespace-separated rows from stdin.\n");
        return 1;
    }
    char error[FKPT2_ERROR_SIZE];
    fkpt2_emulator *m = NULL;
    if (fkpt2_emulator_load(argv[1], &m, error)) { fprintf(stderr, "%s\n", error); return 1; }
    const fkpt2_emulator_info *info = fkpt2_emulator_get_info(m);
    double *p = calloc(info->parameters, sizeof(*p));
    double *y = calloc(info->outputs, sizeof(*y));
    double *w = calloc(info->workspace_size, sizeof(*w));
    int status = 1;
    if (p == NULL || y == NULL || w == NULL) { fprintf(stderr, "Out of memory\n"); goto done; }
    if (argc > 2 && (size_t)(argc-2) != info->parameters) {
        fprintf(stderr, "Expected %zu parameters, in file order\n", info->parameters); goto done;
    }
    do {
        for (size_t i = 0; i < info->parameters; ++i) {
            if (argc > 2) {
                char *end; p[i] = strtod(argv[i+2], &end);
                if (end == argv[i+2] || *end) { fprintf(stderr, "Invalid numeric parameter\n"); goto done; }
            } else {
                int read = scanf("%lf", &p[i]);
                if (read == EOF && i == 0) { status = ferror(stdin) ? 1 : 0; goto done; }
                if (read != 1) { fprintf(stderr, "Incomplete or invalid parameter row\n"); goto done; }
            }
        }
        if (fkpt2_emulator_predict(m, p, info->parameters, y, info->outputs,
                                  w, info->workspace_size, error)) {
            fprintf(stderr, "%s\n", error); goto done;
        }
        for (size_t i = 0; i < info->outputs; ++i) printf("%s%.17g", i ? " " : "", y[i]);
        putchar('\n');
    } while (argc == 2);
    status = 0;
done:
    free(p); free(y); free(w); fkpt2_emulator_free(m); return status;
}
