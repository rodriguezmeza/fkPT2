/* Independent CLASS background reference for the fast AP geometry.
 * Compile against the same CLASS archive/compiler runtime as fkPT2. */
#include "class.h"

int main(int argc, char **argv)
{
    if (argc < 2 || argc > 3) return 5;
    double redshift = 0.5;
    if (argc == 3) {
        char *end;
        redshift = strtod(argv[2], &end);
        if (*end != '\0' || !isfinite(redshift) || redshift <= 0.) return 5;
    }
    struct precision pr;
    struct background ba;
    struct thermodynamics th;
    struct perturbations pt;
    struct transfer tr;
    struct primordial pm;
    struct harmonic hr;
    struct fourier fo;
    struct lensing le;
    struct distortions sd;
    struct output op;
    ErrorMsg error;
    if (input_init(2, argv, &pr, &ba, &th, &pt, &tr, &pm, &hr, &fo, &le, &sd, &op, error) == _FAILURE_) {
        fprintf(stderr, "%s\n", error); return 1;
    }
    if (background_init(&pr, &ba) == _FAILURE_) {
        fprintf(stderr, "%s\n", ba.error_message); return 2;
    }
    double *values = calloc(ba.bg_size, sizeof(double));
    int last = 0;
    if (values == NULL) return 3;
    if (background_at_z(&ba, redshift, long_info, inter_normal, &last, values) == _FAILURE_) {
        fprintf(stderr, "%s\n", ba.error_message); return 4;
    }
    printf("%.17g %.17g %.17g\n", ba.h, values[ba.index_bg_H]*_c_/1000.,
           values[ba.index_bg_ang_distance]*(1.+redshift));
    free(values);
    background_free(&ba);
    return 0;
}
