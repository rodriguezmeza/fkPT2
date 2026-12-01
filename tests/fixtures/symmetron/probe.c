/* Sample the actual registered gravity hooks and ODE solutions independently
 * of spectrum interpolation and the redshift-space calculation. */
#include "fkpt2_addon.h"
#include "fkpt2_internal.h"
#include "protodefs.h"

static int sample(void *data)
{
    struct cmdline_data *cmd = data;
    struct global_data gd = {
        .xnow = cmd->x, .xstop = -log1p(cmd->zout),
        .ol = 1.0 - cmd->om, .dx = 0.4,
    };
    integration_method_string_to_int(cmd, &gd, cmd->integration_method, &gd.method_int);
    if (set_model(cmd, &gd) == FAILURE)
        return FAILURE;

    const double transition = gd.model->integration_breakpoint(cmd, &gd);
    const double times[] = {
        transition - 0.1, transition, nextafter(transition, INFINITY),
        transition + 1e-8, transition + 0.1, gd.xstop,
    };
    const double modes[] = {0.0, 1e-8, 0.01, 0.1, 1.0, 100.0};
    for (size_t i = 0; i < sizeof(times) / sizeof(*times); ++i)
        for (size_t j = 0; j < sizeof(modes) / sizeof(*modes); ++j)
            printf("mu %.17g %.17g %.17g\n", times[i], modes[j],
                   mu(cmd, &gd, times[i], modes[j]));
    for (size_t j = 0; j < sizeof(modes) / sizeof(*modes); ++j)
        printf("growth %.17g %.17g %.17g\n", modes[j],
               DpFunction(cmd, &gd, modes[j]), f_growth(cmd, &gd, modes[j]));
    return SUCCESS;
}

int main(int argc, char **argv)
{
    fkpt2_option options[argc];
    options[0] = (fkpt2_option){"model", "Symmetron"};
    for (int i = 1; i < argc; ++i) {
        char *separator = strchr(argv[i], '=');
        if (separator == NULL)
            return 2;
        *separator = '\0';
        options[i] = (fkpt2_option){argv[i], separator + 1};
    }
    struct cmdline_data cmd = {0};
    int status = fkpt2_read_options(&cmd, options, (size_t)argc);
    if (status == SUCCESS)
        status = fkpt2_with_workspace(sample, &cmd, cmd.error_message, sizeof(cmd.error_message));
    if (status != SUCCESS)
        fprintf(stderr, "%s\n", cmd.error_message);
    free_run_parameters(&cmd);
    return status == SUCCESS ? 0 : 1;
}
