/* Fast Symmetron fkPT: Morales-Navarrete & Cervantes-Cota,
 * arXiv:2506.09304v3, Eqs. (2.18)-(2.20), Section 4.4.
 * Flat LCDM background, A(phi) = 1 in the weak-coupling approximation,
 * and LCDM large-scale nonlinear coefficients. m0 is in h/Mpc.
 */
#include "fkpt2_addon.h"
#include "fkpt2_internal.h"

enum { BETA0, M0, A_SSB };

struct symmetron_state {
    double eta_ssb;
    double strength;
};

static int initialize_symmetron(struct cmdline_data *cmd, struct global_data *gd)
{
    const double beta0 = gd->model_options[BETA0];
    const double m0 = gd->model_options[M0];
    const double a_ssb = gd->model_options[A_SSB];
    const double strength = 2.0 * beta0 * beta0;
    const char *problem = NULL;
    if (!isfinite(beta0) || !isfinite(strength))
        problem = "Symmetron requires finite beta0 with finite 2*beta0^2";
    else if (!isfinite(m0) || m0 <= 0.0)
        problem = "Symmetron requires m0 > 0 (in h/Mpc)";
    else if (!isfinite(a_ssb) || a_ssb <= 0.0 || a_ssb > 1.0)
        problem = "Symmetron requires 0 < a_ssb <= 1";
    else if (beta0 != 0.0 && cmd->x >= log(a_ssb))
        problem = "Symmetron requires tauini < log(a_ssb) for growing-mode initial conditions";
    else if (cmd->clpt || cmd->gsm)
        problem = "Fast Symmetron supports power spectra; CLPT and GSM require nonlinear displacement kernels";
    if (problem != NULL) {
        snprintf(cmd->error_message, sizeof(cmd->error_message), "%s", problem);
        return FAILURE;
    }

    struct symmetron_state *state = fkpt2_work_calloc(1, sizeof(*state));
    state->eta_ssb = log(a_ssb);
    state->strength = strength;
    gd->model_state = state;
    return SUCCESS;
}

static real symmetron_mu(struct cmdline_data *cmd, struct global_data *gd, real eta, real k)
{
    (void)cmd;
    const struct symmetron_state *state = gd->model_state;
    if (state->strength == 0.0 || eta <= state->eta_ssb || k == 0.0)
        return 1.0;

    /* expm1 retains precision just after symmetry breaking. Avoid squaring
     * the mass itself: very large m0 should tend smoothly to the GR limit. */
    const double s = -expm1(3.0 * (state->eta_ssb - eta));
    const double ratio = exp(eta) * gd->model_options[M0] * sqrt(s) / fabs(k);
    return 1.0 + state->strength * s / (1.0 + ratio * ratio);
}

static real symmetron_breakpoint(const struct cmdline_data *cmd, const struct global_data *gd)
{
    (void)cmd;
    const struct symmetron_state *state = gd->model_state;
    /* Leave the zero-coupling calculation numerically identical to LCDM. */
    return state->strength == 0.0 ? gd->xstop : state->eta_ssb;
}

static const struct fkpt2_model_option symmetron_options[] = {
    {"beta0", 1.0}, {"m0", 1.0}, {"a_ssb", 0.5},
};

static const struct fkpt2_gravity_model symmetron_model = {
    .name = "Symmetron",
    .description = "Fast Symmetron fkPT, LCDM background and large-scale kernels (m0 in h/Mpc)",
    .hooks = {.mu = symmetron_mu},
    .options = symmetron_options,
    .option_count = sizeof(symmetron_options) / sizeof(*symmetron_options),
    .initialize = initialize_symmetron,
    .parallel_growth = true,
    .lcdm_loop_kernels = true,
    .integration_breakpoint = symmetron_breakpoint,
};

const struct fkpt2_addon fkpt2_symmetron_addon = {
    .name = "symmetron",
    .model = &symmetron_model,
};
