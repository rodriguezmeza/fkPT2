/* Full one-loop Symmetron in Eulerian coordinates. Canonical quartic
 * potential, quadratic conformal coupling, tracking minimum, Abar=1 and
 * flat LCDM expansion. The force is beta(bar phi) grad(delta phi)/Mpl,
 * as in Aviles et al. 1810.02652, Eq.13, and 2506.09304v3 Sec.4.2.
 * Solving the Eulerian KG equation includes the physics represented by
 * M2, M3 and frame lagging in the Lagrangian formulation, without mixing
 * Eulerian and Lagrangian Fourier coordinates.
 */
#include "symmetron_full.h"
#include "fkpt2_internal.h"
#include "diffeqs.h"
#include <float.h>

enum { BETA0, M0, A_SSB };
struct symmetron_full_state {
    double eta_ssb, strength, seed_eta;
    double seed[19]; /* 1-based universal LCDM growth coefficients */
};
struct geometry {
    double k, p, pair[2], a[2], ar[2], b[2], outer[2][3];
    int third;
};

static int initialize(struct cmdline_data *cmd, struct global_data *gd)
{
    const double beta = gd->model_options[BETA0], m = gd->model_options[M0];
    const double assb = gd->model_options[A_SSB];
    const char *error = NULL;
    if (!isfinite(beta) || !isfinite(2*beta*beta))
        error = "SymmetronFull requires finite beta0 with finite 2*beta0^2";
    else if (!isfinite(m) || m <= 0 || !isfinite(m*m) || m*m == 0)
        error = "SymmetronFull requires m0 > 0 with representable m0^2 (h/Mpc)";
    else if (!isfinite(assb) || assb <= 0 || assb > 1)
        error = "SymmetronFull requires 0 < a_ssb <= 1";
    else if (!isfinite(1/pow(assb*m, 2)))
        error = "SymmetronFull requires representable 1/(a_ssb*m0)^2";
    else if (beta != 0 && cmd->x >= log(assb))
        error = "SymmetronFull requires tauini < log(a_ssb)";
    else if (!isfinite(cmd->screening) || cmd->screening < 0 || cmd->screening > 1)
        error = "SymmetronFull requires 0 <= screening <= 1 (1 is physical)";
    else if (cmd->clpt || cmd->gsm)
        error = "SymmetronFull supports power spectra; CLPT/GSM displacement kernels are not implemented";
    if (error) {
        snprintf(cmd->error_message, sizeof(cmd->error_message), "%s", error);
        return FAILURE;
    }
    struct symmetron_full_state *s = fkpt2_work_calloc(1, sizeof(*s));
    s->eta_ssb = log(assb);
    s->strength = 2*beta*beta;
    gd->model_state = s;
    return SUCCESS;
}

static real linear_mu(struct cmdline_data *cmd, struct global_data *gd, real eta, real k)
{
    (void)cmd;
    const struct symmetron_full_state *state = gd->model_state;
    if (state->strength == 0 || eta <= state->eta_ssb || k == 0)
        return 1;
    const double s = -expm1(3*(state->eta_ssb-eta));
    const double ratio = exp(eta)*gd->model_options[M0]*sqrt(s)/fabs(k);
    return 1 + state->strength*s/(1+ratio*ratio);
}

static real breakpoint(const struct cmdline_data *cmd, const struct global_data *gd)
{
    (void)cmd;
    const struct symmetron_full_state *s = gd->model_state;
    return s->strength == 0 ? gd->xstop : s->eta_ssb;
}

struct scalar_time { double s, t, inv_am2, prefactor, screening; };
static struct scalar_time scalar_time(struct cmdline_data *cmd, struct global_data *gd,
                                      double eta)
{
    const struct symmetron_full_state *state = gd->model_state;
    struct scalar_time time = {0};
    if (eta <= state->eta_ssb || state->strength == 0 || cmd->screening == 0)
        return time;
    time.s = -expm1(3*(state->eta_ssb-eta));
    time.t = exp(3*(state->eta_ssb-eta));
    time.inv_am2 = 1/pow(exp(eta)*gd->model_options[M0], 2);
    const double E2 = cmd->om*exp(-3*eta) + 1-cmd->om;
    const double assb = gd->model_options[A_SSB];
    /* C * Q/H^2 = prefactor * Q/m0^2; C=phi0^2/M^2. */
    time.prefactor = 3*cmd->om*state->strength/(assb*assb*assb*E2);
    time.screening = cmd->screening;
    return time;
}

/* W2 = s U2/sqrt(s). This combination remains finite for the internal
 * (p,-p) scalar mode as s -> 0+. Never discard that zero-mode response. */
static double w2(const struct scalar_time *t, double r1, double r2, double pair2)
{
    const double ratio = pair2 == 0 ? 1 : t->s/(pair2*t->inv_am2+t->s);
    return t->screening*ratio*(t->t*(r1+r2)/4 - 1.5*t->s*r1*r2);
}
static double gamma2(const struct scalar_time *t, double k12, double k22, double out2)
{
    if (t->s == 0 || out2 == 0) return 0;
    const double r1 = 0.5*t->t/(k12*t->inv_am2+t->s);
    const double r2 = 0.5*t->t/(k22*t->inv_am2+t->s);
    return -t->prefactor*(out2*t->inv_am2)*w2(t, r1, r2, out2);
}
static double gamma3(const struct scalar_time *t, const double k2[3],
                      const double pair2[3], double out2)
{
    if (t->s == 0 || out2 == 0) return 0;
    double r[3], avgw = 0, avgrw = 0;
    for (int i=0; i<3; ++i)
        r[i] = 0.5*t->t/(k2[i]*t->inv_am2+t->s);
    for (int i=0; i<3; ++i) {
        const double w = w2(t, r[(i+1)%3], r[(i+2)%3], pair2[i]);
        avgw += w/3;
        avgrw += r[i]*w/3;
    }
    /* Cubic potential plus two successive quadratic KG interactions.
     * screening multiplies each KG interaction; Born terms scale as S^2. */
    const double phi3 = -t->screening*(0.5*t->t*avgw - 3*t->s*avgrw
                         - 0.5*t->s*t->s*r[0]*r[1]*r[2])
                         /(out2*t->inv_am2+t->s);
    return -t->prefactor*(out2*t->inv_am2)*phi3;
}
double fkpt2_symmetron_gamma2(struct cmdline_data *cmd, struct global_data *gd,
                              double eta, double k12, double k22, double out2)
{
    const struct scalar_time t = scalar_time(cmd, gd, eta);
    return gamma2(&t, k12, k22, out2);
}
double fkpt2_symmetron_gamma3(struct cmdline_data *cmd, struct global_data *gd,
                              double eta, const double k2[3], const double pair2[3],
                              double out2)
{
    const struct scalar_time t = scalar_time(cmd, gd, eta);
    return gamma3(&t, k2, pair2, out2);
}

static void gr_rhs(struct cmdline_data *cmd, struct global_data *gd, double eta,
                    double y[], double dy[])
{
    (void)gd;
    const double B = 1.5*cmd->om/(cmd->om+(1-cmd->om)*exp(3*eta)), F = 2-B;
    for (int i=1; i<19; i+=2) {
        dy[i] = y[i+1];
        dy[i+1] = B*y[i]-F*y[i+1];
    }
    dy[3] += y[1]*y[2];
    dy[6] += y[2]*y[2];
    dy[7] += y[2]*y[3];
    dy[9] += y[2]*y[5];
    dy[11] += y[1]*y[4];
    dy[13] += y[1]*y[6];
    dy[16] += 2*y[2]*y[4];
    dy[18] += 2*y[2]*y[6];
}

static void prepare(struct cmdline_data *cmd, struct global_data *gd)
{
    struct symmetron_full_state *s = gd->model_state;
    const double a = exp(cmd->x), a2 = a*a, a3 = a2*a;
    double *y = s->seed;
    y[1]=y[2]=a;
    y[3]=5*a2/7; y[4]=3*a2/7; y[5]=2*a2/7; y[6]=4*a2/7;
    const double c[] = {5./18, 5./42, 1./9, 1./21, 1./6, 1./14,
                        2./9, 2./21, 2./21, 2./7, 8./63, 8./21};
    for (int i=0; i<12; ++i) y[7+i]=c[i]*a3;
    s->seed_eta = s->strength == 0 ? gd->xstop : fmin(s->eta_ssb, gd->xstop);
    struct global_data local_gd = *gd;
    local_gd.xnow = cmd->x;
    local_gd.xstop = s->seed_eta;
    if (local_gd.xnow != local_gd.xstop)
        fkpt2_integrate(cmd, &local_gd, y, 18, gr_rhs);
}

static struct geometry geometry(double k, double p, double x, int third)
{
    struct geometry g = {.k=k, .p=p, .third=third};
    const double transverse = p*sqrt(fmax(0, 1-x*x));
    for (int j=0; j<(third ? 2 : 1); ++j) {
        const double dot = (j==0 ? x : -x)*k*p;
        g.pair[j] = hypot(k+(j==0 ? x : -x)*p, transverse);
        g.a[j] = 1+dot/(k*k);
        g.ar[j] = 1+dot/(p*p);
        g.b[j] = g.pair[j]*g.pair[j]*dot/(2*k*k*p*p);
        if (third && g.pair[j] != 0) {
            const double odot = -p*p-dot;
            g.outer[j][0] = 1+odot/(p*p);
            g.outer[j][1] = 1+odot/(g.pair[j]*g.pair[j]);
            g.outer[j][2] = k*k*odot/(2*p*p*g.pair[j]*g.pair[j]);
        }
    }
    return g;
}

static void seed_kernel(const struct symmetron_full_state *s, const struct geometry *g,
                         double y[])
{
    const double *z = s->seed;
    y[1]=y[3]=z[1]; y[2]=y[4]=z[2];
    for (int j=0; j<(g->third ? 2 : 1); ++j) {
        const double alpha = (g->a[j]+g->ar[j])/2;
        y[5+2*j] = alpha*z[3]+g->b[j]*z[5];
        y[6+2*j] = alpha*z[4]+g->b[j]*z[6];
    }
    if (g->third) {
        y[9]=y[10]=0;
        for (int j=0; j<2; ++j) {
            const double alpha = (g->a[j]+g->ar[j])/2;
            const double weights[] = {g->outer[j][0]*alpha, g->outer[j][0]*g->b[j],
                g->outer[j][1]*alpha, g->outer[j][1]*g->b[j],
                g->outer[j][2]*alpha, g->outer[j][2]*g->b[j]};
            for (int i=0; i<6; ++i) {
                y[9] += weights[i]*z[7+2*i]/3;
                y[10] += weights[i]*z[8+2*i]/3;
            }
        }
    }
}

static void kernel_rhs(struct cmdline_data *cmd, struct global_data *gd, double eta,
                        double y[], double dy[])
{
    const struct geometry *g = gd->kernel_context;
    /* Only called on the broken-symmetry interval. Use its right-hand
     * endpoint value: the collapsed cubic source has a finite jump. */
    const struct symmetron_full_state *state = gd->model_state;
    if (eta == state->eta_ssb) eta = nextafter(eta, INFINITY);
    if (gd->ode_scale_floor != NULL) {
        /* Squeezed/collapsed kernels can cross zero while their sources are
         * differences of finite terms. A relative-only error target below
         * roundoff then drives the step below one ulp in eta. Bound that
         * absolute target by roundoff in the natural growing-mode scales;
         * ordinary nonzero kernels retain the requested relative tolerance.
         * The floor is local to this solve, including OpenMP evaluations. */
        const double roundoff = 64*DBL_EPSILON/cmd->eps;
        const double second = roundoff*fabs(y[1]*y[3]);
        for (int j=0; j<(g->third ? 2 : 1); ++j) {
            const double angular = 1+fabs((g->a[j]+g->ar[j])/2)+fabs(g->b[j]);
            gd->ode_scale_floor[5+2*j] = gd->ode_scale_floor[6+2*j] = second*angular;
        }
        if (g->third) {
            const double ratio = g->k/g->p;
            gd->ode_scale_floor[9] = gd->ode_scale_floor[10] =
                roundoff*fabs(y[1]*y[3]*y[3])*fmax(1,ratio*ratio);
        }
    }
    const double B = 1.5*cmd->om/(cmd->om+(1-cmd->om)*exp(3*eta)), F = 2-B;
    const struct scalar_time t = scalar_time(cmd, gd, eta);
    dy[1]=y[2]; dy[2]=B*linear_mu(cmd,gd,eta,g->k)*y[1]-F*y[2];
    dy[3]=y[4]; dy[4]=B*linear_mu(cmd,gd,eta,g->p)*y[3]-F*y[4];
    for (int j=0; j<(g->third ? 2 : 1); ++j) {
        const int n=5+2*j;
        dy[n]=y[n+1]+(g->a[j]*y[2]*y[3]+g->ar[j]*y[4]*y[1])/2;
        dy[n+1]=B*linear_mu(cmd,gd,eta,g->pair[j])*y[n]-F*y[n+1]
            +g->b[j]*y[2]*y[4]
            +gamma2(&t,g->k*g->k,g->p*g->p,g->pair[j]*g->pair[j])*y[1]*y[3];
    }
    if (g->third) {
        dy[9]=y[10];
        dy[10]=B*linear_mu(cmd,gd,eta,g->k)*y[9]-F*y[10];
        for (int j=0; j<2; ++j) {
            const int n=5+2*j;
            dy[9]+=(g->outer[j][0]*y[4]*y[n]+g->outer[j][1]*y[n+1]*y[3])/3;
            dy[10]+=2*(g->outer[j][2]*y[4]*y[n+1]
                 +gamma2(&t,g->p*g->p,g->pair[j]*g->pair[j],g->k*g->k)*y[3]*y[n])/3;
        }
        const double modes[] = {g->k*g->k,g->p*g->p,g->p*g->p};
        const double pairs[] = {0,g->pair[1]*g->pair[1],g->pair[0]*g->pair[0]};
        dy[10]+=gamma3(&t,modes,pairs,g->k*g->k)*y[1]*y[3]*y[3];
    }
}

static void integrate_kernel(struct cmdline_data *cmd, struct global_data *gd,
                               const struct geometry *g, double y[])
{
    const struct symmetron_full_state *s = gd->model_state;
    seed_kernel(s,g,y);
    struct global_data local_gd = *gd;
    double scale_floor[11] = {0};
    local_gd.kernel_context = g;
    local_gd.ode_scale_floor = scale_floor;
    local_gd.xnow = s->seed_eta;
    if (local_gd.xnow != local_gd.xstop)
        fkpt2_integrate(cmd,&local_gd,y,g->third ? 10 : 6,kernel_rhs);
}
static struct fkpt2_kernels2 kernels2(struct cmdline_data *cmd, struct global_data *gd,
                                      real k, real p, real x)
{
    const struct geometry g = geometry(k,p,x,0);
    double y[7];
    integrate_kernel(cmd,gd,&g,y);
    return (struct fkpt2_kernels2){y[5]/(y[1]*y[3]),y[6]/(gd->f0*y[1]*y[3])};
}
static struct fkpt2_kernels3 kernels3(struct cmdline_data *cmd, struct global_data *gd,
                                      real k, real p, real x)
{
    const struct geometry g = geometry(k,p,x,1);
    double y[11];
    integrate_kernel(cmd,gd,&g,y);
    const double norm=y[1]*y[3]*y[3];
    return (struct fkpt2_kernels3){y[9]/norm,y[10]/(gd->f0*norm),
                    y[7]/(y[1]*y[3]),y[8]/(gd->f0*y[1]*y[3])};
}

static const struct fkpt2_model_option options[] = {
    {"beta0",1}, {"m0",1}, {"a_ssb",0.5},
};
static const struct fkpt2_gravity_model model = {
    .name="SymmetronFull",
    .description="Full one-loop Symmetron, nonlinear scalar interactions and exact F2/G2/F3/G3",
    .hooks={.mu=linear_mu}, .options=options,
    .option_count=sizeof(options)/sizeof(*options), .initialize=initialize,
    .parallel_growth=true, .integration_breakpoint=breakpoint,
    .prepare_kernels=prepare, .kernels2=kernels2, .kernels3=kernels3,
    .exact_zero_growth=true,
};
const struct fkpt2_addon fkpt2_symmetron_full_addon = {
    .name="symmetron_full", .model=&model,
};
