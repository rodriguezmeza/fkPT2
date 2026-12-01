/* Dense neural-network inference for fkPT2 GSM and exported 3ptWL models.
 * File format and export implementation: python/fkpt2_emulator.py.
 * See Ramirez et al., arXiv:2310.17834, Sec. 4, for the gated activation.
 * This implementation is independent of the solver's global workspace. */
#include "fkpt2_emulator.h"
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { IDENTITY, RELU, TANH, LOGISTIC, GATED };
enum { LINEAR, ASINH_STD, LOG10_POSITIVE };
#define MAX_DIM 1000000u
#define MAX_WEIGHTS 64000000u

struct layer {
    size_t in, out;
    unsigned int activation;
    double *weights, *bias, *beta, *gamma;
};
struct network {
    size_t offset, count;
    struct layer *layers;
};
struct parameter {
    char *name;
    double minimum, maximum, mean, std;
};
struct fkpt2_emulator {
    fkpt2_emulator_info info;
    struct parameter *parameters;
    struct network *networks;
    double *mean, *std, *scale;
    unsigned int transform;
    double floor;
    size_t width;
};
struct reader { FILE *file; size_t remaining, weights; };

static int fail(char *error, const char *message)
{
    if (error != NULL)
        snprintf(error, FKPT2_ERROR_SIZE, "%s", message);
    return FKPT2_INVALID_INPUT;
}

static int read_bytes(struct reader *r, void *out, size_t n)
{
    if (n > r->remaining || fread(out, 1, n, r->file) != n)
        return 0;
    r->remaining -= n;
    return 1;
}

static int read_uint(struct reader *r, unsigned int *out)
{
    unsigned char b[4];
    if (!read_bytes(r, b, 4)) return 0;
    *out = (unsigned int)b[0] | (unsigned int)b[1] << 8 |
           (unsigned int)b[2] << 16 | (unsigned int)b[3] << 24;
    return 1;
}

static int read_array(struct reader *r, double *out, size_t n)
{
    if (sizeof(double) != 8 || DBL_MANT_DIG != 53 ||
        n > SIZE_MAX / 8 || !read_bytes(r, out, 8 * n)) return 0;
    const uint16_t endian = 1;
    if (*(const unsigned char *)&endian != 1)
        for (size_t i = 0; i < n; ++i) {
            unsigned char *b = (unsigned char *)&out[i];
            for (size_t j = 0; j < 4; ++j) {
                unsigned char t = b[j]; b[j] = b[7-j]; b[7-j] = t;
            }
        }
    for (size_t i = 0; i < n; ++i)
        if (!isfinite(out[i])) return 0;
    return 1;
}

static double *array(struct reader *r, size_t n)
{
    if (!n || n > r->remaining / 8 || n > MAX_WEIGHTS - r->weights)
        return NULL;
    double *p = malloc(n * sizeof(*p));
    if (p == NULL) return NULL;
    r->weights += n;
    if (!read_array(r, p, n)) { free(p); return NULL; }
    return p;
}

static char *read_string(struct reader *r, size_t limit)
{
    unsigned int n;
    if (!read_uint(r, &n) || n > limit || n > r->remaining) return NULL;
    char *p = calloc((size_t)n + 1, 1);
    if (p == NULL) return NULL;
    if (!read_bytes(r, p, n) || memchr(p, 0, n) != NULL) {
        free(p); return NULL;
    }
    return p;
}

void fkpt2_emulator_free(fkpt2_emulator *m)
{
    if (m == NULL) return;
    if (m->parameters != NULL)
        for (size_t i = 0; i < m->info.parameters; ++i) free(m->parameters[i].name);
    if (m->networks != NULL)
        for (size_t i = 0; i < m->info.networks; ++i) {
            struct network *n = &m->networks[i];
            if (n->layers != NULL)
                for (size_t j = 0; j < n->count; ++j) {
                    struct layer *l = &n->layers[j];
                    free(l->weights); free(l->bias); free(l->beta); free(l->gamma);
                }
            free(n->layers);
        }
    free(m->parameters); free(m->networks);
    free(m->mean); free(m->std); free(m->scale);
    free((void *)m->info.s); free((void *)m->info.ells);
    free((void *)m->info.metadata); free(m);
}

int fkpt2_emulator_load(const char *path, fkpt2_emulator **model, char *error)
{
    if (error != NULL) *error = 0;
    if (model == NULL) return fail(error, "An emulator model pointer is required");
    *model = NULL;
    if (path == NULL) return fail(error, "An emulator filename is required");
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        if (error != NULL) snprintf(error, FKPT2_ERROR_SIZE,
            "Cannot open emulator '%s': %s", path, strerror(errno));
        return FKPT2_INVALID_INPUT;
    }
    long length;
    if (fseek(f, 0, SEEK_END) || (length = ftell(f)) < 0 ||
        length > 600000000L || fseek(f, 0, SEEK_SET)) {
        fclose(f); return fail(error, "Invalid emulator file size (limit 600 MB)");
    }
    struct reader r = {f, (size_t)length, 0};
    fkpt2_emulator *m = calloc(1, sizeof(*m));
    const char *problem = "Malformed, truncated, or unsupported FKPT2NN model";
    if (m == NULL) goto bad;
    char magic[8];
    unsigned int version, kind, np, ny, nn, ns, ne, transform;
    if (!read_bytes(&r, magic, 8) || memcmp(magic, "FKPT2NN\0", 8) ||
        !read_uint(&r, &version) || version != 1 ||
        !read_uint(&r, &kind) || kind > FKPT2_EMULATOR_GSM ||
        !read_uint(&r, &np) || !np || np > 1024 ||
        !read_uint(&r, &ny) || !ny || ny > MAX_DIM ||
        !read_uint(&r, &nn) || !nn || nn > ny ||
        !read_uint(&r, &ns) || ns > MAX_DIM ||
        !read_uint(&r, &ne) || ne > 64 ||
        !read_uint(&r, &transform) || transform > LOG10_POSITIVE)
        goto bad;
    if (kind == FKPT2_EMULATOR_GSM ? (!ns || !ne || (size_t)ns * ne != ny) : (ns || ne))
        goto bad;
    m->info = (fkpt2_emulator_info){.parameters=np, .outputs=ny, .networks=nn,
        .kind=(int)kind, .separations=ns, .multipoles=ne};
    m->transform = transform;
    if (!read_array(&r, &m->floor, 1) || m->floor < 0 ||
        (m->info.metadata = read_string(&r, 16000000)) == NULL) goto bad;
    m->parameters = calloc(np, sizeof(*m->parameters));
    m->networks = calloc(nn, sizeof(*m->networks));
    if (m->parameters == NULL || m->networks == NULL) goto bad;
    for (size_t i = 0; i < np; ++i) {
        struct parameter *p = &m->parameters[i];
        double v[4];
        p->name = read_string(&r, 255);
        if (p->name == NULL || !*p->name || !read_array(&r, v, 4) ||
            v[0] >= v[1] || v[3] <= 0) goto bad;
        for (size_t j = 0; j < i; ++j)
            if (!strcmp(p->name, m->parameters[j].name)) goto bad;
        p->minimum=v[0]; p->maximum=v[1]; p->mean=v[2]; p->std=v[3];
    }
    m->mean = array(&r, ny); m->std = array(&r, ny); m->scale = array(&r, ny);
    if (m->mean == NULL || m->std == NULL || m->scale == NULL) goto bad;
    for (size_t i = 0; i < ny; ++i)
        if (m->std[i] <= 0 || m->scale[i] <= 0) goto bad;
    if (ns) {
        m->info.s = array(&r, ns);
        unsigned int *ells = calloc(ne, sizeof(*ells));
        m->info.ells = ells;
        if (m->info.s == NULL || ells == NULL) goto bad;
        for (size_t i = 0; i < ns; ++i)
            if (m->info.s[i] <= 0 || (i && m->info.s[i] <= m->info.s[i-1])) goto bad;
        for (size_t i = 0; i < ne; ++i) {
            if (!read_uint(&r, &ells[i]) || ells[i] > 8 || ells[i] % 2) goto bad;
            for (size_t j = 0; j < i; ++j) if (ells[i] == ells[j]) goto bad;
        }
    }
    size_t offset = 0;
    m->width = np;
    for (size_t i = 0; i < nn; ++i) {
        struct network *n = &m->networks[i];
        unsigned int start, count;
        if (!read_uint(&r, &start) || start != offset ||
            !read_uint(&r, &count) || !count || count > 128) goto bad;
        n->offset = start; n->count = count;
        n->layers = calloc(count, sizeof(*n->layers));
        if (n->layers == NULL) goto bad;
        size_t in = np;
        for (size_t j = 0; j < count; ++j) {
            struct layer *l = &n->layers[j];
            unsigned int ni, no, act;
            if (!read_uint(&r, &ni) || ni != in ||
                !read_uint(&r, &no) || !no || no > MAX_DIM ||
                !read_uint(&r, &act) || act > GATED ||
                (j == count-1 && act != IDENTITY) || (size_t)ni > MAX_WEIGHTS / no)
                goto bad;
            l->in = ni; l->out = no; l->activation = act;
            l->weights = array(&r, (size_t)ni * no); l->bias = array(&r, no);
            if (l->weights == NULL || l->bias == NULL) goto bad;
            if (act == GATED) {
                l->beta = array(&r, no); l->gamma = array(&r, no);
                if (l->beta == NULL || l->gamma == NULL) goto bad;
            }
            in = no;
            if (no > m->width) m->width = no;
        }
        if (in > ny - offset) goto bad;
        offset += in;
    }
    if (offset != ny || r.remaining != 0) goto bad;
    m->info.workspace_size = 2 * m->width;
    fclose(f); *model = m; return FKPT2_OK;
bad:
    fclose(f); fkpt2_emulator_free(m); return fail(error, problem);
}

const fkpt2_emulator_info *fkpt2_emulator_get_info(const fkpt2_emulator *m)
{
    return m == NULL ? NULL : &m->info;
}

const char *fkpt2_emulator_parameter(const fkpt2_emulator *m, size_t i,
                                     double *minimum, double *maximum)
{
    if (m == NULL || i >= m->info.parameters) return NULL;
    if (minimum != NULL) *minimum = m->parameters[i].minimum;
    if (maximum != NULL) *maximum = m->parameters[i].maximum;
    return m->parameters[i].name;
}

static double sigmoid(double x)
{
    if (x >= 0) return 1 / (1 + exp(-x));
    double e = exp(x); return e / (1 + e);
}

int fkpt2_emulator_predict(const fkpt2_emulator *m,
                           const double *parameters, size_t np,
                           double *output, size_t ny,
                           double *work, size_t nw, char *error)
{
    if (error != NULL) *error = 0;
    if (m == NULL || parameters == NULL || output == NULL || work == NULL ||
        np != m->info.parameters || ny != m->info.outputs || nw < m->info.workspace_size)
        return fail(error, "Invalid emulator buffers or dimensions");
    for (size_t i = 0; i < np; ++i) {
        const struct parameter *p = &m->parameters[i];
        if (!isfinite(parameters[i]) || parameters[i] < p->minimum || parameters[i] > p->maximum) {
            if (error != NULL) snprintf(error, FKPT2_ERROR_SIZE,
                "Emulator parameter '%s' is outside [%.17g, %.17g]", p->name, p->minimum, p->maximum);
            return FKPT2_INVALID_INPUT;
        }
    }
    for (size_t n = 0; n < m->info.networks; ++n) {
        const struct network *net = &m->networks[n];
        double *a = work, *b = work + m->width;
        for (size_t i = 0; i < np; ++i)
            a[i] = (parameters[i] - m->parameters[i].mean) / m->parameters[i].std;
        for (size_t j = 0; j < net->count; ++j) {
            const struct layer *l = &net->layers[j];
            memcpy(b, l->bias, l->out * sizeof(*b));
            /* Input-major storage matches sklearn and NumPy; the inner loop
             * is contiguous and can be vectorized by the compiler. */
            for (size_t i = 0; i < l->in; ++i)
                for (size_t k = 0; k < l->out; ++k)
                    b[k] += a[i] * l->weights[i*l->out+k];
            for (size_t k = 0; k < l->out; ++k) {
                double x = b[k];
                if (!isfinite(x)) return fail(error, "Nonfinite emulator layer output");
                switch (l->activation) {
                case RELU: b[k] = fmax(0, x); break;
                case TANH: b[k] = tanh(x); break;
                case LOGISTIC: b[k] = sigmoid(x); break;
                case GATED: b[k] = (l->gamma[k] + (1-l->gamma[k])*sigmoid(l->beta[k]*x))*x; break;
                default: break;
                }
            }
            double *swap = a; a = b; b = swap;
        }
        size_t count = net->layers[net->count-1].out;
        for (size_t j = 0; j < count; ++j) {
            size_t i = net->offset + j;
            double y = a[j] * m->std[i] + m->mean[i];
            if (!isfinite(y)) return fail(error, "Nonfinite emulator target normalization");
            if (m->transform == ASINH_STD) y = sinh(y) * m->scale[i];
            else if (m->transform == LOG10_POSITIVE) y = fmax(pow(10, y)-m->floor, m->floor);
            if (!isfinite(y)) return fail(error, "Nonfinite inverse emulator target transform");
            output[i] = y;
        }
    }
    return FKPT2_OK;
}

size_t fkpt2_emulator_vjp_workspace_size(const fkpt2_emulator *m)
{
    if (m == NULL) return 0;
    size_t largest = 0;
    for (size_t n = 0; n < m->info.networks; ++n) {
        const struct network *net = &m->networks[n];
        size_t count = m->info.parameters + 2 * m->width;
        for (size_t j = 0; j < net->count; ++j) count += 2 * net->layers[j].out;
        if (count > largest) largest = count;
    }
    return largest;
}

int fkpt2_emulator_vjp(const fkpt2_emulator *m,
                       const double *parameters, size_t np,
                       const double *cotangent, size_t ny,
                       double *gradient, size_t ng,
                       double *work, size_t nw, char *error)
{
    if (error != NULL) *error = 0;
    if (m == NULL || parameters == NULL || cotangent == NULL || gradient == NULL || work == NULL ||
        np != m->info.parameters || ng != np || ny != m->info.outputs ||
        nw < fkpt2_emulator_vjp_workspace_size(m))
        return fail(error, "Invalid emulator gradient buffers or dimensions");
    for (size_t i = 0; i < np; ++i)
        if (!isfinite(parameters[i]) || parameters[i] < m->parameters[i].minimum ||
            parameters[i] > m->parameters[i].maximum)
            return fail(error, "Emulator gradient parameter is outside its bounds");
    for (size_t i = 0; i < ny; ++i)
        if (!isfinite(cotangent[i])) return fail(error, "Nonfinite emulator cotangent");
    memset(gradient, 0, np * sizeof(*gradient));
    for (size_t n = 0; n < m->info.networks; ++n) {
        const struct network *net = &m->networks[n];
        /* The loader limits every network to 128 layers. */
        size_t activation[129], affine[128], cursor = np;
        activation[0] = 0;
        for (size_t j = 0; j < net->count; ++j) {
            affine[j] = cursor; cursor += net->layers[j].out;
            activation[j+1] = cursor; cursor += net->layers[j].out;
        }
        double *delta = work + cursor, *previous = delta + m->width;
        for (size_t i = 0; i < np; ++i)
            work[i] = (parameters[i] - m->parameters[i].mean) / m->parameters[i].std;
        for (size_t j = 0; j < net->count; ++j) {
            const struct layer *l = &net->layers[j];
            const double *a = work + activation[j];
            double *z = work + affine[j], *h = work + activation[j+1];
            memcpy(z, l->bias, l->out * sizeof(*z));
            for (size_t i = 0; i < l->in; ++i)
                for (size_t k = 0; k < l->out; ++k) z[k] += a[i] * l->weights[i*l->out+k];
            for (size_t k = 0; k < l->out; ++k) {
                double x = z[k];
                if (!isfinite(x)) return fail(error, "Nonfinite gradient forward pass");
                switch (l->activation) {
                case RELU: h[k] = fmax(0, x); break;
                case TANH: h[k] = tanh(x); break;
                case LOGISTIC: h[k] = sigmoid(x); break;
                case GATED: h[k] = (l->gamma[k] + (1-l->gamma[k])*sigmoid(l->beta[k]*x))*x; break;
                default: h[k] = x; break;
                }
            }
        }
        const struct layer *last = &net->layers[net->count-1];
        const double *last_h = work + activation[net->count];
        for (size_t k = 0; k < last->out; ++k) {
            size_t i = net->offset + k;
            double y = last_h[k] * m->std[i] + m->mean[i], derivative = m->std[i];
            if (m->transform == ASINH_STD) derivative *= cosh(y) * m->scale[i];
            else if (m->transform == LOG10_POSITIVE) {
                double power = pow(10, y);
                derivative *= power - m->floor > m->floor ? log(10.) * power : 0.;
            }
            delta[k] = cotangent[i] * derivative;
            if (!isfinite(delta[k])) return fail(error, "Nonfinite inverse-transform gradient");
        }
        for (size_t jj = net->count; jj > 0; --jj) {
            size_t j = jj-1;
            const struct layer *l = &net->layers[j];
            const double *z = work + affine[j], *h = work + activation[j+1];
            for (size_t k = 0; k < l->out; ++k) {
                double slope = 1.;
                switch (l->activation) {
                case RELU: slope = z[k] > 0 ? 1. : 0.; break;
                case TANH: slope = 1.-h[k]*h[k]; break;
                case LOGISTIC: slope = h[k]*(1.-h[k]); break;
                case GATED: {
                    double sig = sigmoid(l->beta[k]*z[k]);
                    slope = l->gamma[k] + (1.-l->gamma[k])*(sig+l->beta[k]*z[k]*sig*(1.-sig));
                    break;
                }
                default: break;
                }
                delta[k] *= slope;
            }
            for (size_t i = 0; i < l->in; ++i) {
                double value = 0.;
                for (size_t k = 0; k < l->out; ++k) value += l->weights[i*l->out+k] * delta[k];
                previous[i] = value;
            }
            double *swap = delta; delta = previous; previous = swap;
        }
        for (size_t i = 0; i < np; ++i) {
            gradient[i] += delta[i] / m->parameters[i].std;
            if (!isfinite(gradient[i])) return fail(error, "Nonfinite emulator parameter gradient");
        }
    }
    return FKPT2_OK;
}

int fkpt2_emulator_gaussian(const double *prediction, size_t ny,
                            const size_t *indices, const double *data,
                            const double *lower, size_t count,
                            double *scratch, double *loglike, char *error)
{
    if (error != NULL) *error = 0;
    if (prediction == NULL || data == NULL || lower == NULL || scratch == NULL ||
        loglike == NULL || !count || count > SIZE_MAX / count / sizeof(double))
        return fail(error, "Invalid Gaussian likelihood buffers");
    double chi2 = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t k = indices == NULL ? i : indices[i];
        if (k >= ny || !isfinite(prediction[k]) || !isfinite(data[i]))
            return fail(error, "Invalid Gaussian data or prediction index");
        double v = data[i] - prediction[k];
        for (size_t j = 0; j < i; ++j) v -= lower[i*count+j] * scratch[j];
        double d = lower[i*count+i];
        if (!isfinite(d) || d <= 0 || !isfinite(v))
            return fail(error, "Invalid covariance Cholesky factor");
        scratch[i] = v / d;
        chi2 += scratch[i] * scratch[i];
    }
    if (!isfinite(chi2)) return fail(error, "Nonfinite Gaussian chi-square");
    *loglike = -0.5 * chi2;
    return FKPT2_OK;
}
