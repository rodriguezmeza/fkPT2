/* Controlled loop comparison only: no change to registered/native models.
 * Clone the selected model after input preparation, then optionally use EdS
 * time coefficients and/or an externally supplied no-wiggle spectrum.
 */
#include "fkpt2_internal.h"
#include "fkpt2_addon.h"
#include "protodefs.h"

struct probe {
    struct cmdline_data cmd;
    struct global_data gd;
    const char *prefix, *nowiggle, *full;
    int eds, separate, radial_steps;
};

static void write_rows(struct probe *p, const char *suffix, int kind)
{
    char path[4096];
    snprintf(path,sizeof(path),"%s_%s.txt",p->prefix,suffix);
    FILE *out=fopen(path,"w");
    if (!out) fkpt2_work_raise("Cannot open probe output");
    const int cols=kind==0 ? FKPT2_LINEAR_COLUMNS : FKPT2_LOOP_COLUMNS;
    const int rows=kind==0 ? nPSLT : p->cmd.Nk;
    for (int i=0;i<rows;++i) {
        double row[FKPT2_LOOP_COLUMNS];
        if (kind==0) fkpt2_linear_row(i+1,row);
        else fkpt2_loop_row(kind==1 ? &kFArrays : &kFArrays_nw,i,p->gd.f0,row);
        for (int j=0;j<cols;++j) fprintf(out,"%s%.17g",j ? " " : "",row[j]);
        fputc('\n',out);
    }
    fclose(out);
}

static int solve(void *state)
{
    struct probe *p=state;
    if (fkpt2_prepare(&p->cmd,&p->gd,FALSE,NULL,NULL,0)==FAILURE) return FAILURE;
    /* A quadrature-refinement control on the SAME 800-point spline. The
     * public CLI limits nquadSteps to the input-grid size during prepare. */
    if (p->radial_steps) p->cmd.nquadSteps=p->radial_steps;
    struct fkpt2_gravity_model controlled=*p->gd.model;
    if (p->eds) controlled.eds_loop_kernels=true;
    controlled.separate_velocity_dispersion=p->separate!=0;
    p->gd.model=&controlled;
    if (p->full) {
        FILE *in=fopen(p->full,"r");
        if (!in) fkpt2_work_raise("Cannot read full-spectrum override");
        for (int i=1;i<=nPSLT;++i) {
            double k,power;
            if (fscanf(in,"%lf %lf",&k,&power)!=2 || fabs(k/kPS[i]-1)>1e-12 || !(power>0))
                fkpt2_work_raise("Full-spectrum override must match the prepared native grid");
            pPS[i]=power;
        }
        fclose(in);
        spline(kPS,pPS,nPSLT,1e30,1e30,pPS2);
    }
    if (p->nowiggle) {
        FILE *in=fopen(p->nowiggle,"r");
        if (!in) fkpt2_work_raise("Cannot read common no-wiggle spectrum");
        for (int i=1;i<=nPSLT;++i) {
            double k,power;
            if (fscanf(in,"%lf %lf",&k,&power)!=2 || fabs(k/kPS[i]-1)>1e-12 || !(power>0))
                fkpt2_work_raise("No-wiggle override must match the prepared native grid");
            pPS_nw[i]=power;
        }
        fclose(in);
        spline(kPS,pPS_nw,nPSLT,1e30,1e30,pPS2_nw);
    }
    fkpt2_solve(&p->cmd,&p->gd);
    write_rows(p,"linear",0);write_rows(p,"loops",1);write_rows(p,"loops_nw",2);
    char path[4096];snprintf(path,sizeof(path),"%s_constants.txt",p->prefix);
    FILE *out=fopen(path,"w");if(!out) fkpt2_work_raise("Cannot open constants output");
    fprintf(out,"%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
        p->gd.f0,p->gd.sigma2v,p->gd.sigma2v_nw,p->gd.Sigma2,p->gd.deltaSigma2,p->gd.sigma8,
        KA_LCDM,KAp_LCDM,KR1_LCDM,KR1p_LCDM);fclose(out);
    return SUCCESS;
}

int main(int argc,char **argv)
{
    struct probe p={0};fkpt2_option options[argc];size_t n=0;
    for (int i=1;i<argc;++i) {
        char *s=strchr(argv[i],'=');if(!s) return 2;*s='\0';const char *v=s+1;
        if (!strcmp(argv[i],"probe_prefix"))p.prefix=v;
        else if (!strcmp(argv[i],"probe_nw"))p.nowiggle=v;
        else if (!strcmp(argv[i],"probe_full"))p.full=v;
        else if (!strcmp(argv[i],"probe_eds"))p.eds=atoi(v);
        else if (!strcmp(argv[i],"probe_separate"))p.separate=atoi(v);
        else if (!strcmp(argv[i],"probe_radial"))p.radial_steps=atoi(v);
        else options[n++]=(fkpt2_option){argv[i],v};
    }
    if (!p.prefix || p.radial_steps<0 || p.radial_steps>100000) return 2;
    int status=fkpt2_read_options(&p.cmd,options,n);
    if(status==SUCCESS)status=fkpt2_with_workspace(solve,&p,p.cmd.error_message,sizeof(p.cmd.error_message));
    if(p.gd.outlog)fclose(p.gd.outlog);
    if(status!=SUCCESS)fprintf(stderr,"%s\n",p.cmd.error_message);
    free_run_parameters(&p.cmd);
    return status==SUCCESS ? 0 : 1;
}
