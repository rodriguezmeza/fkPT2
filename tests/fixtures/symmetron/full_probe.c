#include "fkpt2_addon.h"
#include "fkpt2_internal.h"
#include "protodefs.h"
#include "../../../addons/model_SymmetronFull/symmetron_full.h"

static int sample(void *data)
{
    struct cmdline_data *cmd=data;
    struct global_data gd={.xnow=cmd->x,.xstop=-log1p(cmd->zout),
                           .ol=1-cmd->om,.dx=0.1};
    integration_method_string_to_int(cmd,&gd,cmd->integration_method,&gd.method_int);
    if (set_model(cmd,&gd)==FAILURE) return FAILURE;
    gd.f0=f_growth(cmd,&gd,0);
    gd.model->prepare_kernels(cmd,&gd);
    const double configurations[][3]={{0.1,0.07,0.3},{0.02,0.4,-0.7},
        {0.3,0.3,0.99},{0.3,0.3,-0.99},{0.001,0.5,0.6},{0.1,0.1,-1}};
    for (size_t i=0;i<sizeof(configurations)/sizeof(*configurations);++i) {
        const double *q=configurations[i];
        const struct fkpt2_kernels2 f=gd.model->kernels2(cmd,&gd,q[0],q[1],q[2]);
        const struct fkpt2_kernels2 swapped=gd.model->kernels2(cmd,&gd,q[1],q[0],q[2]);
        printf("second %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
               q[0],q[1],q[2],f.F2,f.G2,swapped.F2,swapped.G2);
        if (q[2] > -1) {
            const struct fkpt2_kernels3 h=gd.model->kernels3(cmd,&gd,q[0],q[1],q[2]);
            const struct fkpt2_kernels3 reversed=gd.model->kernels3(cmd,&gd,q[0],q[1],-q[2]);
            printf("third %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                q[0],q[1],q[2],h.F3,h.G3,h.F2minus,h.G2minus,reversed.F3,reversed.G3);
        }
    }
    /* Production regression: the UV-suppressed F3 passes through zero.
     * It requires an absolute roundoff bound, not relative accuracy on zero. */
    const double uvk=2.1102548143225544e-5, uvp=6.4174175477286006;
    const double uvx=-0.8650633666889845;
    const struct fkpt2_kernels2 uv2=gd.model->kernels2(cmd,&gd,uvk,uvp,uvx);
    const struct fkpt2_kernels3 uv3=gd.model->kernels3(cmd,&gd,uvk,uvp,uvx);
    const struct fkpt2_kernels3 uvrev=gd.model->kernels3(cmd,&gd,uvk,uvp,-uvx);
    printf("roundoff %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
           uvk,uvp,uvx,uv2.F2,uv2.G2,uv3.F3,uv3.G3,uvrev.F3,uvrev.G3);
    /* Integer Fourier vectors: (1,0,0), (0,2,0), (-1,1,1), times 0.1;
     * and the collapsed (k,p,-p) configuration. */
    const double modes[][3]={{0.01,0.04,0.03},{0.01,0.04,0.04}};
    const double pairs[][3]={{0.11,0.02,0.05},{0,0.05,0.05}};
    const double total[]={0.1,0.01};
    const double transition=log(gd.model_options[2]);
    const double times[]={transition-0.01,transition,nextafter(transition,INFINITY),
                            transition+1e-7,transition+0.1,gd.xstop};
    for (size_t i=0;i<sizeof(times)/sizeof(*times);++i)
        for (int j=0;j<2;++j)
            printf("vertex %.17g %d %.17g %.17g\n",times[i],j,
                fkpt2_symmetron_gamma2(cmd,&gd,times[i],modes[j][0],modes[j][1],pairs[j][2]),
                fkpt2_symmetron_gamma3(cmd,&gd,times[i],modes[j],pairs[j],total[j]));
    return SUCCESS;
}
int main(int argc,char **argv)
{
    fkpt2_option options[argc];
    options[0]=(fkpt2_option){"model","SymmetronFull"};
    for (int i=1;i<argc;++i) {
        char *s=strchr(argv[i],'=');
        if (!s) return 2;
        *s='\0'; options[i]=(fkpt2_option){argv[i],s+1};
    }
    struct cmdline_data cmd={0};
    int status=fkpt2_read_options(&cmd,options,(size_t)argc);
    if (status==SUCCESS)
        status=fkpt2_with_workspace(sample,&cmd,cmd.error_message,sizeof(cmd.error_message));
    if (status!=SUCCESS) fprintf(stderr,"%s\n",cmd.error_message);
    free_run_parameters(&cmd);
    return status==SUCCESS ? 0 : 1;
}
