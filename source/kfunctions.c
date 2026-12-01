/*==============================================================================
 MODULE: kfunctions.c                [fkPT2]
 Written by: Mario A. Rodriguez-Meza
 Starting date: 31 october 2025
 Purpose: routines to compute k functions
 Language: C
 Use: 'compute_kfunctions(cmd, gd);'
 Mayor revisions:
 ==============================================================================*/
//        1          2          3          4        ^ 5          6          7

#include "fkpt2_internal.h"
#include "fkpt2_addon.h"
#include "protodefs.h"
#include "models.h"

extern const struct fkpt2_gravity_model fkpt2_lcdm_model;

local void quadrature(real ki);
local void k_functions(struct cmdline_data* cmd, struct global_data* gd);

local real Interpolation_nr(real k, double kPS[], double pPS[], int nPS, double pPS2[]);

local real get_sigma8(void);

local real sigma2L_function_int(struct cmdline_data* cmd, struct global_data* gd, real y);
local real Sigma2_int(struct cmdline_data* cmd, struct global_data* gd, real y);
local real deltaSigma2_int(struct cmdline_data* cmd, struct global_data* gd, real y);
local real sigma2v_function_int(struct cmdline_data* cmd, struct global_data* gd, real y);
local void sigma_constants(struct cmdline_data* cmd, struct global_data* gd);

#define KMIN    1.0e-20

global void compute_kfunctions(struct cmdline_data* cmd,
                               struct global_data* gd)
{
    stream outstrQsRs, outtables;
    real dk;
    real bTime;
    real kBAOmin=0.005, kBAOmax=1.0, epsquadsave;
    int iBAOmin, iBAOmax;
    global_D2v2_ptr ptmp;
    global_D3v2_ptr ptmpR1;
    real fR0save;

    bTime = second();
 
    if (gd->model->eds_loop_kernels) {
        KA_LCDM = KB_LCDM = KR1_LCDM = KR1p_LCDM = 1.0;
        KAp_LCDM = 0.0;
    } else {
        struct global_data kernel_gd = *gd;
        struct global_data *kernel_state = gd;
        if (gd->model->lcdm_loop_kernels || gd->model->kernels2 != NULL) {
            kernel_gd.model = &fkpt2_lcdm_model;
            kernel_gd.gravity = fkpt2_lcdm_model.hooks;
            kernel_state = &kernel_gd;
        }
        ptmp = DsSecondOrder_func(cmd, kernel_state, KMIN, KMIN, KMIN);
        KA_LCDM = DA2D2(ptmp) / ( (3.0/7.0) * Dpk1D2(ptmp) * Dpk2D2(ptmp) );
        KAp_LCDM = DA2primeD2(ptmp)
                    / ( (3.0/7.0) * Dpk1D2(ptmp) * Dpk2D2(ptmp) ) -
                   2.0 * DA2D2(ptmp)
                    / ( (3.0/7.0) * Dpk1D2(ptmp) * Dpk2D2(ptmp) )* gd->f0;
        KB_LCDM = KA_LCDM;

        ptmpR1 = DsThirdOrder_func(cmd, kernel_state, 0.0000001, KMIN, KMIN);
        KR1_LCDM = (21.0/5.0)*D3symmD3(ptmpR1)
            /( DpkD3(ptmpR1)*DppD3(ptmpR1)*DppD3(ptmpR1) );
        KR1p_LCDM = (21.0/5.0)*D3symmprimeD3(ptmpR1)
            /( DpkD3(ptmpR1)*DppD3(ptmpR1)*DppD3(ptmpR1) )/(3.*gd->f0);

        fkpt2_work_free(ptmpR1);
        fkpt2_work_free(ptmp);
    }

    gd->sigma8 = get_sigma8();
	if(cmd->verbose==3) fprintf(stdout,"%g\n",gd->sigma8);

    sigma_constants(cmd, gd);
    if (gd->model->prepare_kernels != NULL)
        gd->model->prepare_kernels(cmd, gd);
    
    if(cmd->verbose==1){    
		fprintf(stdout,"\nA_LCDM=%g, Ap_LCDM=%g, KR1_LCDM = %g, KR1p_LCDM = %g"
					,KA_LCDM, KAp_LCDM, KR1_LCDM, KR1p_LCDM);
		fprintf(stdout,"\ns2psi = %g,   s2v = %g,   Sigma2 = %g,   deltaSigma2 = %g",
			gd->sigma2L, gd->sigma2v, gd->Sigma2, gd->deltaSigma2);
			
		fprintf(stdout,"\nk-functions:");
		fprintf(stdout," Nk=%d values from kmin=%g to kmax=%g ",
            cmd->Nk, cmd->kmin, cmd->kmax);   		
    };

    k_functions(cmd, gd);

    if(cmd->verbose==1) fprintf(stdout,
                               "\n...time = %g seconds",second()-bTime);

}
#undef KMIN

struct k_function_grid {
    struct cmdline_data *cmd;
    struct global_data *gd;
    real dk;
};

static void save_k_function_row(global_kFArrays *arrays, int index, const global_kFs *loops,
                                real ki, real pkl, real fk)
{
    arrays->kT[index] = ki;
    arrays->P22ddT[index] = loops->P22dd;
    arrays->P22duT[index] = loops->P22du;
    arrays->P22uuT[index] = loops->P22uu;
    arrays->I1udd1AT[index] = loops->I1udd1A;
    arrays->I2uud1AT[index] = loops->I2uud1A;
    arrays->I2uud2AT[index] = loops->I2uud2A;
    arrays->I3uuu2AT[index] = loops->I3uuu2A;
    arrays->I3uuu3AT[index] = loops->I3uuu3A;
    arrays->I2uudd1BpCT[index] = loops->I2uudd1BpC;
    arrays->I2uudd2BpCT[index] = loops->I2uudd2BpC;
    arrays->I3uuud2BpCT[index] = loops->I3uuud2BpC;
    arrays->I3uuud3BpCT[index] = loops->I3uuud3BpC;
    arrays->I4uuuu2BpCT[index] = loops->I4uuuu2BpC;
    arrays->I4uuuu3BpCT[index] = loops->I4uuuu3BpC;
    arrays->I4uuuu4BpCT[index] = loops->I4uuuu4BpC;
    arrays->Pb1b2T[index] = loops->Pb1b2;
    arrays->Pb1bs2T[index] = loops->Pb1bs2;
    arrays->Pb22T[index] = loops->Pb22;
    arrays->Pb2s2T[index] = loops->Pb2s2;
    arrays->Ps22T[index] = loops->Ps22;
    arrays->Pb2thetaT[index] = loops->Pb2theta;
    arrays->Pbs2thetaT[index] = loops->Pbs2theta;
    arrays->P13ddT[index] = loops->P13dd;
    arrays->P13duT[index] = loops->P13du;
    arrays->P13uuT[index] = loops->P13uu;
    arrays->sigma32PSLT[index] = loops->sigma32PSL;
    arrays->pklT[index] = pkl;
    arrays->fkT[index] = fk;
}

static void k_function_row(void *state, int index)
{
    const struct k_function_grid *grid = state;
    struct cmdline_data *cmd = grid->cmd;
    struct global_data *gd = grid->gd;
    const real kval = rlog10(cmd->kmin) + grid->dk * (real)index;
    const real ki = rpow(10.0, kval);
    const global_kFs qrs = ki_functions_driver(cmd, gd, ki, kPS, pPS, nPSLT, pPS2);
    const global_kFs qrs_nw = ki_functions_driver(cmd, gd, ki, kPS, pPS_nw, nPSLT, pPS2_nw);
    const real pkl = psInterpolation_nr(ki, kPS, pPS, nPSLT);
    const real fk = Interpolation_nr(ki, kPS, fkT, nPSLT, fkT2);
    const real pkl_nw = Interpolation_nr(ki, kPS, pPS_nw, nPSLT, pPS2_nw);
    save_k_function_row(&kFArrays, index, &qrs, ki, pkl, fk);
    save_k_function_row(&kFArrays_nw, index, &qrs_nw, ki, pkl_nw, fk);
}

local void k_functions(struct cmdline_data *cmd, struct global_data *gd)
{
    const real dk = rlog10(cmd->kmax / cmd->kmin) / (real)(cmd->Nk - 1);
    struct k_function_grid grid = {cmd, gd, dk};
    fkpt2_parallel_for(cmd->Nk, cmd->numthreads, k_function_row, &grid);
}

#define QROMBERG     qromo
#define KK  5

//Modificacion-LCDMfk
// Q and R functions quadrature
// kk is the inner integration moment: 
// kk = k * r, so usual notation kk = p
//~ global_kFs ki_functions(real eta, real ki)
global_kFs ki_functions(struct cmdline_data* cmd, struct global_data* gd,
                        real ki, double kPKL[], double pPKL[], int nPKLT,
                        double pPKL2[])
{
    int i, j;
    real pkl_k;
     
    real PSLA, PSLB, psl;
	real fk, fp, fkmp, pklp, pklkmp;
    real rmin, rmax;
    real r, deltar, r2, y, y2;
    real mumin, mumax;
    real x, w, x2;
    real psl1;
    int Nx, nGL;
    real ypi, dk;
    real *xxGL, *wwGL, *xGL, *wGL;
    real kmin, kmax, pmin, pmax;
	real AngleEvQ, S2evQ, G2evQ, F2evQ, G2evR, F2evR; 
	real Gamma2evR, Gamma2fevR, C3Gamma3, C3Gamma3f, G3K, F3K, AngleEvR; 
    const real A = KA_LCDM, ApOverf0 = KAp_LCDM / gd->f0;
    const real CFD3 = KR1_LCDM, CFD3p = KR1p_LCDM;

	real P22dd_p =0.0, P22dd_A = 0.0, P22dd_B = 0.0;
    real P22du_p =0.0, P22du_A = 0.0, P22du_B = 0.0;
    real P22uu_p =0.0, P22uu_A = 0.0, P22uu_B = 0.0;
    
    real I1udd1tA_p =0.0, I1udd1tA_A = 0.0, I1udd1tA_B = 0.0;
    real I2uud1tA_p =0.0, I2uud1tA_A = 0.0, I2uud1tA_B = 0.0;
    real I2uud2tA_p =0.0, I2uud2tA_A = 0.0, I2uud2tA_B = 0.0;
    real I3uuu2tA_p =0.0, I3uuu2tA_A = 0.0, I3uuu2tA_B = 0.0;
    real I3uuu3tA_p =0.0, I3uuu3tA_A = 0.0, I3uuu3tA_B = 0.0;
    
    real I2uudd1BpC_p =0.0, I2uudd1BpC_A =0.0, I2uudd1BpC_B =0.0;
    real I2uudd2BpC_p =0.0, I2uudd2BpC_A =0.0, I2uudd2BpC_B =0.0 ;
    real I3uuud2BpC_p =0.0, I3uuud2BpC_A =0.0, I3uuud2BpC_B =0.0 ;
    real I3uuud3BpC_p =0.0, I3uuud3BpC_A =0.0, I3uuud3BpC_B =0.0 ;
    real I4uuuu2BpC_p =0.0, I4uuuu2BpC_A =0.0, I4uuuu2BpC_B =0.0 ;
    real I4uuuu3BpC_p =0.0, I4uuuu3BpC_A =0.0, I4uuuu3BpC_B =0.0 ;
    real I4uuuu4BpC_p =0.0, I4uuuu4BpC_A =0.0, I4uuuu4BpC_B =0.0 ;
      
    real  Pb1b2_p=0.0,     Pb1b2_A =0.0,     Pb1b2_B =0.0;
    real  Pb1bs2_p=0.0,    Pb1bs2_A =0.0,    Pb1bs2_B =0.0; 
    real  Pb22_p=0.0,      Pb22_A =0.0,      Pb22_B =0.0; 
    real  Pb2s2_p=0.0,     Pb2s2_A =0.0,     Pb2s2_B =0.0; 
    real  Ps22_p=0.0,      Ps22_A =0.0,      Ps22_B =0.0; 
    real  Pb2theta_p=0.0,  Pb2theta_A =0.0,  Pb2theta_B =0.0; 
    real  Pbs2theta_p=0.0, Pbs2theta_A =0.0, Pbs2theta_B =0.0; 

    real KP22dd, KP22du, KP22uu;
    real KI1udd1tA, KI2uud1tA, KI2uud2tA, KI3uuu2tA, KI3uuu3tA;
    real KI2uudd1BpC, KI2uudd2BpC, KI3uuud2BpC, KI3uuud3BpC; 
    real KI4uuuu2BpC, KI4uuuu3BpC, KI4uuuu4BpC;
    real KPb1b2, KPb1bs2, KPb22, KPb2s2, KPs22, KPb2theta, KPbs2theta;
    
	real P13dd_p =0.0, P13dd_A = 0.0, P13dd_B = 0.0;
    real P13du_p =0.0, P13du_A = 0.0, P13du_B = 0.0;
    real P13uu_p =0.0, P13uu_A = 0.0, P13uu_B = 0.0;

    real sigma32PSL_p =0.0, sigma32PSL_A = 0.0, sigma32PSL_B = 0.0;
    
    real I1udd1a_p =0.0, I1udd1a_A = 0.0, I1udd1a_B = 0.0;
    real I2uud1a_p =0.0, I2uud1a_A = 0.0, I2uud1a_B = 0.0;
    real I2uud2a_p =0.0, I2uud2a_A = 0.0, I2uud2a_B = 0.0;
    real I3uuu2a_p =0.0, I3uuu2a_A = 0.0, I3uuu2a_B = 0.0;
    real I3uuu3a_p =0.0, I3uuu3a_A = 0.0, I3uuu3a_B = 0.0;
    
    real KP13dd, KP13du, KP13uu, Ksigma32PSL;
    real KI1udd1a, KI2uud1a, KI2uud2a, KI3uuu2a, KI3uuu3a;
    
    real *kk, *dkk;
    //
    pointPSTableptr p;
    //
    global_kFs loops = {0};
    global_kFs_ptr QRstmp = &loops;

    kmin = kPS[1];
    kmax = kPS[nPSLT];
    pmin = MAX(kmin,0.01*cmd->kmin);
    pmax = MIN(kmax,16.0*cmd->kmax);

    dk = (rlog10(pmax) - rlog10(pmin))/((real)(cmd->nquadSteps - 1));
    kk=dvector(1,cmd->nquadSteps);
    dkk=dvector(1,cmd->nquadSteps);
    kk[1] = rpow(10.0,rlog10(pmin));
    for (i=2; i<cmd->nquadSteps; i++) {
        ypi = rlog10(pmin) + dk*((real)(i - 1));
        kk[i] = rpow(10.0,ypi);
        dkk[i] = (kk[i]-kk[i-1]);
    }

// Q functions
    PSLA = 0.0;
    rmax = kmax/ki;
    rmin = kmin/ki;
    Nx=10;
    xxGL=dvector(1,Nx);
    wwGL=dvector(1,Nx);
    
	for (i=2; i<cmd->nquadSteps; i++) {
		r = kk[i]/ki;
        r2= r*r;
		PSLB = Interpolation_nr(kk[i], kPKL, pPKL, nPKLT, pPKL2);
		
		pklp=PSLB;
		fp = Interpolation_nr(kk[i], kPS, fkT, nPSLT, fkT2);
		fp /= gd->f0;
		mumin = MAX( -1.0, (1.0 + rsqr(r) - rsqr(rmax)) / (2.0*r)  );
		mumax = MIN(   1.0, (1.0  + rsqr(r) - rsqr(rmin)) / (2.0*r)  );
        
		if (r>=0.5)
			mumax = 0.5/r;
			gauleg(mumin,mumax,xxGL,wwGL,Nx);
        for (j=1; j<=Nx; j++) {
            x = xxGL[j];
            w = wwGL[j];
            x2= x*x;
            
            y2=1.0 + r2 - 2.0 * r * x;
            y = rsqrt(y2);
            psl = Interpolation_nr(ki * y, kPKL, pPKL, nPKLT, pPKL2); 
            pklkmp=psl;
			fkmp = Interpolation_nr(ki * y, kPS, fkT, nPSLT, fkT2);
			fkmp /= gd->f0;
			 
			AngleEvQ = (x - r)/y;
			S2evQ = AngleEvQ *AngleEvQ - 1./3.;
			F2evQ = 1./2. + 3./14. * A
                    + (1./2. - 3./14. * A) * AngleEvQ*AngleEvQ +
					AngleEvQ / 2. * (y/r + r/y);
			G2evQ = 3./14. * A * (fp + fkmp) + 3./14. * ApOverf0 
					+ (1./2. * (fp + fkmp) - 3./14. *  A *  (fp + fkmp) - 
					3./14. * ApOverf0)*AngleEvQ*AngleEvQ  
					+ AngleEvQ/2. *  (fkmp * y/r + fp * r/y);
			

            if (gd->model->kernels2 != NULL) {
                const struct fkpt2_kernels2 full =
                    gd->model->kernels2(cmd, gd, kk[i], ki*y, AngleEvQ);
                F2evQ = full.F2;
                G2evQ = full.G2;
            }
			KP22dd = 2*r2*F2evQ*F2evQ;
			KP22du = 2*r2*F2evQ*G2evQ;
			KP22uu = 2*r2*G2evQ*G2evQ;
// A
			KI1udd1tA = 2.* (fp * r * x
                             + fkmp * r2 * (1. - r * x)/y2 ) * F2evQ ;

			KI2uud1tA = - fp*fkmp * r2 *(1. - x2)/y2 * F2evQ;

			KI2uud2tA = 2.* (fp* r * x + fkmp *  r2*(1. - r * x)/y2) * G2evQ + 
						fp * fkmp * ( r2*(1. - 3.* x2)
                                     + 2.* r * x )/y2 * F2evQ;
						
			KI3uuu2tA = fp * fkmp *  r2 * (x2 - 1.)/y2 * G2evQ ;

			KI3uuu3tA = fp * fkmp * ( r2*(1. - 3.* x2)
                                     + 2.* r * x )/y2 * G2evQ;
     
// B+C
			KI2uudd1BpC = 1/4. * (1.-x2)*(fp*fp + fkmp*fkmp*r2*r2/y2/y2)
						+ fkmp*fp *r2 *(-1.+x2)/y2/2.; //Modificacion_Julio1
			
			KI2uudd2BpC = ( fp*fp*(-1. + 3.*x2) + 
				 2 * fkmp * fp*r * (r + 2*x - 3*r*x2) / y2 + 
				 fkmp * fkmp * r2*
				  ( 2 - 4*r*x + r2*(-1 + 3*x2) )/(y2*y2)    )/4. ;
  
			KI3uuud2BpC = -(   fkmp*fp*(fkmp*(-2 + 3*r*x)*r2 - 
				 fp*(-1 + 3*r*x)*(1 - 2*r*x + r2))*(-1 + x2 )    )/ (2.* y2*y2)  ; 
  
  			KI3uuud3BpC =   (  fkmp*fp*( -(fp*(1 - 2*r*x + r2)*(1 - 3*x2 + r*x*(-3 + 5*x2))) + 
				   fkmp*r*(2*x + r*(2 - 6*x2 + r*x*(-3 + 5*x2))) ) ) / (2.* y2*y2)  ;
				    
			KI4uuuu2BpC =  (3*rpow(fkmp,2)*rpow(fp,2)*r2*rpow(-1 + x2,2)) / (16. *y2*y2 )  ;         
				   
			KI4uuuu3BpC = -(rpow(fkmp,2)*rpow(fp,2)*(-1 + x2)*
				  (2 + 3*r*(-4*x + r*(-1 + 5*x2))))  / (8. *y2*y2 );
				   
			KI4uuuu4BpC =  (rpow(fkmp,2)*rpow(fp,2)*(-4 + 8*r*x*(3 - 5*x2)
                    + 12*x2 + r2*(3 - 30*x2 + 35*rpow(x,4))))  / (16. *y2*y2 );

  // Bias    
       
			KPb1b2  = r2 * F2evQ;
			KPb1bs2 = r2 * F2evQ*S2evQ;
			KPb22   = 1./2. * r2 * (1./2. * (1. - pklp/pklkmp) 
							+ 1./2. * (1. - pklkmp/pklp));
			KPb2s2  = 1./2. * r2 * (  1./2.* (S2evQ - 2./3. * pklp/pklkmp) 
							        + 1./2.* (S2evQ - 2./3. * pklkmp/pklp));
			KPs22   = 1./2. * r2 * (1./2. * (S2evQ * S2evQ - 4./9. * pklp/pklkmp) 
							+ 1./2.* (S2evQ * S2evQ - 4./9. * pklkmp/pklp));
			KPb2theta  = r2 * G2evQ;
			KPbs2theta = r2 * S2evQ * G2evQ;      
       
            //
    
            P22dd_B +=   w*KP22dd*psl;
            P22du_B +=   w*KP22du*psl;
            P22uu_B +=   w*KP22uu*psl;
            
            I1udd1tA_B +=   w*KI1udd1tA*psl;
            I2uud1tA_B +=   w*KI2uud1tA*psl;
            I2uud2tA_B +=   w*KI2uud2tA*psl;
            I3uuu2tA_B +=   w*KI3uuu2tA*psl;
            I3uuu3tA_B +=   w*KI3uuu3tA*psl;
          
            I2uudd1BpC_B +=   w*KI2uudd1BpC*psl;
            I2uudd2BpC_B +=   w*KI2uudd2BpC*psl;
            I3uuud2BpC_B +=   w*KI3uuud2BpC*psl;
            I3uuud3BpC_B +=   w*KI3uuud3BpC*psl;
            I4uuuu2BpC_B +=   w*KI4uuuu2BpC*psl;
            I4uuuu3BpC_B +=   w*KI4uuuu3BpC*psl;
            I4uuuu4BpC_B +=   w*KI4uuuu4BpC*psl;

            
            Pb1b2_B     +=   w*KPb1b2*psl;
            Pb1bs2_B    +=   w*KPb1bs2*psl;
            Pb22_B      +=   w*KPb22*psl;
            Pb2s2_B     +=   w*KPb2s2*psl;
            Ps22_B      +=   w*KPs22*psl;
            Pb2theta_B  +=   w*KPb2theta*psl;
            Pbs2theta_B +=   w*KPbs2theta*psl;

        }
        
        P22dd_p   += dkk[i]*(P22dd_A*PSLA + P22dd_B*PSLB)/2.0;
        P22du_p   += dkk[i]*(P22du_A*PSLA + P22du_B*PSLB)/2.0;
        P22uu_p   += dkk[i]*(P22uu_A*PSLA + P22uu_B*PSLB)/2.0;
        
        I1udd1tA_p   += dkk[i]*(I1udd1tA_A*PSLA + I1udd1tA_B*PSLB)/2.0;
        I2uud1tA_p   += dkk[i]*(I2uud1tA_A*PSLA + I2uud1tA_B*PSLB)/2.0;
        I2uud2tA_p   += dkk[i]*(I2uud2tA_A*PSLA + I2uud2tA_B*PSLB)/2.0;
        I3uuu2tA_p   += dkk[i]*(I3uuu2tA_A*PSLA + I3uuu2tA_B*PSLB)/2.0;
        I3uuu3tA_p   += dkk[i]*(I3uuu3tA_A*PSLA + I3uuu3tA_B*PSLB)/2.0;
        
        I2uudd1BpC_p   += dkk[i]*(I2uudd1BpC_A*PSLA + I2uudd1BpC_B*PSLB)/2.0;
        I2uudd2BpC_p   += dkk[i]*(I2uudd2BpC_A*PSLA + I2uudd2BpC_B*PSLB)/2.0;
        I3uuud2BpC_p   += dkk[i]*(I3uuud2BpC_A*PSLA + I3uuud2BpC_B*PSLB)/2.0;
        I3uuud3BpC_p   += dkk[i]*(I3uuud3BpC_A*PSLA + I3uuud3BpC_B*PSLB)/2.0;
        I4uuuu2BpC_p   += dkk[i]*(I4uuuu2BpC_A*PSLA + I4uuuu2BpC_B*PSLB)/2.0;
        I4uuuu3BpC_p   += dkk[i]*(I4uuuu3BpC_A*PSLA + I4uuuu3BpC_B*PSLB)/2.0;
        I4uuuu4BpC_p   += dkk[i]*(I4uuuu4BpC_A*PSLA + I4uuuu4BpC_B*PSLB)/2.0;

        Pb1b2_p       += dkk[i]*(Pb1b2_A    *PSLA + Pb1b2_B    *PSLB)/2.0;
        Pb1bs2_p      += dkk[i]*(Pb1bs2_A   *PSLA + Pb1bs2_B   *PSLB)/2.0;
        Pb22_p        += dkk[i]*(Pb22_A     *PSLA + Pb22_B     *PSLB)/2.0;
        Pb2s2_p       += dkk[i]*(Pb2s2_A    *PSLA + Pb2s2_B    *PSLB)/2.0;
        Ps22_p        += dkk[i]*(Ps22_A     *PSLA + Ps22_B     *PSLB)/2.0;
        Pb2theta_p    += dkk[i]*(Pb2theta_A *PSLA + Pb2theta_B *PSLB)/2.0;
        Pbs2theta_p   += dkk[i]*(Pbs2theta_A*PSLA + Pbs2theta_B*PSLB)/2.0;

     
        P22dd_A =   P22dd_B;      P22dd_B = 0.0;
        P22du_A =   P22du_B;      P22du_B = 0.0;
        P22uu_A =   P22uu_B;      P22uu_B = 0.0;
        
        I1udd1tA_A   =   I1udd1tA_B;        I1udd1tA_B   = 0.0;
        I2uud1tA_A   =   I2uud1tA_B;        I2uud1tA_B   = 0.0;
        I2uud2tA_A   =   I2uud2tA_B;        I2uud2tA_B   = 0.0;
        I3uuu2tA_A   =   I3uuu2tA_B;        I3uuu2tA_B   = 0.0;
        I3uuu3tA_A   =   I3uuu3tA_B;        I3uuu3tA_B   = 0.0;
         
        I2uudd1BpC_A =   I2uudd1BpC_B;      I2uudd1BpC_B = 0.0;
        I2uudd2BpC_A =   I2uudd2BpC_B;      I2uudd2BpC_B = 0.0;
        I3uuud2BpC_A =   I3uuud2BpC_B;      I3uuud2BpC_B = 0.0;
        I3uuud3BpC_A =   I3uuud3BpC_B;      I3uuud3BpC_B = 0.0;
        I4uuuu2BpC_A =   I4uuuu2BpC_B;      I4uuuu2BpC_B = 0.0;
        I4uuuu3BpC_A =   I4uuuu3BpC_B;      I4uuuu3BpC_B = 0.0;
        I4uuuu4BpC_A =   I4uuuu4BpC_B;      I4uuuu4BpC_B = 0.0;
        
        Pb1b2_A     =   Pb1b2_B;        Pb1b2_B     = 0.0;
        Pb1bs2_A    =   Pb1bs2_B;       Pb1bs2_B    = 0.0;
        Pb22_A      =   Pb22_B;         Pb22_B      = 0.0;
        Pb2s2_A     =   Pb2s2_B;        Pb2s2_B     = 0.0;
        Ps22_A      =   Ps22_B;         Ps22_B      = 0.0;
        Pb2theta_A  =   Pb2theta_B;     Pb2theta_B  = 0.0;
        Pbs2theta_A =   Pbs2theta_B;    Pbs2theta_B = 0.0;
       
 
        
        
        PSLA = PSLB;
    }
		
	P22dd_p   *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	P22du_p   *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	P22uu_p   *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
    
	I1udd1tA_p   *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	I2uud1tA_p   *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	I2uud2tA_p   *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	I3uuu2tA_p   *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	I3uuu3tA_p   *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
        
    I2uudd1BpC_p    *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	I2uudd2BpC_p    *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	I3uuud2BpC_p    *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	I3uuud3BpC_p    *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	I4uuuu2BpC_p    *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	I4uuuu3BpC_p    *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	I4uuuu4BpC_p    *= 2.0*(rpow(ki,3)/FOURPI2)/ki;

	Pb1b2_p        *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	Pb1bs2_p       *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	Pb22_p         *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	Pb2s2_p        *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	Ps22_p         *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	Pb2theta_p     *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
	Pbs2theta_p    *= 2.0*(rpow(ki,3)/FOURPI2)/ki;
    
    free_dvector(wwGL,1,Nx);
    free_dvector(xxGL,1,Nx);

//  R functions

    nGL=10;
    xGL=dvector(1,nGL);
    wGL=dvector(1,nGL);
    gauleg(-1.0,1.0,xGL,wGL,nGL);
    
    //~ fk = 1.0; // This is f(k)/f0 we need to interpolate f(k) 
	fk = Interpolation_nr(ki, kPS, fkT, nPSLT, fkT2);
	fk /= gd->f0;    
    for (i=2; i<cmd->nquadSteps; i++) {
        r = kk[i]/ki;
        r2= r*r;
        psl = Interpolation_nr(kk[i], kPKL, pPKL, nPKLT, pPKL2); ;
        fp = Interpolation_nr(kk[i], kPS, fkT, nPSLT, fkT2);
		fp /= gd->f0; 
        for (j=1; j<=nGL; j++) {
            x = xGL[j];
            w = wGL[j];
            x2 =x*x;     
            y2=1.0 + r2 - 2.0 * r * x;
            
            
			Gamma2evR  = A *(1. - x2);
			Gamma2fevR = A *(1. - x2)*(fk + fp)/2. + 1./2. * ApOverf0 *(1 - x2);

			C3Gamma3  = 2.*5./21. * CFD3  *(1 - x2)*(1 - x2)/y2;
			C3Gamma3f = 2.*5./21. * CFD3p *(1 - x2)*(1 - x2)/y2 *(fk + 2 * fp)/3.;

			G3K = C3Gamma3f/ 2. + (2 * Gamma2fevR * x)/(7. * r) - (fk  * x2)/(6 * r2) 
				+ fp * Gamma2evR*(1 - r * x)/(7 * y2) 
				- 1./7.*(fp * Gamma2evR + 2 *Gamma2fevR) * (1. - x2)/y2;
			F3K = C3Gamma3/6. - x2/(6 * r2) + (Gamma2evR * x *(1 - r * x))/(7. *r *y2);
			   
			AngleEvR = -x;
			F2evR = 1./2. + 3./14. * A + (1./2. - 3./14. * A) * AngleEvR*AngleEvR 
				+ AngleEvR/2. *(1./r + r);

			G2evR = 3./14.* A *(fp + fk) + 3./14.* ApOverf0 
				+ ((fp + fk)/2. - 3./14.* A *(fp + fk) - 3./14.* ApOverf0)*AngleEvR*AngleEvR 
				+ AngleEvR/2. * (fk/r + fp * r);             
            
            if (gd->model->kernels3 != NULL) {
                const struct fkpt2_kernels3 full =
                    gd->model->kernels3(cmd, gd, ki, kk[i], x);
                F3K = full.F3;
                G3K = full.G3;
                F2evR = full.F2minus;
                G2evR = full.G2minus;
            }
			KP13dd = 6.* r2 * F3K;
			KP13du = 3.* r2 * G3K + 3.* r2 * F3K * fk;
			KP13uu = 6.* r2 * G3K * fk;

			Ksigma32PSL = ( 5.0* r2 * (7. - 2*r2 + 4*r*x + 6*(-2 + r2)*x2 - 
				12*r*x2*x + 9*x2*x2)) / (24.0 * y2 ) ;
				
			KI1udd1a = 2.*r2*(1 - r * x)/y2 *G2evR + 2*fp *r* x* F2evR ;

			KI2uud1a = -fp * r2 * (1 - x2)/y2*G2evR ;

			KI2uud2a = ( (r2 *(1 - 3.*x2) + 2.* r* x) /y2*fp + 
				  fk*2.*r2*(1 - r * x)/y2)* G2evR + 2*x*r*fp*fk*F2evR;


			KI3uuu2a = fk * KI2uud1a;

			KI3uuu3a = (r2 *(1 - 3.*x2) + 2.* r* x)/y2 * fp*fk * G2evR;              

    
            P13dd_B +=   w*KP13dd*psl;
            P13du_B +=   w*KP13du*psl;
            P13uu_B +=   w*KP13uu*psl;
            
            sigma32PSL_B +=   w*Ksigma32PSL*psl;
            
            I1udd1a_B +=   w*KI1udd1a*psl;
            I2uud1a_B +=   w*KI2uud1a*psl;
            I2uud2a_B +=   w*KI2uud2a*psl;
            I3uuu2a_B +=   w*KI3uuu2a*psl;
            I3uuu3a_B +=   w*KI3uuu3a*psl;           
            
        }
        
        
        
        P13dd_p   += dkk[i]*(P13dd_A + P13dd_B) /  (2.0*ki);
        P13du_p   += dkk[i]*(P13du_A + P13du_B) /  (2.0*ki);
        P13uu_p   += dkk[i]*(P13uu_A + P13uu_B) /  (2.0*ki);
        
        sigma32PSL_p   += dkk[i]*(sigma32PSL_A + sigma32PSL_B) /  (2.0*ki);
        
        I1udd1a_p   += dkk[i]*(I1udd1a_A + I1udd1a_B) /  (2.0*ki);
        I2uud1a_p   += dkk[i]*(I2uud1a_A + I2uud1a_B) /  (2.0*ki);
        I2uud2a_p   += dkk[i]*(I2uud2a_A + I2uud2a_B) /  (2.0*ki);
        I3uuu2a_p   += dkk[i]*(I3uuu2a_A + I3uuu2a_B) /  (2.0*ki);
        I3uuu3a_p   += dkk[i]*(I3uuu3a_A + I3uuu3a_B) /  (2.0*ki);
        
              
        P13dd_A =   P13dd_B;      P13dd_B = 0.0;
        P13du_A =   P13du_B;      P13du_B = 0.0;
        P13uu_A =   P13uu_B;      P13uu_B = 0.0;
        sigma32PSL_A =   sigma32PSL_B;      sigma32PSL_B = 0.0;
        
        I1udd1a_A =   I1udd1a_B;      I1udd1a_B = 0.0;
        I2uud1a_A =   I2uud1a_B;      I2uud1a_B = 0.0;
        I2uud2a_A =   I2uud2a_B;      I2uud2a_B = 0.0;
        I3uuu2a_A =   I3uuu2a_B;      I3uuu2a_B = 0.0;
        I3uuu3a_A =   I3uuu3a_B;      I3uuu3a_B = 0.0;
      
    }

    pkl_k = Interpolation_nr(ki, kPKL, pPKL, nPKLT, pPKL2);
    P13dd_p      *= (rpow(ki,3.0)/FOURPI2)*pkl_k;
    P13du_p      *= (rpow(ki,3.0)/FOURPI2)*pkl_k;
    P13uu_p      *= (rpow(ki,3.0)/FOURPI2)*pkl_k;
    sigma32PSL_p *= (rpow(ki,3.0)/FOURPI2)*pkl_k;
    I1udd1a_p    *= (rpow(ki,3.0)/FOURPI2)*pkl_k;
    I2uud1a_p    *= (rpow(ki,3.0)/FOURPI2)*pkl_k;
    I2uud2a_p    *= (rpow(ki,3.0)/FOURPI2)*pkl_k;
    I3uuu2a_p    *= (rpow(ki,3.0)/FOURPI2)*pkl_k;
    I3uuu3a_p    *= (rpow(ki,3.0)/FOURPI2)*pkl_k;

	kFs(QRstmp)    = ki;
		
	P22dd(  QRstmp)      = P22dd_p;
	P22du(  QRstmp)      = P22du_p;
	P22uu(  QRstmp)      = P22uu_p;
	// A TNS
	I1udd1A(  QRstmp)      = I1udd1tA_p + 2.0*I1udd1a_p;
	I2uud1A(  QRstmp)      = I2uud1tA_p + 2.0*I2uud1a_p;
	I2uud2A(  QRstmp)      = I2uud2tA_p + 2.0*I2uud2a_p;
	I3uuu2A(  QRstmp)      = I3uuu2tA_p + 2.0*I3uuu2a_p;
	I3uuu3A(  QRstmp)      = I3uuu3tA_p + 2.0*I3uuu3a_p;
	// D function: B + C - G
    const real sigma2v = pPKL == pPS_nw ? gd->sigma2v_nw : gd->sigma2v;
	I2uudd1BpC(  QRstmp)   = I2uudd1BpC_p 
								- ki*ki*sigma2v*pkl_k;
	I2uudd2BpC(  QRstmp)   = I2uudd2BpC_p;
	I3uuud2BpC(  QRstmp)   = I3uuud2BpC_p
								- 2.0*ki*ki*sigma2v*fk*pkl_k;
	I3uuud3BpC(  QRstmp)   = I3uuud3BpC_p;
	I4uuuu2BpC(  QRstmp)   = I4uuuu2BpC_p;
	I4uuuu3BpC(  QRstmp)   = I4uuuu3BpC_p
								- ki*ki*sigma2v*fk*fk*pkl_k;
	I4uuuu4BpC(  QRstmp)   = I4uuuu4BpC_p;

	//  Bias
	Pb1b2(    QRstmp) = Pb1b2_p;
	Pb1bs2(   QRstmp) = Pb1bs2_p;
	Pb22(     QRstmp) = Pb22_p;
	Pb2s2(    QRstmp) = Pb2s2_p;
	Ps22(     QRstmp) = Ps22_p;
	Pb2theta( QRstmp) = Pb2theta_p;
	Pbs2theta(QRstmp) = Pbs2theta_p;
	//
	P13dd(  QRstmp)      = P13dd_p;
	P13du(  QRstmp)      = P13du_p;
	P13uu(  QRstmp)      = P13uu_p;
	
	sigma32PSL(QRstmp)   = sigma32PSL_p;

    free_dvector(wGL,1,nGL);
    free_dvector(xGL,1,nGL);
    free_dvector(dkk,1,cmd->nquadSteps);
    free_dvector(kk,1,cmd->nquadSteps);
    
    return *QRstmp;
}

// END Qs and Rs

global global_kFs ki_functions_driver(struct cmdline_data* cmd,
                                      struct global_data* gd, real ki, double
                                      kPKL[], double pPKL[], int nPKLT, double
                                      pPKL2[])
{
    return ki_functions(cmd, gd, ki, kPKL, pPKL, nPKLT, pPKL2);
}

#define ROMO 1
#define NULLMETHOD 0
#define TRAPEZOID 2
#define TRAPEZOID3 5

void quadraturemethod_string_to_int(struct cmdline_data* cmd,
                                    struct global_data* gd, string
                                    method_str,int *method_int)
{
    *method_int=-1;
    if (strcmp(method_str,"romberg") == 0) {
        *method_int = ROMO;
        strcpy(gd->quadraturemethod_comment, "romberg open quadrature method");
    }
//
    if (strcmp(method_str,"trapezoid") == 0) {
        *method_int = TRAPEZOID;
        strcpy(gd->quadraturemethod_comment, "trapezoid quadrature method");
    }
//
    if (strcmp(method_str,"trapezoid3") == 0) {
        *method_int = TRAPEZOID3;
        strcpy(gd->quadraturemethod_comment, "trapezoid3 quadrature method");
    }
//
    if (strnull(method_str)) {
        *method_int = NULLMETHOD;
        strcpy(gd->quadraturemethod_comment,
               "given null quadrature method ... running deafult (trapezoid)");
        fprintf(stdout,
        "\n\tintegration: default integration method (trapezoid)...\n");
    }
//
    if (*method_int == -1) {
        *method_int = TRAPEZOID;
        strcpy(gd->quadraturemethod_comment,
               "Unknown quadrature method ... running deafult (trapezoid)");
        fprintf(stdout,
                "\n\tquadrature: Unknown method... %s ",cmd->quadratureMethod);
        fprintf(stdout,
                "\n\trunning default quadrature method (trapezoid)...\n");
    }
}

#undef ROMO
#undef TRAPEZOID
#undef TRAPEZOID3
#undef NULLMETHOD



#undef KK
#undef QROMBERG

local  real Interpolation_nr(real k, double kPS[], double pPS[],
                             int nPS, double pPS2[])
{
    real psftmp;   
    splint(kPS,pPS,pPS2,nPS,k,&psftmp);  
    return (psftmp);
}

local real sigma2L_function_int(struct cmdline_data* cmd,
                                struct global_data* gd, real y)
{
    real p;
    real PSL;

    p = rpow(10.0,y);
    PSL = psInterpolation_nr(p, kPS, pPS, nPSLT);

    return p*PSL;
}

static real velocity_variance_integrand(const struct global_data *gd, real y,
                                        double spectrum[], double curvature[])
{
    const real p = rpow(10.0, y);
    const real power = Interpolation_nr(p, kPS, spectrum, nPSLT, curvature);
    const real fk = Interpolation_nr(p, kPS, fkT, nPSLT, fkT2) / gd->f0;
    return p * power * fk * fk;
}

local real sigma2v_function_int(struct cmdline_data *cmd, struct global_data *gd, real y)
{
    return velocity_variance_integrand(gd, y, pPS, pPS2);
}

static real sigma2v_nw_function_int(struct cmdline_data *cmd, struct global_data *gd, real y)
{
    return velocity_variance_integrand(gd, y, pPS_nw, pPS2_nw);
}

local real Sigma2_int(struct cmdline_data* cmd, struct global_data* gd, real y)
{
    real p, PSL_nw, kosc;
    
    kosc=1.0/104.;
   

    p = rpow(10.0,y);
    PSL_nw = Interpolation_nr(p, kPS, pPS_nw, nPSLT,pPS2_nw);
    return p * PSL_nw * (1- rj0Bessel(p/kosc) + 2.*rj2Bessel(p/kosc) );
}

local real deltaSigma2_int(struct cmdline_data* cmd,
                           struct global_data* gd, real y)
{
    real p, PSL_nw, kosc;
    
    kosc=1.0/104.;

    p = rpow(10.0,y);
    PSL_nw = Interpolation_nr(p, kPS, pPS_nw, nPSLT,pPS2_nw);
    return 3.0 * p * PSL_nw * rj2Bessel(p/kosc) ;
}

static real variance_integral(struct cmdline_data *cmd, struct global_data *gd,
    real (*function)(struct cmdline_data *, struct global_data *, real), real low, real high)
{
    if (cmd->variance_points == 0)
        return qromo(cmd,gd,function,low,high,midpnt,1.e-6,5);
    const int n=cmd->variance_points;
    double *nodes=dvector(1,n), *weights=dvector(1,n);
    gauleg(low,high,nodes,weights,n);
    double sum=0.;
    for (int i=1;i<=n;++i) sum+=weights[i]*function(cmd,gd,nodes[i]);
    free_dvector(weights,1,n);
    free_dvector(nodes,1,n);
    return sum;
}

local void sigma_constants(struct cmdline_data* cmd, struct global_data* gd)
{
    real sigma2v, sigma2L, Sigma2, deltaSigma2;
    real kmin, kmax;
    real ymin, ymax, ymaxSigma;
	real ks; 

    kmin = kPS[1];
    kmax = kPS[nPSLT];
    ymin = rlog10(kmin);
    ymax = rlog10(kmax);

    sigma2v= (1.0/SIXPI2)*rlog(10.0)*
                variance_integral(cmd,gd,sigma2v_function_int,ymin,ymax);
    gd->sigma2v = sigma2v;
    gd->sigma2v_nw = sigma2v;
    if (gd->model->separate_velocity_dispersion)
        gd->sigma2v_nw = (1.0/SIXPI2) * rlog(10.0) *
            variance_integral(cmd,gd,sigma2v_nw_function_int,ymin,ymax);

    sigma2L= (1.0/SIXPI2)*rlog(10.0)*
                variance_integral(cmd,gd,sigma2L_function_int,ymin,ymax);
    gd->sigma2L = sigma2L;
    
	ks = 0.4;
    ymaxSigma = rlog10(ks);
    
    Sigma2 = (1.0/SIXPI2)*rlog(10.0)*
                variance_integral(cmd,gd,Sigma2_int,ymin,ymaxSigma);
    gd->Sigma2 = Sigma2;
    
    deltaSigma2 = (1.0/SIXPI2)*rlog(10.0)*
                variance_integral(cmd,gd,deltaSigma2_int,ymin,ymaxSigma);
    gd->deltaSigma2 = deltaSigma2;
    
};

local real top_hat_window(real x)
{
    if (x < 0.01) {
        real x2 = x * x;
        return 1.0 - x2 / 10.0 + x2 * x2 / 280.0;
    }
    return 3.0 * (rsin(x) - x * rcos(x)) / (x * x * x);
}

local real get_sigma8(void)
{
    /* sigma_R^2 = integral dk k^2 P(k) W(kR)^2 / (2 pi^2), R=8 Mpc/h.
     * Use the full prepared spectrum: cutting at 1 h/Mpc underestimates
     * sigma8 and must not be used to diagnose the input normalization.
     * Subdivide wide intervals to resolve the oscillating window at high k.
     */
    enum { NGL = 8 };
    double xgl[NGL + 1], wgl[NGL + 1];
    gauleg(-1.0, 1.0, xgl, wgl, NGL);

    real variance = 0.0;
    for (int i = 1; i < nPSLT; ++i) {
        /* W(8k)^2 has an asymptotic period pi/8 in k. */
        const real width = kPS[i + 1] - kPS[i];
        const size_t pieces = (size_t)ceil(MAX(1.0, width * 8.0 / PI));
        const real half_width = width / (2.0 * pieces);
        for (size_t piece = 0; piece < pieces; ++piece) {
            const real midpoint = kPS[i] + (2.0 * piece + 1.0) * half_width;
            real sum = 0.0;
            for (int j = 1; j <= NGL; ++j) {
                real k = midpoint + half_width * xgl[j];
                real power = psInterpolation_nr(k, kPS, pPS, nPSLT);
                real kw = k * top_hat_window(8.0 * k);
                sum += wgl[j] * power * kw * kw;
            }
            variance += half_width * sum;
        }
    }
    return rsqrt(variance / TWOPI2);
}
