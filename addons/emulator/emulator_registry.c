#include "fkpt2_addon.h"

/* Inference has its own resident-model API, bypassing fkpt2_compute entirely. */
const struct fkpt2_addon fkpt2_emulator_addon = { .name = "emulator" };
