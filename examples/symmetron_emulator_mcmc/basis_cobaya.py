"""Emulator-only Cobaya likelihood. There is no native correction or fallback."""
from cobaya.likelihood import Likelihood
import numpy as np

from basis_model import BasisEmulator


class BasisLikelihood(Likelihood):
    config_path: str=''
    data_path: str=''
    model_dir: str=''

    def initialize(self):
        self.emulator=BasisEmulator(self.config_path,self.data_path,self.model_dir)

    def get_can_support_params(self):
        return self.emulator.parameter_names

    def logp(self,**parameters):
        theta=np.array([parameters[n] for n in self.emulator.parameter_names])
        return self.emulator.measurement.logp(self.emulator.predict(theta))
