"""Optional Cobaya likelihood; native predictions and covariance live upstream."""
from cobaya.likelihood import Likelihood

from fkpt2_inference import InferenceModel


class SurveyLikelihood(Likelihood):
    config_path: str = ''
    data_path: str = ''
    model_dir: str = ''
    backend: str = 'emulator'

    def initialize(self):
        self.fkpt2_model = InferenceModel(self.config_path, self.data_path, self.model_dir, self.backend)

    def get_can_support_params(self):
        return self.fkpt2_model.parameter_names

    def logp(self, **params_values):
        # Do not hide solver failures or bad data behind a finite likelihood.
        return self.fkpt2_model.logp(params_values)
