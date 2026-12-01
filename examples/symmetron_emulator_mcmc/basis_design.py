"""Production training mixtures with independent full-support components."""
import numpy as np
from scipy.stats import qmc

from basis_native import BODY_NAMES


def design(config, count, seed):
    """Interleave independent uniform-prior and active-force Sobol streams.

    Periodically selecting rows of one Sobol stream can restrict an entire
    component to a dyadic subinterval in a free coordinate. Independent
    streams preserve each component's support and allow nested extension.
    """
    if count < 1:
        raise ValueError('Need a positive number of training points')
    bounds = np.array([[config['parameters'][name]['min'],
                        config['parameters'][name]['max']] for name in BODY_NAMES])
    unit = np.empty((count, 7))
    for offset, component_seed in ((0, seed), (1, seed+104729)):
        size = len(unit[offset::2])
        if size:
            stream = qmc.Sobol(7, scramble=True, seed=component_seed)
            unit[offset::2] = stream.random_base2(int(np.ceil(np.log2(size))))[:size]
    points = bounds[:, 0]+unit*np.diff(bounds, axis=1)[:, 0]
    enriched = np.arange(count) % 2 == 1
    points[enriched, 4] = bounds[4, 1]*np.sqrt(unit[enriched, 4])
    points[enriched, 5] = np.exp(np.log(bounds[5, 0])+
        unit[enriched, 5]*np.log(bounds[5, 1]/bounds[5, 0]))
    high = min(bounds[6, 1], 1/(1+config['solver']['zout']))
    points[enriched, 6] = bounds[6, 0]+unit[enriched, 6]*(high-bounds[6, 0])
    if not np.all((points >= bounds[:, 0]) & (points <= bounds[:, 1])):
        raise ValueError('Training design escaped the unchanged physical prior')
    if len(np.unique(points, axis=0)) != count:
        raise ValueError('Duplicate training design points')
    return points
