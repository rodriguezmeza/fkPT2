"""Resident C emulator and Gaussian likelihood bindings."""

cdef class Emulator:
    """Load a .fkem model once and evaluate it without calling the solver.

    Models are immutable; prediction uses independent workspaces and releases
    the GIL. Input dictionaries must contain exactly parameter_names. Arrays
    follow that same order. Predictions use multipole-major vector order.
    """
    cdef native.fkpt2_emulator *_model
    cdef const native.fkpt2_emulator_info *_info
    cdef readonly object parameter_names, bounds, s, ells, metadata, filename
    cdef readonly size_t output_size

    def __cinit__(self):
        self._model = NULL
        self._info = NULL

    def __init__(self, filename):
        if self._model != NULL:
            raise RuntimeError("An Emulator cannot be reinitialized")
        cdef bytes path = os.fsencode(filename)
        if b"\0" in path:
            raise ValueError("An emulator filename cannot contain a null byte")
        cdef char error[native.FKPT2_ERROR_SIZE]
        cdef int status
        cdef const char *source = path
        cdef double low, high
        with nogil:
            status = native.fkpt2_emulator_load(source, &self._model, error)
        if status != native.FKPT2_OK:
            raise ValueError(error.decode("utf-8", "replace"))
        self._info = native.fkpt2_emulator_get_info(self._model)
        self.output_size = self._info.outputs
        names, bounds = [], []
        for i in range(self._info.parameters):
            names.append(native.fkpt2_emulator_parameter(self._model, i, &low, &high).decode("utf-8"))
            bounds.append((low, high))
        self.parameter_names = tuple(names)
        self.bounds = np.array(bounds)
        self.bounds.setflags(write=False)
        self.s = np.array([self._info.s[i] for i in range(self._info.separations)])
        self.s.setflags(write=False)
        self.ells = tuple(self._info.ells[i] for i in range(self._info.multipoles))
        self.metadata = json.loads(self._info.metadata.decode("utf-8"))
        self.filename = os.fsdecode(filename)

    def __dealloc__(self):
        native.fkpt2_emulator_free(self._model)

    cdef object _parameters(self, parameters):
        if self._info == NULL:
            raise RuntimeError("The emulator has not been initialized")
        if isinstance(parameters, dict):
            if set(parameters) != set(self.parameter_names):
                raise ValueError(f"Expected exactly these parameters: {self.parameter_names}")
            parameters = [parameters[n] for n in self.parameter_names]
        result = np.ascontiguousarray(parameters, dtype=np.float64)
        if result.ndim not in (1, 2) or result.shape[-1] != self._info.parameters:
            raise ValueError(f"Expected shape ({self._info.parameters},) or (batch, {self._info.parameters})")
        return result

    def predict(self, parameters):
        """Predict one vector or a batch. Extrapolation raises ValueError."""
        values = self._parameters(parameters)
        single = values.ndim == 1
        values = values.reshape((-1, self._info.parameters))
        result = np.empty((values.shape[0], self._info.outputs), dtype=np.float64)
        work = np.empty(self._info.workspace_size, dtype=np.float64)
        cdef const double[:, ::1] x = values
        cdef double[:, ::1] y = result
        cdef double[::1] w = work
        cdef size_t n = values.shape[0]
        cdef size_t i
        cdef int status = 0
        cdef char error[native.FKPT2_ERROR_SIZE]
        with nogil:
            for i in range(n):
                status = native.fkpt2_emulator_predict(self._model, &x[i, 0], self._info.parameters,
                    &y[i, 0], self._info.outputs, &w[0], self._info.workspace_size, error)
                if status != native.FKPT2_OK:
                    break
        if status != native.FKPT2_OK:
            raise ValueError(error.decode("utf-8", "replace"))
        return result[0] if single else result

    def vjp(self, parameters, cotangent):
        """Return d dot(cotangent, prediction) / d physical parameters."""
        values = self._parameters(parameters)
        vector = np.ascontiguousarray(cotangent, dtype=np.float64)
        if values.ndim != 1 or vector.shape != (self.output_size,):
            raise ValueError("vjp requires one parameter point and one output cotangent")
        gradient = np.empty(self._info.parameters, dtype=np.float64)
        work = np.empty(native.fkpt2_emulator_vjp_workspace_size(self._model), dtype=np.float64)
        cdef const double[::1] x = values
        cdef const double[::1] v = vector
        cdef double[::1] g = gradient
        cdef double[::1] w = work
        cdef char error[native.FKPT2_ERROR_SIZE]
        cdef int status
        with nogil:
            status = native.fkpt2_emulator_vjp(self._model, &x[0], x.shape[0],
                &v[0], v.shape[0], &g[0], g.shape[0], &w[0], w.shape[0], error)
        if status != native.FKPT2_OK:
            raise ValueError(error.decode("utf-8", "replace"))
        return gradient

    def gsm(self, parameters, *, s=None, q_parallel=1.0, q_perp=1.0, angular_points=32):
        """Return columns (s, xi_ell...) for a GSM model; optionally apply AP.

        AP is performed after inference, following paper Sec. 5.2. Linear
        interpolation reconstructs xi(s',mu') from the stored multipoles.
        Requested true separations must be inside the trained grid. Survey
        window convolution and radial bin averaging belong to the likelihood.
        """
        if self._info == NULL:
            raise RuntimeError("The emulator has not been initialized")
        if self._info.kind != native.FKPT2_EMULATOR_GSM:
            raise ValueError("This model predicts a general vector, not GSM multipoles")
        y = self.predict(parameters)
        if y.ndim != 1:
            raise ValueError("gsm() accepts one parameter point")
        y = y.reshape((len(self.ells), len(self.s)))
        target = self.s if s is None else np.asarray(s, dtype=float)
        if (target.ndim != 1 or len(target) == 0 or not np.all(np.isfinite(target)) or np.any(target <= 0) or
            not np.isfinite(q_parallel) or not np.isfinite(q_perp) or q_parallel <= 0 or q_perp <= 0):
            raise ValueError("Require a positive finite separation vector and AP scales")
        if q_parallel == 1 and q_perp == 1:
            if np.min(target) < self.s[0] or np.max(target) > self.s[-1]:
                raise ValueError("Requested separations exceed the emulator grid")
            return np.column_stack([target, *[np.interp(target, self.s, v) for v in y]])
        if not isinstance(angular_points, int) or angular_points < 4:
            raise ValueError("angular_points must be an integer >=4")
        mu, weights = np.polynomial.legendre.leggauss(angular_points)
        stretch = np.sqrt(q_parallel**2 * mu**2 + q_perp**2 * (1-mu**2))
        sprime = target[:, None] * stretch
        if sprime.min() < self.s[0] or sprime.max() > self.s[-1]:
            raise ValueError("AP remapping exceeds the emulator grid; train on a wider grid")
        muprime = q_parallel * mu / stretch
        xi = np.zeros_like(sprime)
        for ell, vector in zip(self.ells, y):
            coeff = [0]*ell + [1]
            xi += np.interp(sprime, self.s, vector) * np.polynomial.legendre.legval(muprime, coeff)
        projected = []
        for ell in self.ells:
            leg = np.polynomial.legendre.legval(mu, [0]*ell + [1])
            projected.append((2*ell+1)/2 * np.sum(xi * (weights*leg), axis=1))
        return np.column_stack([target, *projected])

    def likelihood(self, data, covariance, *, indices=None, normalize=False):
        """Cache a covariance factorization for MCMC on the native output grid.

        Use indices for a scale cut or a subset of multipoles, in data order.
        This likelihood assumes the data and emulator share the same AP frame,
        radial binning and window convention.
        """
        return GaussianLikelihood(self, data, covariance, indices=indices, normalize=normalize)


cdef class GaussianLikelihood:
    """A cached Gaussian likelihood, callable by emcee or another sampler.

    Returns -inf outside the emulator domain (uniform box prior). Concurrent
    evaluations use private workspaces. Covariance/data are copied at setup.
    """
    cdef Emulator _emulator
    cdef object _data, _lower, _indices
    cdef double _normalization

    def __init__(self, Emulator emulator, data, covariance, *, indices=None, normalize=False):
        if emulator is None or emulator._info == NULL:
            raise ValueError("A loaded emulator is required")
        data = np.array(data, dtype=float, order="C", copy=True)
        covariance = np.array(covariance, dtype=float, order="C", copy=True)
        if (data.ndim != 1 or data.size == 0 or not np.all(np.isfinite(data)) or
            covariance.shape != (len(data), len(data)) or not np.all(np.isfinite(covariance)) or
            not np.allclose(covariance, covariance.T, rtol=1e-12, atol=0)):
            raise ValueError("Expected a finite data vector and symmetric square covariance")
        if indices is None:
            if len(data) != emulator.output_size:
                raise ValueError("Supply indices when data does not cover every output")
            indices = np.arange(len(data), dtype=np.uintp)
        else:
            indices = np.asarray(indices)
            if (indices.shape != data.shape or indices.dtype.kind not in "iu" or
                np.any(indices < 0) or np.any(indices >= emulator.output_size)):
                raise ValueError("Invalid integer prediction indices")
            indices = np.array(indices, dtype=np.uintp, order="C", copy=True)
        try:
            lower = np.ascontiguousarray(np.linalg.cholesky(covariance))
        except np.linalg.LinAlgError as exc:
            raise ValueError("Covariance must be positive definite") from exc
        self._emulator = emulator
        self._data, self._lower, self._indices = data, lower, indices
        self._normalization = float(-np.log(np.diag(lower)).sum() - 0.5*len(data)*np.log(2*np.pi)) if normalize else 0

    def __call__(self, parameters):
        if self._emulator is None:
            raise RuntimeError("The likelihood has not been initialized")
        values = self._emulator._parameters(parameters)
        if values.ndim != 1:
            raise ValueError("A likelihood takes one parameter vector")
        if (not np.all(np.isfinite(values)) or np.any(values < self._emulator.bounds[:, 0]) or
            np.any(values > self._emulator.bounds[:, 1])):
            return -np.inf
        prediction = self._emulator.predict(values)
        scratch = np.empty(len(self._data), dtype=float)
        cdef const double[::1] y = prediction
        cdef const double[::1] data = self._data
        cdef const double[:, ::1] lower = self._lower
        cdef const size_t[::1] indices = self._indices
        cdef double[::1] work = scratch
        cdef double value
        cdef int status
        cdef char error[native.FKPT2_ERROR_SIZE]
        with nogil:
            status = native.fkpt2_emulator_gaussian(&y[0], y.shape[0], &indices[0],
                &data[0], &lower[0, 0], data.shape[0], &work[0], &value, error)
        if status != native.FKPT2_OK:
            raise ValueError(error.decode("utf-8", "replace"))
        return value + self._normalization
