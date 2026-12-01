Scientific references
=====================

Citation policy: select the methods used
----------------------------------------

* **fkPT calculations:** cite Rodriguez-Meza et al. (2024),
  JCAP 03 (2024) 049, DOI ``10.1088/1475-7516/2024/03/049``.
* **MGPT-derived addons / CLPT:** cite Aviles, Rodriguez-Meza,
  De-Santiago and Cervantes-Cota (2018), *Nonlinear evolution of initially
  biased tracers in modified gravity*, JCAP 11 (2018) 013,
  DOI ``10.1088/1475-7516/2018/11/013``. GSM uses this CLPT machinery;
  add the streaming / velocity references below.
* **Combined analyses:** cite both papers when both methods contribute.
  A model-specific or emulator-method citation supplements these citations.

``MGPT`` here names the source method and addon provenance; it is not a
runtime ``model=MGPT`` option. Select the compiled gravity model and
``clpt=true`` or ``gsm=true`` as appropriate.

:download:`CITATION.cff <../CITATION.cff>` describes the software and lists
method references without imposing one preferred paper on every workflow.
:download:`BibTeX entries <../CITATION.bib>` include both required method papers.
The `Zenodo DOI 10.5281/zenodo.24561874 <https://doi.org/10.5281/zenodo.24561874>`_
identifies the archived fkPT2 v0.1.0 source. It does not identify the
uncommitted development checkout reviewed on 1 December 2026. Record your
commit and build settings with any subsequent analysis.

Fourier-space power spectrum
----------------------------

* Mario A. Rodriguez-Meza et al. (2024), *fkPT: Constraining scale-dependent
  modified gravity with the full-shape galaxy power spectrum*. The
  scale-dependent growth approximation and the reference fkPT solver.
  `JCAP 03 (2024) 049 <https://doi.org/10.1088/1475-7516/2024/03/049>`_,
  `arXiv:2312.10510 <https://arxiv.org/abs/2312.10510>`_.

* Noriega, Aviles, Fromenteau, and Vargas-Magaña (2022), *Fast computation
  of non-linear power spectrum in cosmologies with massive neutrinos*.
  The cold dark matter plus baryon power spectra and the FOLPS-nu computation.
  `arXiv:2208.02791 <https://arxiv.org/abs/2208.02791>`_.

Symmetron
---------

* Morales-Navarrete and Cervantes-Cota, *Fullshape power spectrum for the
  Symmetron modified gravity model*. The linear force and fast fkPT
  approximation implemented by the addon.
  `arXiv:2506.09304v3 <https://arxiv.org/abs/2506.09304v3>`_.

Lagrangian kernels and correlations
-----------------------------------

* Aviles and Cervantes-Cota (2017), *Lagrangian perturbation theory for
  modified gravity*. `arXiv:1705.10719 <https://arxiv.org/abs/1705.10719>`_.
* Carlson, Reid, and White (2013), *Convolution Lagrangian perturbation
  theory for biased tracers*. `arXiv:1209.0780 <https://arxiv.org/abs/1209.0780>`_.
* Aviles et al. (2018), *Nonlinear evolution of initially biased tracers in
  modified gravity*. The CLPT and MGPT conventions for the gravity models
  and real-space correlations.
  `arXiv:1809.07713 <https://arxiv.org/abs/1809.07713>`_.
* Aviles (2018), *Renormalization of Lagrangian bias via spectral parameters*.
  `arXiv:1805.05304 <https://arxiv.org/abs/1805.05304>`_.

Emulator and inference methods
------------------------------

* Ramirez et al. (2023), *Full Shape Cosmology Analysis from BOSS in
  configuration space using Neural Network Acceleration*.
  `arXiv:2310.17834 <https://arxiv.org/abs/2310.17834>`_.
  The gated activation is a method reference, not a validation of newly trained weights.
* Hoffman and Gelman (2014), *The No-U-Turn Sampler: Adaptively Setting Path
  Lengths in Hamiltonian Monte Carlo*.
  `JMLR 15, 1593-1623 <https://jmlr.org/papers/v15/hoffman14a.html>`_.
* Lewis (2019), *GetDist: a Python package for analysing Monte Carlo samples*.
  `arXiv:1910.13970 <https://arxiv.org/abs/1910.13970>`_.

Gaussian streaming and EFT
--------------------------

* Wang, Reid, and White (2014), *An analytic model for redshift-space
  distortions*. `arXiv:1306.1804 <https://arxiv.org/abs/1306.1804>`_.
* Vlah, White, and Aviles (2015), *A Lagrangian effective field theory*.
  `arXiv:1506.05264 <https://arxiv.org/abs/1506.05264>`_.
* Vlah, Castorina, and White (2016), *The Gaussian streaming model and
  Lagrangian effective field theory*.
  `arXiv:1609.02908 <https://arxiv.org/abs/1609.02908>`_.
* Valogiannis, Bean, and Aviles (2020), *An accurate perturbative approach to
  redshift space clustering of biased tracers in modified gravity*.
  `arXiv:1909.05261 <https://arxiv.org/abs/1909.05261>`_.

License
-------

The project-owned code is offered under the :download:`MIT License <../LICENSE>`.
See the :download:`third-party provenance inventory <../THIRD_PARTY_NOTICES.md>`
before redistributing bundled dependencies.
