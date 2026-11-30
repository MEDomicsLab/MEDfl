Contributing
============

Contributions of all kinds are welcome: bug reports, new features,
documentation and tutorials. Please report bugs and request features through
`GitHub Issues <https://github.com/MEDomics-UdeS/MEDfl/issues>`_.

Development setup
-----------------

.. code-block:: bash

   git clone https://github.com/MEDomics-UdeS/MEDfl.git
   cd MEDfl
   python -m venv fl-env && source fl-env/bin/activate
   pip install -e .
   pip install pytest black flake8

Workflow
--------

#. Create a feature branch from ``main``.
#. Add tests for your change and run ``pytest tests/``.
#. Format with ``black`` and check with ``flake8``.
#. Open a pull request that describes the motivation and the change.

Building the documentation
--------------------------

The documentation is built with Sphinx from ``docs/source``:

.. code-block:: bash

   cd docs
   make clean html
   python -m http.server 8000 -d _build/html

Then open http://localhost:8000. For live reload while writing:

.. code-block:: bash

   pip install sphinx-autobuild
   sphinx-autobuild docs/source docs/_build/html

API pages are generated from docstrings, so documenting a new public class or
argument in its docstring (Google or NumPy style) is enough for it to appear
in the :doc:`api/index`. New modules must be added to the matching page in
``docs/source/api/``.

Authors
-------

- `Ouael Nedjem Eddine Sahbi <https://ouaelsahbi.com>`_, Université de
  Sherbrooke
- `Haithem Lamri <https://github.com/HaithemLamri>`_
- `MEDomics-UdeS <https://www.medomics-udes.org/en/>`_

MEDfl is part of the **MEDomicsLab** initiative at the Université de
Sherbrooke and is distributed under the **GNU General Public License v3.0**.
