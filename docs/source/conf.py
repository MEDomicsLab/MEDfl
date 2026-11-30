# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import re
import sys
from datetime import date

# -- Path setup --------------------------------------------------------------

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)


def _read_version():
    """Read the package version from setup.py so the docs never drift."""
    try:
        with open(os.path.join(ROOT, "setup.py"), encoding="utf-8") as handle:
            match = re.search(r'version\s*=\s*["\']([^"\']+)["\']', handle.read())
            return match.group(1) if match else "unknown"
    except OSError:
        return "unknown"


# -- Project information -----------------------------------------------------

project = "MEDfl"
author = "MEDomics consortium"
copyright = f"2023-{date.today().year}, MEDfl"
release = _read_version()
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.todo",
    "sphinx.ext.githubpages",
    "sphinx_rtd_dark_mode",
]

# Autodoc ---------------------------------------------------------------------
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_class_signature = "separated"
autosummary_generate = False

# Napoleon (Google + NumPy docstrings) ---------------------------------------
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = False
napoleon_use_ivar = True  # "Attributes:" sections do not duplicate autodoc entries
napoleon_custom_sections = [("Methods", "params_style")]
napoleon_use_param = True
napoleon_use_rtype = True

# Intersphinx -----------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "torch": ("https://pytorch.org/docs/stable/", None),
}

todo_include_todos = False

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
master_doc = "index"
pygments_style = "friendly"

# Two classes are called ``Strategy`` (simulation and real-world). Silence the
# resulting ambiguous cross-reference warnings coming from docstrings.
suppress_warnings = ["ref.python"]

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_title = f"MEDfl {release}"
html_logo = "figures/Images/medfl_logo.png"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sourcelink = False

html_theme_options = {
    "collapse_navigation": False,
    "sticky_navigation": True,
    "navigation_depth": 3,
    "logo_only": True,
    "prev_next_buttons_location": "bottom",
    "style_external_links": True,
}

html_context = {
    "display_github": True,
    "github_user": "MEDomics-UdeS",
    "github_repo": "MEDfl",
    "github_version": "main",
    "conf_py_path": "/docs/source/",
}

# sphinx-rtd-dark-mode: start in light mode, the reader can toggle.
default_dark_mode = False
