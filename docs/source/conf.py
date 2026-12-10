# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from metagenomes_simulation import __version__

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "Metagenomes Simulation"
copyright = "2026, Carlo Mattia Lovecchio"
author = "Carlo Mattia Lovecchio"
release = __version__
version = __version__
master_doc = "index"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_rtd_theme",
    "myst_parser",
]

templates_path = []
exclude_patterns = ["_build", "**.ipynb_checkpoints"]
myst_enable_extensions = ["dollarmath"]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_rtd_theme"
html_static_path = []

# -- Options for PDF output --------------------------------------------------

# Grouping the document tree into LaTeX files. List of tuples# (source start file, target name, title, author, documentclass [howto/manual]).
latex_engine = "xelatex"
latex_documents = [
    (
        "index",
        "metagenomes_simulation.tex",
        "Metagenomes Simulation - Analysis of biases in metagenomes correlation networks",
        "Carlo Mattia Lovecchio",
        "manual",
    ),
]
latex_show_pagerefs = True
latex_domain_indices = False

pdf_documents = [
    (
        "index",
        "metagenomes_simulation",
        "Metagenomes Simulation - Analysis of biases in metagenomes correlation networks",
        "Carlo Mattia Lovecchio",
    ),
]
