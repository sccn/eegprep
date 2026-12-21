# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import subprocess
import sys
from pathlib import Path

DOCS_SOURCE = Path(__file__).parent
REPO_ROOT = DOCS_SOURCE.parent.parent
CHANGELOG_DRAFT_MARKER = ".. towncrier-draft-entries\n"

# Add the source directory to the path so we can import eegprep
sys.path.insert(0, str(REPO_ROOT / "src"))

# -- Project information -------------------------------------------------------
project = "eegprep"
copyright = "2024-2026, EEGPrep contributors"
author = "EEGPrep contributors"

# Import version from eegprep package
try:
    import eegprep

    version = eegprep.__version__
    release = version
except ImportError as e:
    # Handle import errors gracefully during documentation build
    print(f"Warning: Could not import eegprep: {e}")
    version = "0.2.23"
    release = version

# -- General configuration -------------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx_gallery.gen_gallery",
    "myst_parser",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinx_togglebutton",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- Options for HTML output ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_title = "EEGPrep manual"
html_favicon = "_static/logo.jpg"

html_theme_options = {
    "logo": {
        "image_light": "logo.jpg",
        "image_dark": "logo.jpg",
        "text": "eegprep",
    },
    # Navigation structure
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["theme-switcher", "search-button.html", "navbar-icon-links"],
    "navbar_persistent": [],
    "primary_sidebar_end": [],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
    "secondary_sidebar_items": ["page-toc"],
    "header_links_before_dropdown": 5,
    # Social and repository links
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/sccn/eegprep",
            "icon": "fab fa-github-square",
        },
    ],
    # Navigation display. Level 1 keeps the Functions groups collapsed so the
    # sidebar lists groups; expanding one reveals its individual functions.
    "show_nav_level": 1,
    "use_edit_page_button": False,
    # Search settings
    "search_bar_text": "Search the EEGPrep manual...",
    # Sidebar behavior
    "collapse_navigation": True,
}

html_context = {
    "github_user": "sccn",
    "github_repo": "eegprep",
    "github_version": "develop",
    "doc_path": "docs/source",
    "default_mode": "light",
}

# -- Options for autodoc -------------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html

autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "undoc-members": False,
    "show-inheritance": True,
}

autodoc_typehints = "description"
autodoc_typehints_format = "short"

# Drop the "eegprep." prefix from rendered signatures and headings; the sidebar
# then shows bare function names such as `statcond` rather than
# `eegprep.functions.statistics.statcond`.
add_module_names = False

# Stub pages under api/generated/ are build output. Regenerate them so they pick
# up _templates/autosummary/, which titles each page with the short name.
autosummary_generate = True
autosummary_generate_overwrite = True

# -- Options for Napoleon (Google-style docstrings) ---------------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/napoleon.html

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = False
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = False
napoleon_type_aliases = None
napoleon_attr_annotations = True

# -- Options for intersphinx ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/intersphinx.html

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
    "mne": ("https://mne.tools/stable", None),
}

# -- Options for sphinx-gallery ------------------------------------------------
# https://sphinx-gallery.github.io/stable/configuration.html

sphinx_gallery_conf = {
    # Directory where example scripts are located
    "examples_dirs": str(DOCS_SOURCE / "examples"),
    # Directory where gallery will be generated
    "gallery_dirs": "auto_examples",
    # Pattern for example filenames
    "filename_pattern": "/plot_",
    # Pattern for files to ignore
    "ignore_pattern": r"(__init__\.py|examples/extensions/)",
    # Whether to execute examples
    "plot_gallery": True,
    # Whether to download all examples
    "download_all_examples": False,
    # Abort build on example error
    "abort_on_example_error": False,
    # Image srcset configuration
    "image_srcset": [],
    # Default thumbnail file
    "default_thumb_file": None,
    # Show line numbers in code blocks
    "line_numbers": False,
    # Remove config comments from code blocks
    "remove_config_comments": False,
    # Expected failing examples
    "expected_failing_examples": set(),
    # Passing examples
    "passing_examples": [],
    # Stale examples
    "stale_examples": [],
    # Run stale examples
    "run_stale_examples": False,
    # Backreferences directory
    "backreferences_dir": None,
}

# -- Options for MyST parser ---------------------------------------------------
# https://myst-parser.readthedocs.io/en/latest/configuration.html

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_image",
]

myst_heading_anchors = 2

# -- Options for sphinx_copybutton -----------------------------------------------
# https://sphinx-copybutton.readthedocs.io/

copybutton_exclude = ".linenos, .gp, .go"

# -- Options for sphinx_togglebutton -----------------------------------------------
# https://sphinx-togglebutton.readthedocs.io/

# No specific configuration needed for togglebutton

# -- Additional settings -------------------------------------------------------

# Suppress warnings for missing references
suppress_warnings = ["ref.python"]

# Source file suffix
source_suffix = {
    ".rst": None,
    ".md": "markdown",
}

# Master document
master_doc = "index"

# Language for content autogenerated by Sphinx
language = "en"

# Pygments style
pygments_style = "sphinx"

# HTML output options
html_use_smartquotes = True
html_show_sourcelink = True
html_show_sphinx = True
html_show_copyright = True

# Additional CSS
html_css_files = [
    "custom.css",
]

# Additional JavaScript
html_js_files = []

# -- Analytics Configuration --------------------------------------------------
# Optional: Configure analytics (e.g., Google Analytics)
# Uncomment and configure if needed:
# html_js_files = [
#     ('https://www.googletagmanager.com/gtag/js?id=YOUR_GA_ID', {'async': 'async'}),
# ]

# -- Search Configuration --------------------------------------------------
# Enable full-text search
html_search_language = "en"
html_search_options = {
    "type": "default",
}

# -- Parity with EEGLAB --------------------------------------------------------
PARITY_SECTIONS = ("popfunc", "adminfunc", "sigprocfunc", "guifunc", "miscfunc", "statistics")
PARITY_SUMMARY_MARKER = ".. parity-summary\n"
PARITY_STATUS_ROLES = (":parity-pass:", ":parity-fail:")
PARITY_NO_PAGE = "No function of this section has a page yet.\n"
PARITY_SUMMARY = """\
.. role:: parity-pass
.. role:: parity-fail

.. list-table::
   :header-rows: 1
   :class: parity-summary

   * - Function
     - Window
     - Largest numerical difference
     - Date
     - EEGLAB commit
     - EEGPrep commit
{rows}
.. toctree::
   :hidden:

{pages}"""


def _parity_summary(app, docname, source):
    """Write the summary table and the toctree of a section page of parity/.

    Each function page brings its row as parity/summary/<section>/<function>.txt,
    so that adding a page never edits a line shared with another page. A row
    states its result with one of PARITY_STATUS_ROLES, which gives the row its
    colour.
    """
    folder, _, section = docname.rpartition("/")
    if folder != "parity" or section not in PARITY_SECTIONS:
        return
    if PARITY_SUMMARY_MARKER not in source[0]:
        raise RuntimeError(f"{docname}.rst has lost its summary marker")
    rows = []
    pages = []
    for row in sorted((DOCS_SOURCE / "parity" / "summary" / section).glob("*.txt")):
        app.env.note_dependency(str(row))
        text = row.read_text(encoding="utf-8")
        if not any(role in text for role in PARITY_STATUS_ROLES):
            raise RuntimeError(f"parity/summary/{section}/{row.name} states neither :parity-pass: nor :parity-fail:")
        rows.append(text)
        pages.append(f"   {row.stem}\n")
    summary = PARITY_SUMMARY.format(rows="".join(rows), pages="".join(pages)) if rows else PARITY_NO_PAGE
    source[0] = source[0].replace(PARITY_SUMMARY_MARKER, summary)


def _unreleased_changelog(app, docname, source, repo_root: Path = REPO_ROOT):
    """Render pending Towncrier fragments on the changelog page."""
    if docname != "changelog":
        return
    if CHANGELOG_DRAFT_MARKER not in source[0]:
        raise RuntimeError("changelog.rst has lost its towncrier draft marker")
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "towncrier", "build", "--draft", "--version", "Unreleased"],
        cwd=repo_root,
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        encoding="utf-8",
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"towncrier draft failed:\n{result.stderr or result.stdout}")
    # Drop Towncrier's "Version Unreleased" title and underline.
    _, _, body = result.stdout.partition("\n\n")
    replacement = f"Unreleased\n==========\n\n{body}" if body.strip() else ""
    source[0] = source[0].replace(CHANGELOG_DRAFT_MARKER, replacement)


def _changelog_always_reread(app, env, added, changed, removed):
    """Pick up new or deleted fragments outside the Sphinx source tree."""
    return ["changelog"] if "changelog" in env.found_docs else []


def setup(app):
    app.connect("source-read", _parity_summary)
    app.connect("source-read", _unreleased_changelog)
    app.connect("env-get-outdated", _changelog_always_reread)
