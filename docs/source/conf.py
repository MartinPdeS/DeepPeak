"""DeepPeak documentation configuration."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

from martinpdes_docs import configure

project = "DeepPeak"
package = "DeepPeak"
repository = "MartinPdeS/DeepPeak"
author = "Martin Poinsinet de Sivry-Houle"
docs_source = Path(__file__).resolve().parent


execution_mode = os.getenv("DEEPPEAK_DOCS_EXECUTE_EXAMPLES", "featured")
# Training scripts run in the full gallery; lightweight builds show their saved figures.
if execution_mode != "1":
    tags.add("training_previews")

featured_examples = r"/(measure_arrivals|compare_triggers|csv_arrivals|overlapping_pulses|data_generation|classical_detection_pipeline|noise_and_pulse_analysis)\.py$"

featured = {
    "gallery/detection/measure_arrivals": {"title": "Read arrival times in microseconds", "difficulty": "Beginner"},
    "gallery/detection/compare_triggers": {"title": "Handle a drifting baseline", "difficulty": "Beginner"},
    "gallery/analysis/overlapping_pulses": {"title": "Separate overlapping pulses", "difficulty": "Intermediate"},
    "gallery/generation/data_generation": {"title": "Generate labelled traces", "difficulty": "Beginner"},
}
examples = {
    **featured,
    "gallery/neural/train_close_pairs": {"image": "_static/training/train_close_pairs.png", "difficulty": "Advanced"},
    "gallery/neural/train_waveform_denoiser": {"image": "_static/training/train_waveform_denoiser.png", "difficulty": "Advanced"},
}

globals().update(
    configure(
        project=project,
        package=package,
        version="auto",
        author=author,
        repository=repository,
        logo="../images/logo-light.svg",
        docs_root=docs_source,
        profile="scientific-gallery",
        homepage={
            "eyebrow": "Signal analysis in Python",
            "description": "Locate pulses in noisy recordings, estimate their individual amplitudes and test how close two events can be before they merge.",
            "links": {"Get started": "getting_started", "Explore examples": "examples"},
            "install": "pip install DeepPeak",
            "image": "_static/hero.svg",
            "image_alt": "Two Gaussian pulses of 1.0 and 0.6 V overlap to form a single maximum.",
            "featured": list(featured),
        },
        gallery={"index": "examples", "card_width": 234, "examples": examples, "search": True, "filters": True},
        logo_text="",
        logo_alt_text="DeepPeak — Peak detection and trace analysis",
        html_theme_options={"logo": {"image_dark": "../images/logo-dark.svg"}},
        favicon="_static/favicon.png",
        prefer_installed_package=True,
        gallery_default_thumb=str(docs_source / "_static" / "icon.png"),
        gallery_sections=["detection", "generation", "analysis", "neural"],
        gallery_options={
            "plot_gallery": execution_mode != "0",
            "filename_pattern": r".*\.py$" if execution_mode == "1" else featured_examples,
            "capture_repr": (),
        },
        html_css_files=["branding.css"],
    )
)

# Skip pages left by builds of the former flat gallery.
exclude_patterns = [*globals().get("exclude_patterns", []), "gallery/*.rst"]

html_baseurl = "https://martinpdes.github.io/DeepPeak/docs/latest/"
html_context["default_mode"] = "auto"


def add_social_preview(app, pagename, templatename, context, doctree):
    """Attach the absolute Doublet image URL to every HTML page."""
    preview = html_baseurl + "_static/thumbnail.png"
    context["metatags"] = context.get("metatags", "") + (
        f'<meta property="og:image" content="{preview}">\n'
        '<meta name="twitter:card" content="summary_large_image">\n'
        f'<meta name="twitter:image" content="{preview}">\n'
        f'<link rel="apple-touch-icon" href="{context["pathto"]("_static/icon.png", 1)}">\n'
    )


def setup(app):
    """Register metadata for HTML builds."""
    app.connect("html-page-context", add_social_preview)
