"""DeepPeak documentation configuration."""

import os
from importlib.util import find_spec
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

from martinpdes_docs import configure
from sphinx.errors import SphinxError

project = "DeepPeak"
package = "DeepPeak"
repository = "MartinPdeS/DeepPeak"
author = "Martin Poinsinet de Sivry-Houle"
docs_source = Path(__file__).resolve().parent


execution_mode = os.getenv("DEEPPEAK_DOCS_EXECUTE_EXAMPLES", "featured")
# Training scripts run in the full gallery; lightweight builds show their saved figures.
if execution_mode != "1":
    tags.add("training_previews")


gallery_sections = ["inverse", "detection", "generation", "analysis", "neural", "fpga"]
featured = {
    "gallery/inverse/instrument_training": {
        "title": "Train on your instrument response",
        "difficulty": "Intermediate",
        "tags": ["calibration", "neural deconvolution", "uncertainty"],
    },
    "gallery/inverse/scientific": {
        "title": "Recover overlapping pulses with Scientific",
        "difficulty": "Beginner",
        "tags": ["waveform", "neural deconvolution", "uncertainty"],
    },
    "gallery/inverse/waveform_v4": {
        "title": "Compare V3 and V4 on overlapping pulses",
        "difficulty": "Beginner",
        "tags": ["waveform", "neural deconvolution", "FPGA"],
    },
    "gallery/inverse/waveform_v3": {
        "title": "See five V3 outputs on overlapping pulses",
        "difficulty": "Beginner",
        "tags": ["waveform", "neural deconvolution", "FPGA"],
    },
    "gallery/inverse/waveform_v2": {
        "title": "Compare V2 with Standard on a 200 µs record",
        "difficulty": "Beginner",
        "tags": ["waveform", "neural deconvolution", "FPGA"],
    },
    "gallery/inverse/conditioned": {
        "title": "Compare three waveform CNNs",
        "difficulty": "Beginner",
        "tags": ["waveform", "neural deconvolution", "FPGA"],
    },
    "gallery/inverse/waveform": {
        "title": "Sharpen a waveform with a pretrained CNN",
        "difficulty": "Beginner",
        "tags": ["NN", "neural network", "deconvolution", "waveform", "FPGA"],
    },
    "gallery/inverse/apply_neural_deconvolution": {
        "title": "Deconvolve two pulses with a pretrained NN",
        "difficulty": "Beginner",
        "tags": ["NN", "neural network", "deconvolution", "unrolled", "doublet"],
    },
    "gallery/inverse/recover_doublet": {
        "title": "Refine neural predictions with a Gaussian fit",
        "difficulty": "Intermediate",
        "tags": ["NN", "neural network", "deconvolution", "refinement"],
    },
    "gallery/inverse/compare_networks": {
        "title": "Compare three neural deconvolution models",
        "difficulty": "Intermediate",
        "tags": ["NN", "neural network", "U-Net", "unrolled", "set"],
    },
}
examples = {
    **featured,
    "gallery/inverse/inspect_network": {
        "title": "Inspect the direct neural output",
        "difficulty": "Beginner",
        "tags": ["neural deconvolution", "visualization"],
    },
    "gallery/inverse/joint_channels": {
        "title": "Resolve a doublet across synchronized detectors",
        "difficulty": "Intermediate",
        "tags": ["neural deconvolution", "uncertainty", "calibration"],
    },
    "gallery/inverse/continuous_doublets": {
        "title": "Estimate fractional arrival times and heights",
        "difficulty": "Intermediate",
        "tags": ["neural deconvolution", "timing", "uncertainty"],
    },
    "gallery/fpga/stream_timing": {
        "title": "Measure latency for a streaming neural network",
        "difficulty": "Advanced",
        "tags": ["NN", "FPGA", "unrolled"],
    },
    "gallery/detection/measure_arrivals": {
        "title": "Read arrival times in microseconds",
        "difficulty": "Beginner",
    },
    "gallery/detection/compare_triggers": {
        "title": "Handle a drifting baseline",
        "difficulty": "Beginner",
    },
    "gallery/analysis/overlapping_pulses": {
        "title": "Recover heights at known centers",
        "difficulty": "Intermediate",
    },
    "gallery/generation/data_generation": {
        "title": "Generate labelled traces",
        "difficulty": "Beginner",
    },
    "gallery/neural/train_close_pairs": {
        "image": "_static/training/train_close_pairs.png",
        "difficulty": "Advanced",
    },
    "gallery/neural/train_waveform_denoiser": {
        "image": "_static/training/train_waveform_denoiser.png",
        "difficulty": "Advanced",
    },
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
            "eyebrow": "Neural deconvolution in Python",
            "description": "Sharpen overlapping pulses with a pretrained CNN. Inspect every output sample and deploy the same integer network in a fixed-latency FPGA pipeline.",
            "links": {
                "Try neural deconvolution": "gallery/inverse/scientific",
                "Explore examples": "examples",
            },
            "install": "pip install DeepPeak",
            "image": "_static/hero.svg",
            "image_alt": "Two Gaussian pulses of 1.0 and 0.6 V overlap to form a single maximum.",
            "featured": list(featured),
        },
        gallery={
            "index": "examples",
            "card_width": 234,
            "examples": examples,
            "search": True,
            "filters": True,
        },
        logo_text="",
        logo_alt_text="DeepPeak — Peak detection and trace analysis",
        html_theme_options={"logo": {"image_dark": "../images/logo-dark.svg"}},
        favicon="_static/favicon.png",
        prefer_installed_package=True,
        gallery_default_thumb=str(docs_source / "_static" / "icon.png"),
        gallery_sections=gallery_sections,
        gallery_options={
            "plot_gallery": execution_mode != "0",
            "filename_pattern": (
                r".*\.py$"
                if execution_mode == "1"
                else r"[/\\](?!neural[/\\])[^/\\]+[/\\][^/\\]+\.py$"
            ),
            "capture_repr": (),
        },
        html_css_files=["branding.css"],
    )
)

# Inspect the training API without loading optional runtimes in lightweight builds.
autodoc_mock_imports = [name for name in ("tensorflow", "sklearn") if find_spec(name) is None]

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


def check_example_plot(app, pagename, templatename, context, doctree):
    """Fail HTML builds when a gallery script has no rendered plot."""
    if execution_mode == "0" or not pagename.startswith("gallery/"):
        return
    script = (
        docs_source.parent / "examples" / (pagename.removeprefix("gallery/") + ".py")
    )
    if script.is_file() and "<img " not in context["body"]:
        raise SphinxError(
            f"{script.name} needs a rendered plot or a saved training preview."
        )


def setup(app):
    """Register metadata for HTML builds."""
    app.connect("html-page-context", add_social_preview)
    app.connect("html-page-context", check_example_plot)
