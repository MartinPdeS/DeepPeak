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

featured_examples = r"/(compare_triggers|csv_arrivals|overlapping_pulses|data_generation|classical_detection_pipeline|noise_and_pulse_analysis)\.py$"

globals().update(
    configure(
        project=project,
        package=package,
        version="auto",
        author=author,
        repository=repository,
        logo="../images/logo-light.svg",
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
