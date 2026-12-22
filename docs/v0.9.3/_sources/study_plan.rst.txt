From simulations to acquisition studies
=======================================

Software paper
--------------

The reproducible software contribution is the path from an isolated training
pulse to a seeded simulation, matched event table and diagnostic residual.
Use the wheel installation, public tests and :doc:`workflows` as the
reproduction protocol. Include hardware, library versions, calibration data
availability and all random seeds. Archive an immutable revision of weights
and source together before submission.

Methods paper
-------------

The primary hypothesis is that joint localization and constrained refinement
reduce individual height errors in overlapping positive pulses. Use simulated
truth to evaluate count error, event F1, timing bias, and both matched height
error and total height error per trace. Stratify by spacing, SNR, unequal
height ratios and shape mismatch. Count unresolved events explicitly.

The current comparison holds proposals fixed for refinement and supplies
the true Gaussian width. To isolate the effect of training, repeat with
the reconstruction term disabled, multiple training seeds, biased widths
and empirical profiles from different acquisitions. Select thresholds on
validation traces. Freeze model choices before opening a fresh test split.
Report paired differences and resample whole acquisitions. The current
trace bootstrap covers only uncertainty conditional on fixed weights.

Flow cytometry paper
---------------------

Use an independent blank and dilute bead controls to choose thresholds and
estimate kernel variability. Randomize dilution order across acquisition
days. Track flow rate, exposure time, bead concentration, detector response
and saturation. Estimate concentration bias relative to an independent
reference count, with measurement uncertainty for volume and dilution.
Keep all windows from a run in one split. Use a sample-size calculation
based on between-run variance from pilot acquisitions before data collection.

Validate event timing against synchronized reference measurements or
known injected pulses, and evaluate false alarms per second on blanks.
For multi-channel recordings compare recovered scatter distributions and
coincidence rates by population. Simulated FlowCyPy arrivals are labelled
controls. Agreement between detectors on the same recorded trace cannot
establish event-level truth. Extend claims to extracellular vesicles only
after separate validation on those specimens.
