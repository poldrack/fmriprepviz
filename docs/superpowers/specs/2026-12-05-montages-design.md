# Session-by-run slice montages

Add --montages to the existing fmriprepviz command. It writes sagittal, coronal, and axial PNG montages alongside the existing movie and HTML, using original space-T1w BOLD references and the existing FreeSurfer contours.

Sessions are naturally sorted rows; runs are naturally sorted columns. Missing runs have explicitly marked empty cells. Inputs with multiple tasks/acquisitions/echoes sharing a cell are rejected with a request to filter the inputs, rather than overwritten or combined silently.

Use the existing anatomical grid and one central slice per orientation, independently of the movie cut count. Crop each orientation to a shared tight anatomical bounding box across all selected images, retaining identical spatial scale and alignment between cells. Keep the row/column headings and add a small subject/session/run label inside every cell, including missing cells. Use white text with a black outline so each tile remains identifiable when zoomed in.

Updated 2026-12-06: use the same per-image intensity window as the corresponding
GIF frame. Compute the 2nd and 98th percentiles inside the full 3D pial mask on
the movie's anatomical display grid, before montage cropping or reordering.
Share that image's window across its three orientations; store every cell's
limits in PNG metadata and label the scaling method. This replaces the original
shared minimum/maximum requirement, which suppressed contrast in the NSD data.
Absolute brightness comparisons across runs are no longer preserved.

Approaches: extracting GIF/HTML frames cannot recover intensity differences removed by earlier per-frame scaling. Rendering originals in the existing CLI provides the data and metadata required without another input-discovery workflow; this is the user-selected approach.

Validation: pytest tests first, observed failures, and a tests-only commit before implementation. Cover GIF-matching windows, equivalent contrast for multiplied source intensities, shared geometry, tight cropping, numerical ordering, missing cells, ambiguous inputs, and CLI output. Run the full suite and inspect a rendered montage. No code or imports in __init__.py.
