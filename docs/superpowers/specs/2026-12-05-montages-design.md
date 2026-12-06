# Session-by-run slice montages

Add --montages to the existing fmriprepviz command. It writes sagittal, coronal, and axial PNG montages alongside the existing movie and HTML, using original space-T1w BOLD references and the existing FreeSurfer contours.

Sessions are naturally sorted rows; runs are naturally sorted columns. Missing runs have explicitly marked empty cells. Inputs with multiple tasks/acquisitions/echoes sharing a cell are rejected with a request to filter the inputs, rather than overwritten or combined silently.

Use the existing anatomical grid and one central slice per orientation, independently of the movie cut count. Crop each orientation to a shared tight anatomical bounding box across all selected images, retaining identical spatial scale and alignment between cells. Keep labels in small row/column margins.

Use one linear grayscale mapping shared across every session, run, and orientation, based on the finite minimum and maximum intensity across the displayed slices. Do not independently normalize, standardize, or histogram-match any image. Record the common intensity limits in each montage. Existing movie rendering retains its current behavior.

Approaches: extracting GIF/HTML frames cannot recover intensity differences removed by earlier per-frame scaling. Rendering originals in the existing CLI provides the data and metadata required without another input-discovery workflow; this is the user-selected approach.

Validation: pytest tests first, observed failures, and a tests-only commit before implementation. Cover brightness differences from multiplied source intensities, shared geometry, tight cropping, numerical ordering, missing cells, ambiguous inputs, and CLI output. Run the full suite and inspect a rendered montage. No code or imports in __init__.py.
