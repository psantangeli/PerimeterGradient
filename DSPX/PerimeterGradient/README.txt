PERIMETER GRADIENT   /   DSPX 0.10.1
For a cropped, flat-calibrated linear RGB or mono integration.

FIRST RUN
Extract this folder to a permanent location, separate from your PixInsight
installation. In DSPX open the image, choose Scripts > Run Script File...
and select PerimeterGradient.py. Leave arguments blank. For repeated use,
choose Scripts > Scripts... > Add Folder... and select the extracted folder.
Uses DSPX Python, NumPy and Tkinter. No external star-removal service.
Creating new documents requires an active DSPX license or trial.

WORKFLOW
1. Keep the four rectangles clear of stacking edges, halos and nebulosity.
   Margin and inner boundary are measured from the frame edges. Horizontal
   clip trims each end of the top and bottom bands. Vertical clip trims
   each end of the side bands. Overlap is sampled once.
2. Fit & Preview caches a full-resolution linear star-removed reference.
   The Reference button displays it. Tile size and mask growth control
   additional outlier rejection within the sampling regions.
3. Compare Original and Corrected with Guides unchecked. Both previews use
   an identical automatic stretch calculated from the original. It is
   independent of the DSPX display stretch. No preview affects the output.
4. Choose Both images, Corrected only or Gradient only and Create & Close.
   DSPX opens new float32 documents after the script ends. Cancel leaves
   the source alone. Use DSPX Stop to discard a run during output.
   PGE_sky includes the central sky pedestal. PGE_corrected subtracts only
   the tilt from the original, preserving the centre level and stars.
   Negative or >1 values are retained unless clipping is enabled.
   Output is full-frame, with no active document mask applied. The script
   copies available metadata and attempts to copy the plate solution if the
   DSPX version supports copy-solution. Check astrometry before further use.

READING THE RESULTS
Arrows point toward brighter sky. Sky change is the range across the plane
as a percentage of the central sky level. Independent channel fits are the
default. Shared direction fits a common axis with nonnegative amplitudes.
An opposing channel may receive zero correction in that mode.
Tile outlines are green for weights >=0.5, amber for smaller positive
weights, red for excluded. The last two columns before the pair count
compare the primary gradient with an independent robust fit of opposite
tile differences. Strength is the difference in slope per pixel as a
percentage of the primary slope. Pair counts are accepted versus possible.
Review means disagreement beyond 10 degrees or 20 percent, or inconsistent
signal strength. Sparse indicates poor coverage. Weak indicates unreliable
direction. These are heuristics. Agreement cannot distinguish real linear
emission from sky glow. Residual vignetting requires separate treatment.

WITHOUT A WINDOW
Enter one of these in the arguments field of Run Script File...
  --diagnose
  --both
  --gradient
  --corrected --margin 3 --inside 12 --horizontal 17 --vertical 20
Append --shared or --clip if desired. Defaults are --margin 1 --inside 10
--horizontal 17 --vertical 17 --tile 64 --grow 3. DSPX remembers arguments.
Clear them to reopen the interactive controls.

This is a first DSPX port of PixInsight Perimeter Gradient v0.10. It uses
NumPy implementations of the stellar mask, sky interpolation, tile rejection
and plane fitting. It has been tested with synthetic data and DSPX's mock
API. The live DSPX GUI and actual imaging data remain to be tested.
