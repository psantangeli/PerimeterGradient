# Perimeter Gradient

Remove a linear sky gradient from a cropped, flat-calibrated mono or RGB integration before stretching. The scripts estimate the sky from four bands around the frame, leaving the central target out of the fit.

## Run the script

Download and extract **Code → Download ZIP**. Choose the script for your application.

| Application | Version | How to run |
| --- | --- | --- |
| PixInsight 1.9.4 | 0.10 | Choose **Script → Execute Script File** and open [PerimeterGradient.js](PixInsight/PerimeterGradient/PerimeterGradient.js). |
| DSPX | 0.10.1 | Choose **Scripts → Run Script File** and open [PerimeterGradient.py](DSPX/PerimeterGradient/PerimeterGradient.py). Leave arguments blank for the interactive window. |

See the [DSPX guide](DSPX/PerimeterGradient/README.txt) for installation, diagnostics and command-line options.

## Check the fit

1. Adjust the sampling bands to avoid stacking edges, bright halos and extended nebulosity.
2. Fit the gradient and inspect the star-removed reference. Start with independent channel fits. Try shared direction if the channels show a consistent direction of sky glow.
3. Compare the original and corrected previews. Move the bands and refit if the result changes substantially with the sample placement.
4. Create the corrected image, the sky model or both. The model includes the central sky level. The correction subtracts only the slope from the original image, preserving that level and the stars.

A plane cannot correct radial vignetting. Real emission that brightens steadily across the frame can look like sky glow even when the fit diagnostics agree.

## License and attribution

Both scripts are available under the [MIT License](LICENSE). Keep the copyright and permission notices with copies or substantial portions of the code.

If you share a derivative or include the algorithm in another application, a credit such as “Based on [Perimeter Gradient](https://github.com/psantangeli/PerimeterGradient) by Peter Santangeli” is appreciated but optional.
