#!/usr/bin/env python3
#
#  SuperTuxKart - a fun racing game with go-kart
#
#  Compares 2 screenshots of the same view (the camera does not move, the
#  surfel GI converged: the log of GERayTracingConfig::m_gi_profile has no
#  traced young surfels), to find the regression of a change of the global
#  illumination. It prints the mean absolute error, the root mean square
#  error and the PSNR of the images, and writes the difference as an image.
#
#  Usage: gi_compare.py reference.png test.png [difference.png]
#  Needs numpy and Pillow
import sys

import numpy as np
from PIL import Image


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0


def main():
    if len(sys.argv) < 3:
        print("Usage: gi_compare.py reference.png test.png [difference.png]")
        return 2
    reference = load(sys.argv[1])
    test = load(sys.argv[2])
    if reference.shape != test.shape:
        print("The sizes of the images are different: %s and %s" %
              (reference.shape, test.shape))
        return 2
    diff = np.abs(reference - test)
    mae = diff.mean()
    mse = (diff ** 2).mean()
    psnr = float("inf") if mse == 0.0 else 10.0 * np.log10(1.0 / mse)
    print("MAE %.5f RMSE %.5f PSNR %.2f dB, worst pixel %.3f" %
          (mae, np.sqrt(mse), psnr, diff.max()))
    # Mean error of the 3 horizontal bands (sky, middle, ground) so a local
    # regression is not hidden by the rest of the image
    for name, band in zip(("top", "middle", "bottom"),
                          np.array_split(diff, 3, axis=0)):
        print("  %-6s MAE %.5f" % (name, band.mean()))
    if len(sys.argv) > 3:
        # 4 times the error, so the small ones can be seen
        out = np.clip(diff.max(axis=2) * 4.0, 0.0, 1.0)
        Image.fromarray((out * 255.0).astype(np.uint8)).save(sys.argv[3])
        print("Difference written to %s" % sys.argv[3])
    return 0


if __name__ == "__main__":
    sys.exit(main())
