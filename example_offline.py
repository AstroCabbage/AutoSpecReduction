"""Check local frame selection with tiny synthetic FITS images, without a login."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits

import AutoSpecReduction_public as reduction


def main():
    frames = [
        ("bias", "bias_spec", 0, "mirror_out lamp_off"),
        ("flat", "flat_spec", 10, "mirror_in lamp_halogen"),
        ("standard", "Feige98", 60, "mirror_out lamp_off"),
        ("science", "DemoStar", 600, "mirror_out lamp_off"),
        ("arc", "HeNe", 20, "mirror_in lamp_helium_neon"),
    ]
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for index, (role, name, seconds, optics) in enumerate(frames):
            image = fits.PrimaryHDU(np.zeros((16, 32), dtype=np.int16))
            image.header.update({
                "OBJECT": name,
                "DATE-OBS": f"2025-01-01T12:{index * 12:02d}:00",
                "FILTER": f"slit1.8 grism3 {optics}",
                "EXPTIME": seconds,
                "AIRMASS": 1.15,
            })
            image.writeto(root / f"demo_{role}.fits")

        selected = reduction.discover_local(root, reduction.STANDARD_CATALOG_DIR)
        expected = [root / f"demo_{role}.fits" for role, *_ in frames]
        matched = [*selected.bias, *selected.flat, selected.standard, *selected.science,
                   selected.science_arcs[str(selected.science[0])]]
        if matched != expected or selected.standard_arc != expected[-1]:
            raise RuntimeError("Unexpected calibration or science frame selection")
        if selected.standard_table.name != "feige98.dat":
            raise RuntimeError("Unexpected standard-star reference table")
        extinction = np.loadtxt(reduction.EXTINCTION_FILE)
        if extinction.ndim != 2 or extinction.shape[1] < 2 or not np.isfinite(extinction).all():
            raise ValueError("Invalid extinction curve")
        print(f"PASS  DemoStar / {selected.config.grism} / {selected.standard_name}")
        print("Matched 5 synthetic FITS frames, feige98.dat and LJextinct.dat")


if __name__ == "__main__":
    main()
