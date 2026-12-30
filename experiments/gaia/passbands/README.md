Total throughput (filter, instrument and atmosphere) against wavelength in Angstrom, from the SVO Filter Profile Service, fetched on 2026-12-28:
`https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=SLOAN/SDSS.r`, and likewise `CTIO/DECam.g` and so on. The service names as
its sources the SDSS DR7 imager pages and the DECam pages of CTIO (total transmission of DES DR1).

`GAIA3.G`, `GAIA3.Gbp` and `GAIA3.Grp` are the Gaia passbands from the same service (`GAIA/GAIA3.Gbp` and so on), fetched on the same day. They give the
colors of blackbodies, with the service's Vega zero points of 3228.75, 3552.01 and 2554.95 Jy.

`LSST.u` to `LSST.y` are the expected total throughputs of Rubin, including the atmosphere at airmass 1.2: `baseline/total_*.dat` of
https://github.com/lsst/throughputs at commit 0bcec2a6bec6 (their version 1.9), fetched on 2026-12-29 and averaged over steps of 1 nm.
