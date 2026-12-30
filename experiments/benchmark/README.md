# The brown dwarfs of Lang et al. (2009)

Lang, Hogg, Jester & Rix (2009, AJ 137, 4400) fitted a moving point source to the pixels of all SDSS images of Stripe 82 at once, for 19 very red sources, and published a position, parallax and proper motion of each. It is the nearest thing to a benchmark for stacks of images in which things move. They took the registration of the images from the survey, and noted that it drifts by about 10 mas/yr.

- `lang2009.tsv`: their Table 1.
- `fetch.py`: the positions of the sources in single z-band images (from the Stripe 82 database of DR7, which includes the runs of the supernova survey), and of the stars in the same images (from the `tsObj` files of the Data Archive Server).
- `run.py`: each image tied to Gaia DR4 with the survey's own calibration, with affine ties, and with our model of a single exposure; position, parallax and motion of each source; scores.
- `decam.py`: the same sources in DECam images of 2012 to 2023, tied to DR4. These motions owe nothing to SDSS and are the yardstick.
- `decam_layout.json`: where each detector of DECam is in the field of view, in degrees from the pointing, from the header of one image.
- `ultracool.tsv`: motions from other surveys, from the UltracoolSheet 2.1.0 (doi:10.5281/zenodo.15802304, CC BY 4.0). They serve as a second check.

What differs from the original measurement: we use positions in single images, in z only, and all runs until 2007; they used the pixels, in i and z, of the runs of the first co-addition, including images in which a source is not detected. `run.py score` therefore also gives our results for the years before the fall of 2005 alone ("coadd").
