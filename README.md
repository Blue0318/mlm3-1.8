# Segmentation quality assessment without ground truth

ML for Microscopy Hackathon 3, challenge 1.8 (Rosalind Franklin Institute). For every image or
volume (ROI), the candidate segmentations are ranked best first without reference to ground truth.

| Dataset | Modality | ROIs | Candidates per ROI | Ground truth |
|---|---|---|---|---|
| Vesicles | Cryo-electron tomography, 3D | 47 | 8 | 5 ROIs |
| Placenta | Synchrotron X-ray CT, 3D | 20 | up to 10 | 2 ROIs |
| Lamellae | Cryo-FIB SEM, 2D | 169 | 4 | key.csv (proofread label) |

## Method

Each candidate is described by measures of its own shape, each expressed as a fraction of its own
size, by the contrast of the image across its boundary, and by its labelled volume relative to the
other candidates of the ROI. Candidates are compared only through these numbers; masks are never
overlaid, merged or voted on. Measures are converted to ranks within the ROI, and a linear score
$s_k = \mathbf{w}^\top \mathbf{f}_k$ is learned from within-ROI pairs:

$$P(i \succ j) = \sigma\big(\mathbf{w}^\top(\mathbf{f}_i - \mathbf{f}_j)\big)$$

For the lamellae, where one label per image is known to be proofread, this is the pairwise form of
the conditional logit $P(k \text{ best}) = \operatorname{softmax}_k(s)$.

Validation holds out one ROI at a time (lamellae: one lamella at a time), with every modelling
choice made inside the loop. Reported: Spearman correlation between score and true Dice within each
held-out ROI (mean and range), top-1 hit rate and Dice lost at the top pick, and the area under the
risk–coverage curve. Baselines: random order and ranking by labelled volume alone.

## Layout

```
src/qc18/        io, features, model, validate, submit
notebooks/       colab_driver.ipynb (stages 00-06)
tests/           synthetic-data tests (pytest)
config.yaml      paths, Zenodo record IDs, dataset layout
outputs/         ranking CSVs, environment.txt
```

## Running

1. Open `notebooks/colab_driver.ipynb` in Colab and run the setup cells. They mount Drive, clone
   this repository and install `requirements.txt`.
2. Enter the Zenodo record IDs in `config.yaml`; stage 00 downloads directly into
   `MyDrive/1.8/data/raw` and verifies each file's MD5.
3. Run stages 01–06 in order. Stage 06 writes `<dataset>_ranking.csv` (one column, `file`) and checks
   that each candidate appears exactly once and every ROI is complete.

Locally: `pip install -r requirements.txt && PYTHONPATH=src pytest -q tests`.

## Reproducibility

Raw data remain on Zenodo and are referenced by record ID and checksum, not copied into the
repository. Each run records the package versions (`outputs/environment.txt`) and the git commit
that produced each ranking.

## References

- Kohlberger T, Singh V, Alvino C, Bahlmann C, Grady L. Evaluating segmentation error without ground truth. MICCAI 2012, LNCS, pp. 528–536. doi:10.1007/978-3-642-33415-3_65
- Zenk M, et al. Comparative benchmarking of failure detection methods in medical image segmentation: unveiling the role of confidence aggregation. Med Image Anal 2025;101:103392. doi:10.1016/j.media.2024.103392
- Valindria VV, et al. Reverse classification accuracy: predicting segmentation performance in the absence of ground truth. IEEE Trans Med Imaging 2017;36:1597–1606. doi:10.1109/TMI.2017.2665165
- Chen H, Murphy RF. Evaluation of cell segmentation methods without reference segmentations. Mol Biol Cell 2023;34(6):ar50. doi:10.1091/mbc.E22-08-0364
- Khosrozadeh A, et al. CryoVesNet: a dedicated framework for synaptic vesicle segmentation in cryo-electron tomograms. J Cell Biol 224(1):e202402169. doi:10.1083/jcb.202402169
