# MLPR paper draft

This directory contains a thorough English manuscript in the **official ICCV 2025 two-column style**, plus a separate implementation supplement. It is a working draft, not an accepted or submitted ICCV paper. Author information is intentionally unfinished.

- `main.tex` and `sections/`: main manuscript, method equations, data audit, protocol, measured development snapshots, and limitations.
- `supplementary.tex`: coordinate contracts, supervision states, checkpoint migration, sampling, and geometric-capacity evidence.
- `main.pdf` and `supplementary.pdf`: compiled reading copies.
- `references.bib`: primary research, source dataset, and standards references.
- `evidence/snapshot.json`: frozen aggregate measurements and source digests; no identifying examples or raw transcripts.
- `figures/trajectory.pdf`: a measured training trajectory, not an architecture diagram or ablation.

The requested **Model Structure**, **Model Comparison**, and **Ablation Study** subsections are explicit placeholders. They contain no invented diagrams, competitor results, controlled comparisons, or significance claims. The main method describes the implemented concepts and objectives while leaving detailed architecture presentation reserved. No ablation experiments are scheduled or run by the paper scripts.

The final native-reader 80k training result is pending. The paper labels early checkpoints and distinguishes the preserved 20k baseline, the augmentation phase, and the native-reader continuation. Multiple interventions and further training are coupled; the paper does not attribute gains to individual changes. The clean core is now a validation set used for monitoring and selection, not an untouched final test. See the evidence snapshot for the exact capture point.

## Build

With a standard TeX Live installation containing LaTeX base/recommended/extra packages and recommended fonts:

```bash
cd paper
make
```

Normal builds use the committed evidence and do not access training data or a GPU. To deliberately capture a new aggregate snapshot from the configured local workspace:

```bash
/root/miniconda3/envs/lpr/bin/python paper/scripts/snapshot_results.py
make -C paper
```

Review and commit a changed snapshot with its regenerated table/plot. The script never changes annotations, checkpoint weights, or training state. It requires the existing private local artifacts, so a repository clone alone cannot refresh the evidence. Compiled PDFs can be opened without those artifacts.

## Template provenance

`iccv.sty` and `ieeenat_fullname.bst` are copied unchanged from the [official ICCV 2025 author kit](https://media.eventhosts.cc/Conferences/ICCV2025/ICCV2025-Author-Kit.zip), linked by the [ICCV 2025 author guidelines](https://iccv.thecvf.com/Conferences/2025/AuthorGuidelines). `UPSTREAM_TEMPLATE.md` retains the kit's original README. The draft uses the camera-ready layout with page numbers, not a confidential submission header. Style comments and attribution are retained. The template year identifies the formatting source and is not a claim of conference submission.

Before any actual submission, fill authorship and reserved sections, complete and verify the final evaluation, check the target year's current kit and page policy, and perform the required anonymization. Main content and supplementary material remain separate documents.
