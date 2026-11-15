# MLPR manuscript

**Jinshuo Li**.

[Main paper](main.pdf) · [Supplement](supplementary.pdf)

The manuscript includes the implemented architecture, training objectives,
coverage-aware data protocol, measured public pretrained comparisons, component
analysis, and an observed training trace. It retains ICCV 2025 two-column page
geometry with **Times New Roman: 18-point titles, 10-point body text and
captions, and 8-point figure labels**. These sizes intentionally override
the template defaults. Mathematical
notation uses matching TeX Gyre Termes Math for symbol coverage and standard
script sizes. Ordinary text never silently falls back to a substitute serif.

[Teaser PDF](figures/teaser.pdf) · [Architecture PDF](figures/architecture.pdf) ·
[Component analysis PDF](figures/components.pdf) · [Training trace PDF](figures/trajectory.pdf)

All four PDFs retain vector text and drawing paths. Photographs remain embedded
raster images at their source pixel dimensions; they are not flattened with
the vector diagram. [Standalone architecture assets](assets/architecture/README.md)
include the original scene and three unscaled source plate crops.

## Completed content

- Three newly inspected, outcome-selected challenging plate examples: perspective,
  reflection, and headlight glare. Each is shown for all four systems, with
  recorded prediction boxes and colored transcription differences.
- A 3 x 4 qualitative matrix with recorded boxes and transcriptions, plus a
  five-metric raw-percentage dot comparison that highlights the gap to the
  strongest baseline. These metrics are correlated.
- A vector model diagram, tensor dimensions, objectives, and parameter counts.
- HyperLPR3, YOLOv5 + OCR, and YOLOv8 + OCR measured on identical frozen images.
- Five fixed-checkpoint configurations: complete, single scale, greedy decoding,
  province bias removed, and native feature fusion removed; plus selected cases.
- Both training-stage logs and reviewed-core evaluations through the captured
  update, with the unobserved remainder of the 100k schedule left blank/shaded.
- Supplementary coordinate, migration, coverage, sampling, and per-source tables.

The graphical revision takes design cues from CodeFormer, ProPainter, and
ACE-Ego-Hand without reusing their assets. The design record is
`evidence/figure_design.json`. The author block contains only Jinshuo Li, and
references do not print website addresses.

The full schedule is **100k cumulative optimizer updates**: 20k foundation plus
80k continuation. The native reader enters at cumulative 24k. Published ID/OOD
comparisons and component analysis use cumulative 53k (continuation step 33k).
The training plot's latest observed step is separately recorded in
`evidence/numbers.tex` and `evidence/snapshot.json`; it does not imply completed
100k training. Final-endpoint and expanded-dataset measurements remain pending.

The baseline comparison uses public pretrained systems with different training
exposure and inference budgets. Fixed-checkpoint component interventions do not
measure an independently retrained counterfactual. Greedy decoding's slightly
higher F1 is reported without replacing the predefined full-model protocol.
The reviewed core remains monitored validation; ID source annotations remain
partial; the crop evaluation is geographically concentrated and is not E2E.

## Typography and fonts

LuaLaTeX, `fontspec`, `unicode-math`, and a locally installed licensed Times New
Roman family are required. Font binaries are not redistributed here. The local
build uses the Microsoft Core Fonts Times family, with provenance and hashes in
`evidence/font_provenance.json`. Figures embed the actual Times New Roman font.
Their labels are 8 TeX points at the final 6.875-inch insertion width, using the
exact PDF-point conversion rather than scaling a smaller plot's typography.
Math scripts retain standard relative sizes. `evidence/build_receipt.json`
records embedded fonts, text sizes, PDF page counts, and geometric checks.
The optional inspector is installed from `requirements-editing.txt` and runs as
`python paper/scripts/verify_pdf.py` after compilation.

## Build and regenerate

```bash
make -C paper
```

Normal builds use the committed figures, aggregate evidence, and tables; they do
not run inference, access raw datasets, or refresh live training numbers.

To update only the training figure typography from the frozen evidence:

```bash
python paper/scripts/snapshot_results.py --render-frozen
```

Explicit editorial regeneration requires local private artifacts:

```bash
/root/miniconda3/envs/lpr/bin/python paper/scripts/build_figures.py
/root/miniconda3/envs/lpr/bin/python paper/scripts/snapshot_results.py
/root/miniconda3/envs/lpr/bin/python paper/scripts/build_supplement_tables.py
make -C paper
```

To repeat the component analysis without changing training or TensorBoard:

```bash
python -m tools.evaluate_paper_ablations \
  --checkpoint data/audits/external_sample_1000_seed20261115_step033000_20261115_021850/model_snapshot.pt \
  --reference-run data/audits/id_sample_1000_seed20261115_step033000_20261115_025238
```

Evidence snapshots record source-file digests and the complete logged prefix
read at capture time. The private runs contain image-level predictions and
checkpoint artifacts; only aggregate results and the specifically authorized
publication figures are committed. Display windows are chosen around annotated plates after inference only; they
do not supply regions or text to any evaluated predictor. No labels, training
configuration, benchmark
membership, or checkpoint counters are changed to prepare this manuscript.

## Template provenance

`iccv.sty` and `ieeenat_fullname.bst` remain unchanged copies from the
[official ICCV 2025 author kit](https://media.eventhosts.cc/Conferences/ICCV2025/ICCV2025-Author-Kit.zip).
`UPSTREAM_TEMPLATE.md` and `evidence/template_provenance.json` retain provenance.
The style year identifies the formatting source, not a submission or acceptance.
Final venue-specific formatting and final-data replacement remain editorial steps.
