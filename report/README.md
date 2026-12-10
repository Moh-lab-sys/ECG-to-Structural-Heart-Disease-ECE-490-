# Final report

`report.tex` is the final project report, structured to follow the EECE
490/690 grading rubric section by section (Abstract, Introduction, Literature
Review, Used Model(s) and Dataset(s), Results, Model Analysis and Robustness
Evaluation, Efficiency/Scalability/Resource Constraints, Multimodal Modeling
and Data Fusion, Ethical Considerations and Societal Impact, Conclusion and
Future Work).

**No official Moodle LaTeX template was available when this was written**, so
`report.tex` uses a plain `article`-class layout instead. If the course
provides a `.cls`/`.sty` template, swap the preamble (everything before
`\begin{document}`) for the template's, and the section content should carry
over with little or no change.

## What the numbers are based on

The Used Model(s)/Dataset(s), Results, Model Analysis and Robustness
Evaluation, Efficiency/Scalability/Resource Constraints, and Multimodal
Modeling and Data Fusion sections (the waveform-ResNet modeling, evaluation,
and analysis work) are based on Hayam's completed write-up and real,
executed results for the 1D ResNet waveform model (`notebooks/ECG_to_Structural_Heart_Disease_Screening.ipynb`),
including the full discrimination/screening/calibration tables, the
EchoNext-Mini comparison, the perturbation/adversarial/subgroup/error/
explainability analyses, the training-data- and model-size efficiency
sweeps, and the fusion-contribution analysis, each with its original figure
(`report/figures/`). The CNN architecture sweep (Section 4.5) reports every cell that finished in a
real, complete Colab run: depthwise 1D and 2D CNNs, plain and balanced loss,
threshold 0.5 for structural disease and validation-tuned thresholds for the
other three labels, with confusion matrices. The one cell that did not finish
(2D CNN, balanced loss, tuned thresholds) is marked as such. Sections
describing components that have not yet finished a training run (the
`ecg-plot` image-rendering pipeline, the pretrained-ResNet-18 fine-tune,
confident learning, augmentation, and the conditional GAN) describe their
implemented methodology without invented results.

**Before submitting:** run `notebooks/ECG_new_approaches.ipynb` and the
`ecg_plot` cells of `notebooks/ECG_8cells_runall.ipynb` to completion, then add
their numbers to Section 4.5 and Section 7 (Multimodal). `docs/journey.md` lists
what is still open.

## Compiling

```bash
cd report
pdflatex report.tex
pdflatex report.tex   # run twice for the table of contents and references
```

A pre-built `report.pdf` is committed alongside `report.tex` for convenience;
regenerate it after any edit.
