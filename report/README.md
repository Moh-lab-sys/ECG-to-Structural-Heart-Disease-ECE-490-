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

Every number in the Results, Model Analysis, and Efficiency sections is taken
directly from the already-executed `notebooks/ECG_to_Structural_Heart_Disease_Screening.ipynb`
(the 1D ResNet waveform model, trained and evaluated on the real EchoNext
data on a GPU), plus one partial, real (interrupted) run of the CNN
architecture sweep. Sections describing newer components that have not yet
finished a full training run (the `ecg_plot` image-rendering pipeline, the
pretrained-ResNet-18 fine-tune, confident learning, augmentation, and the
conditional GAN) describe their implemented methodology honestly, without
invented results — flagged explicitly in the text as pending a completed run.

**Before submitting:** fill in the actual group member names on the title
page (currently a placeholder), and re-run the CNN sweep / new-approaches
notebooks to completion so Section 4.3 and Section 6 (Multimodal) can report
real numbers for those components too.

## Compiling

```bash
cd report
pdflatex report.tex
pdflatex report.tex   # run twice for the table of contents and references
```

A pre-built `report.pdf` is committed alongside `report.tex` for convenience;
regenerate it after any edit.
