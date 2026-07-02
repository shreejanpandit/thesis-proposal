# PU SoE MSc Research Proposal — LaTeX Template

Professional LaTeX template for Pokhara University, School of Engineering research proposals (MSc / PhD). Pre-configured for the **deviation-based failure attribution** thesis topic with PU SoE formatting from Dr. Udaya Raj Dhungana's guidelines.

## Quick start

### Overleaf (recommended for beginners)

1. Create a **New Project → Upload Project**
2. Zip the `proposal-latex` folder and upload
3. Set **Main document** to `main.tex`
4. Click **Recompile**

Overleaf includes `latexmk` and `biber` by default.

### Local (MacTeX)

```bash
cd proposal-latex
make          # builds main.pdf
make clean    # removes auxiliary files
```

Requires: MacTeX (pdfLaTeX + biber + latexmk)

## Project structure

```
proposal-latex/
├── main.tex                 ← entry point (do not put content here)
├── metadata.tex             ← EDIT: title, name, supervisor, dates
├── pu-soe-proposal.cls      ← ALL formatting (margins, fonts, headings)
├── references.bib           ← bibliography (APA via biblatex)
├── frontmatter/
│   ├── declaration.tex
│   ├── supervisor.tex
│   ├── abstract.tex
│   ├── abbreviations.tex
├── chapters/
│   ├── ch01-introduction.tex
│   ├── ch02-literature.tex
│   ├── ch03-problem.tex
│   ├── ch04-methodology.tex
│   ├── ch05-contributions.tex
│   └── ch06-workplan.tex    ← includes Gantt chart
├── backmatter/
│   └── appendices.tex
└── figures/                 ← put PDF/PNG figures here
```

## What to edit (one place per concern)

| Want to change… | Edit this file |
|-----------------|----------------|
| Title, name, reg no, dates, supervisor | `metadata.tex` |
| Margins, fonts, heading sizes, spacing | `pu-soe-proposal.cls` |
| Abstract | `frontmatter/abstract.tex` |
| Abbreviations | `frontmatter/abbreviations.tex` |
| Chapter content | `chapters/chXX-*.tex` |
| References | `references.bib` + `\cite{}` in chapters |
| Gantt chart dates | `chapters/ch06-workplan.tex` |
| Attribution pipeline figure | add `figures/attribution-overview.pdf`, update ch04 |

## PU SoE formatting (built in)

| Requirement | Setting |
|-------------|---------|
| Paper | A4 |
| Margins | Left 1.25 in; others 1 in |
| Font | New Times Roman (Times New Roman equivalent) |
| Body | 12 pt, 1.5 spacing |
| Chapter heading | 20 pt bold, `CHAPTER N:` |
| Section / subsection | 16 pt / 12 pt bold |
| Paragraph spacing | 6 pt after |
| Page numbers | Roman (front matter) → Arabic (Chapter 1) |
| Citations | APA (biblatex-apa + biber) |
| Lists | Auto: TOC, List of Figures, List of Tables |

## Adding a figure

1. Save image as `figures/my-figure.pdf`
2. In chapter file:

```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.85\textwidth]{figures/my-figure}
  \caption{Your caption}
  \label{fig:my-figure}
\end{figure}
```

3. Reference with `Figure~\ref{fig:my-figure}`

## Adding a citation

1. Add BibTeX entry to `references.bib`
2. Cite with `\parencite{key}` or `\textcite{key}`

## Exact Times New Roman (optional)

Default uses `newtxtext` (pdfLaTeX, works everywhere). For exact Times New Roman with XeLaTeX on MacTeX, in `pu-soe-proposal.cls` replace the newtx block with:

```latex
\usepackage{fontspec}
\setmainfont{Times New Roman}
```

Then compile with **XeLaTeX + biber** on Overleaf (Menu → Compiler → XeLaTeX).

## Troubleshooting

| Error | Fix |
|-------|-----|
| `biber not found` | Install MacTeX full; or use Overleaf |
| Empty references | Run biber: `make` (not pdflatex alone) |
| Missing `$` in abstract | Escape `&` as `\&` (already done for Who\&When) |
| Gantt chart overflow | Reduce `x unit=0.42cm` in ch06 |

## Content status

Chapter files contain starter text and `% TODO` markers. Replace placeholders with your final prose. The old `Proposal_MSC_ShreejanPandit.docx` structure is mirrored; topic updated to deviation-based failure attribution via step regeneration.

## Submission

Export **PDF** from Overleaf or `main.pdf` locally. Keep editable `.tex` sources for revisions.
