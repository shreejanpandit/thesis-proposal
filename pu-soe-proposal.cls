% pu-soe-proposal.cls
% Pokhara University, School of Engineering — Research Proposal Format
% Based on PU SoE Standard PhD Proposal Format (applicable to MSc)
% Edit formatting here only — not in chapter files.

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{pu-soe-proposal}[2026/06/13 PU SoE Research Proposal Class]

% ---------------------------------------------------------------------------
% Base class
% ---------------------------------------------------------------------------
\LoadClass[12pt,a4paper,openany]{report}

% ---------------------------------------------------------------------------
% Page layout (PU SoE: left 1.25 in; other margins 1 in)
% ---------------------------------------------------------------------------
\RequirePackage[
  a4paper,
  left=1.25in,
  right=1in,
  top=1in,
  bottom=1in,
  headheight=14pt
]{geometry}

% ---------------------------------------------------------------------------
% Fonts — Times New Roman equivalent (pdfLaTeX + Overleaf compatible)
% For exact TNR on MacTeX with XeLaTeX, see README.md
% ---------------------------------------------------------------------------
\RequirePackage{newtxtext,newtxmath}

% ---------------------------------------------------------------------------
% Spacing — 1.5 line spacing; 6 pt after paragraphs
% ---------------------------------------------------------------------------
\RequirePackage{setspace}
\setstretch{1.5}
\setlength{\parskip}{6pt plus 1pt minus 1pt}
\setlength{\parindent}{0pt}

% ---------------------------------------------------------------------------
% Micro-typography
% ---------------------------------------------------------------------------
\RequirePackage{microtype}

% ---------------------------------------------------------------------------
% Graphics, tables, colors
% ---------------------------------------------------------------------------
\RequirePackage{graphicx}
\RequirePackage{booktabs}
\RequirePackage{array}
\RequirePackage{longtable}
\RequirePackage{caption}
\captionsetup{
  font=small,
  labelfont=bf,
  justification=justified,
  singlelinecheck=false
}

% ---------------------------------------------------------------------------
% Headings — PU SoE sizes: chapter 20 pt; major 16 pt; sub 12 pt bold
% ---------------------------------------------------------------------------
\RequirePackage{titlesec}

\titleformat{\chapter}[display]
  {\normalfont\bfseries\fontsize{20}{24}\selectfont}
  {CHAPTER \thechapter:}
  {0.8em}
  {\MakeUppercase}

\titleformat{\section}
  {\normalfont\bfseries\fontsize{16}{19}\selectfont}
  {\thesection}
  {0.8em}
  {}

\titleformat{\subsection}
  {\normalfont\bfseries\fontsize{12}{15}\selectfont}
  {\thesubsection}
  {0.8em}
  {}

\titleformat{\subsubsection}
  {\normalfont\bfseries\fontsize{12}{15}\selectfont}
  {\thesubsubsection}
  {0.8em}
  {}

\titlespacing*{\chapter}{0pt}{0pt}{18pt}
\titlespacing*{\section}{0pt}{12pt}{6pt}
\titlespacing*{\subsection}{0pt}{6pt}{4pt}
\titlespacing*{\subsubsection}{0pt}{6pt}{4pt}

% ---------------------------------------------------------------------------
% Headers / footers
% ---------------------------------------------------------------------------
\RequirePackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\fancyfoot[C]{\thepage}

\fancypagestyle{plain}{%
  \fancyhf{}
  \renewcommand{\headrulewidth}{0pt}
  \fancyfoot[C]{\thepage}
}

% Cover page — no page number
\fancypagestyle{coverpage}{%
  \fancyhf{}
  \renewcommand{\headrulewidth}{0pt}
}

% ---------------------------------------------------------------------------
% Hyperlinks (load late; colored links for draft)
% ---------------------------------------------------------------------------
\RequirePackage[hidelinks]{hyperref}
\hypersetup{
  pdftitle={Research Proposal},
  pdfauthor={},
  pdfsubject={PU SoE Research Proposal}
}

% ---------------------------------------------------------------------------
% Lists
% ---------------------------------------------------------------------------
\RequirePackage{enumitem}
\setlist{nosep, leftmargin=*}

% ---------------------------------------------------------------------------
% Gantt chart support
% ---------------------------------------------------------------------------
\RequirePackage{pgfgantt}

% ---------------------------------------------------------------------------
% APA references via biblatex
% ---------------------------------------------------------------------------
\RequirePackage[
  backend=biber,
  style=apa,
  sorting=nyt,
  language=american
]{biblatex}

% ---------------------------------------------------------------------------
% Useful math (amssymb omitted — conflicts with newtxmath)
% ---------------------------------------------------------------------------
\RequirePackage{amsmath}

% ---------------------------------------------------------------------------
% Unnumbered front-matter section helper (Abstract, Abbreviations, etc.)
% ---------------------------------------------------------------------------
\newcommand{\frontmatterchapter}[1]{%
  \cleardoublepage
  \chapter*{#1}
  \addcontentsline{toc}{chapter}{#1}
}

% ---------------------------------------------------------------------------
% Metadata placeholders — override in metadata.tex
% ---------------------------------------------------------------------------
\newcommand{\ProposalTitle}{[Proposal Title]}
\newcommand{\ProposalSubtitle}{}
\newcommand{\AuthorName}{[Candidate Name]}
\newcommand{\AuthorRegNo}{[PU Registration Number]}
\newcommand{\AuthorRollNo}{[Exam Roll Number]}
\newcommand{\AuthorEmail}{[email@example.com]}
\newcommand{\DegreeName}{Master of Science in Computer Science}
\newcommand{\ProgramLabel}{MSc in Computer Science}
\newcommand{\UniversityName}{Pokhara University}
\newcommand{\SchoolName}{School of Engineering}
\newcommand{\SubmissionCity}{Pokhara, Nepal}
\newcommand{\SubmissionMonth}{June}
\newcommand{\SubmissionYear}{2026}
\newcommand{\SupervisorName}{[Supervisor Name]}
\newcommand{\SupervisorDesignation}{[Designation]}
\newcommand{\SupervisorDepartment}{Computer Science and Information Technology}

% ---------------------------------------------------------------------------
% Cover page command
% ---------------------------------------------------------------------------
\newcommand{\makecoverpage}{%
  \thispagestyle{coverpage}
  \begin{titlepage}
    \centering
    \vspace*{1.5cm}
    {\bfseries\MakeUppercase{\SchoolName}}\\[0.4cm]
    {\bfseries\MakeUppercase{\UniversityName}}\\[1.8cm]
    {\bfseries\fontsize{18}{22}\selectfont RESEARCH PROPOSAL}\\[1.8cm]
    {\bfseries\fontsize{14}{18}\selectfont \ProposalTitle}\\[0.4cm]
    \ifx\ProposalSubtitle\empty\else
      {\fontsize{12}{15}\selectfont \ProposalSubtitle}\\[0.4cm]
    \fi
    \vfill
    {\normalsize Submitted By:}\\[0.4cm]
    {\bfseries \AuthorName}\\[0.2cm]
    {\normalsize PU Registration Number: \AuthorRegNo}\\
    {\normalsize Exam Roll Number: \AuthorRollNo}\\[1.2cm]
    {\normalsize Supervisor:}\\
    {\normalsize \SupervisorName}\\[1.2cm]
    {\normalsize A Thesis Proposal Submitted to the}\\
    {\normalsize Office of the Director / Graduate Research Committee}\\[0.2cm]
    {\normalsize In Partial Fulfillment of the Requirements for the Degree of}\\[0.2cm]
    {\bfseries \DegreeName}\\[1.2cm]
    {\normalsize \SubmissionCity}\\
    {\normalsize \SubmissionMonth\ \SubmissionYear}
  \end{titlepage}
}

\endinput
