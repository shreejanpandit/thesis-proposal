% pu-soe-proposal.cls — PU SoE MSc research proposal (edit formatting here only)

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{pu-soe-proposal}[2026/06/14 PU SoE Proposal]

\LoadClass[12pt,a4paper,openany]{report}

\RequirePackage[a4paper,left=1.25in,right=1in,top=1in,bottom=1in,headheight=14pt]{geometry}
\RequirePackage{newtxtext,newtxmath}
\RequirePackage{setspace}
\setstretch{1.5}
\setlength{\parskip}{6pt plus 1pt minus 1pt}
\setlength{\parindent}{0pt}
\RequirePackage{microtype,graphicx,booktabs,array,longtable,tabularx,ragged2e,enumitem,amsmath,pgfgantt,float,needspace,rotating}
\setlist[itemize]{itemsep=2pt, parsep=0pt, topsep=4pt, partopsep=0pt}
\setlist[enumerate]{itemsep=2pt, parsep=0pt, topsep=4pt, partopsep=0pt}
\RequirePackage{tikz}
\usetikzlibrary{arrows.meta,positioning,shapes.geometric}
\RequirePackage{caption}
\captionsetup{font=small,labelfont=bf,justification=justified,singlelinecheck=false}

% Headings — sections via titlesec; chapters match ABSTRACT spacing (no \chapter* gap)
\RequirePackage[compact]{titlesec}
\titleformat{\section}{\bfseries\fontsize{16}{19}\selectfont}{\thesection}{0.8em}{}
\titleformat{\subsection}{\bfseries\fontsize{12}{15}\selectfont}{\thesubsection}{0.8em}{}
\titleformat{\subsubsection}{\bfseries\fontsize{12}{15}\selectfont}{\thesubsubsection}{0.8em}{}
\titlespacing*{\section}{0pt}{12pt}{6pt}
\titlespacing*{\subsection}{0pt}{6pt}{4pt}
\titlespacing*{\subsubsection}{0pt}{6pt}{4pt}

% Front matter + chapter titles — centered; chapter number and title on separate lines
% Use \centering (not center env) so title-to-body space matches across pages
\newcommand{\prelimheading}[1]{%
  {\centering\bfseries\fontsize{20}{24}\selectfont \MakeUppercase{#1}\par}%
  \vspace{6pt}}
\newcommand{\Pu@chapterhead}[1]{%
  {\centering\bfseries\fontsize{20}{24}\selectfont \MakeUppercase{\@chapapp} \thechapter\par}%
  {\centering\bfseries\fontsize{20}{24}\selectfont \MakeUppercase{#1}\par}%
  \vspace{6pt}}

\makeatletter
\newcommand{\Pu@chapter}[1]{%
  \cleardoublepage
  \ifnum \c@secnumdepth>\m@ne
    \refstepcounter{chapter}%
    \typeout{\@chapapp\space\thechapter.}%
    \addcontentsline{toc}{chapter}{\protect\numberline{\thechapter}\MakeUppercase{#1}}%
  \fi
  \chaptermark{#1}%
  \addtocontents{lof}{\protect\addvspace{10\p@}}%
  \addtocontents{lot}{\protect\addvspace{10\p@}}%
  \Pu@chapterhead{#1}%
  \@afterheading}
\newcommand{\Pu@schapter}[1]{%
  \cleardoublepage
  \chaptermark{#1}%
  \addtocontents{lof}{\protect\addvspace{10\p@}}%
  \addtocontents{lot}{\protect\addvspace{10\p@}}%
  \prelimheading{#1}%
  \@afterheading}
\renewcommand{\chapter}{\@ifstar{\Pu@schapter}{\Pu@chapter}}
\makeatother

% Page numbers
\RequirePackage{fancyhdr}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}\fancyfoot[C]{\thepage}
\fancypagestyle{plain}{\fancyhf{}\renewcommand{\headrulewidth}{0pt}\fancyfoot[C]{\thepage}}
\fancypagestyle{coverpage}{\fancyhf{}\renewcommand{\headrulewidth}{0pt}}

\RequirePackage[hidelinks]{hyperref}
\RequirePackage{csquotes}
\RequirePackage[backend=biber,style=apa,sorting=nyt,language=american]{biblatex}

% Front matter pages (use \prelimheading above)
\newcommand{\frontmatterpage}[1]{\cleardoublepage\thispagestyle{coverpage}\prelimheading{#1}}
\newcommand{\frontmatterchapter}[1]{%
  \cleardoublepage\pagenumbering{roman}\setcounter{page}{4}\pagestyle{fancy}%
  \prelimheading{#1}\phantomsection\addcontentsline{toc}{chapter}{#1}}
\newcommand{\frontmattertocentry}[1]{%
  \cleardoublepage\prelimheading{#1}\phantomsection\addcontentsline{toc}{chapter}{#1}}

% TOC
\renewcommand{\contentsname}{TABLE OF CONTENT}
\renewcommand{\listfigurename}{LIST OF FIGURES}
\renewcommand{\listtablename}{LIST OF TABLES}
\RequirePackage{tocloft}
\setlength{\cftchapnumwidth}{6.2em}
\setlength{\cftsecindent}{21pt}
\setlength{\cftsubsecindent}{42pt}
\renewcommand{\cftchapfont}{\normalfont}
\renewcommand{\cftchappresnum}{CHAPTER~}
\renewcommand{\cftchapaftersnum}{:}
\renewcommand{\cftchapaftersnumb}{\space}
% Same leader density for every TOC line (front matter + chapters + sections)
\renewcommand{\cftdotsep}{4.5}
\renewcommand{\cftchapdotsep}{\cftdotsep}
\renewcommand{\cftchapleader}{\cftdotfill{\cftdotsep}}
\renewcommand{\cftsecleader}{\cftdotfill{\cftdotsep}}
\renewcommand{\cftsubsecleader}{\cftdotfill{\cftdotsep}}
\setlength{\cftbeforechapskip}{0pt}
\setlength{\cftbeforesecskip}{0pt}
\setlength{\cftbeforefigskip}{0pt}
\setlength{\cftbeforetabskip}{0pt}

\makeatletter
\newcommand{\Pu@startlist}[3]{%
  \cleardoublepage\begingroup\setlength{\parskip}{0pt}\let\addvspace\@gobble
  \prelimheading{#1}\phantomsection\addcontentsline{toc}{chapter}{#2}\@starttoc{#3}\endgroup}
\let\Pu@appendix\appendix
\renewcommand{\appendix}{%
  \Pu@appendix
  \addtocontents{toc}{%
    \protect\renewcommand{\protect\cftchappresnum}{APPENDIX~}%
  }%
}
\AtBeginDocument{%
  \renewcommand{\tableofcontents}{\Pu@startlist{\contentsname}{\contentsname}{toc}}%
  \renewcommand{\listoffigures}{\Pu@startlist{\listfigurename}{\listfigurename}{lof}}%
  \renewcommand{\listoftables}{\Pu@startlist{\listtablename}{\listtablename}{lot}}%
}
\makeatother

% Metadata (override in metadata.tex)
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

\newcommand{\makecoverpage}{%
  \thispagestyle{coverpage}\begin{titlepage}\centering\vspace*{1.5cm}
  {\bfseries\MakeUppercase{\SchoolName}}\\[0.4cm]
  {\bfseries\MakeUppercase{\UniversityName}}\\[1.8cm]
  {\bfseries\fontsize{18}{22}\selectfont RESEARCH PROPOSAL}\\[1.8cm]
  {\bfseries\fontsize{14}{18}\selectfont \ProposalTitle}\\[0.4cm]
  \ifx\ProposalSubtitle\empty\else{\fontsize{12}{15}\selectfont \ProposalSubtitle}\\[0.4cm]\fi
  \vfill{\normalsize Submitted By:}\\[0.4cm]{\bfseries \AuthorName}\\[0.2cm]
  {\normalsize PU Registration Number: \AuthorRegNo}\\
  {\normalsize Exam Roll Number: \AuthorRollNo}\\[1.2cm]
  {\normalsize Supervisor:}\\{\normalsize \SupervisorName}\\[1.2cm]
  {\normalsize A Thesis Proposal Submitted to the}\\
  {\normalsize Office of the Director / Graduate Research Committee}\\[0.2cm]
  {\normalsize In Partial Fulfillment of the Requirements for the Degree of}\\[0.2cm]
  {\bfseries \DegreeName}\\[1.2cm]
  {\normalsize \SubmissionCity}\\{\normalsize \SubmissionMonth\ \SubmissionYear}
  \end{titlepage}}

\endinput
