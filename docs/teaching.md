# Teaching with pymetrix

For lecturers and trainers. pymetrix is free, runs on students' own laptops or in the browser, and shows the Python
behind every dialog, so a course can start with menus and move to code without changing tools. This section has
ready-made material, ways to run it, and how to write your own.

## The material

| Course | What it covers | Pages |
| --- | --- | --- |
| **Example course** | Lecture 1: a consumption function, OLS against IV. Lab 2: from estimates to a model and back, with an instructor solution. Lab 3: a quarterly forecast round, from data to report, also a guided case study in the app. Lab 4: pymetrix as a Python library. | [Lecture 1](../examples/course/01_consumption.ipynb), [Lab 2](../examples/course/02_lab.ipynb), [Lab 3](../examples/course/03_forecast_round.ipynb), [Lab 4](../examples/course/04_engine.ipynb) |
| **Forecasting course** | Six labs following the topics of Elliott and Timmermann's *Economic Forecasting*: loss functions, comparing forecasts, combination, density forecasts, many predictors, breaks. Each on simulated data with known answers, checked against an independent calculation. | [Overview and coverage by chapter](../examples/forecasting/README.md) |

Each page shows its notebook's explanations and code; download the notebook from the page to run it and see the
results. Every notebook runs from start to finish in pymetrix's test suite, so the material keeps working as
pymetrix changes, and none of it uses AI.

The worked solutions are kept apart from the students' material, in the repository's
[instructor solutions](../examples/solutions/README.md).

## Getting it to students

- **Their own laptops:** install pymetrix ([Install](install.md)), then open the notebooks with `jupyter lab`, or the
  desktop app with `pymetrix-gui`.
- **In the browser:** [open a codespace](https://codespaces.new/GeoffHeenan/pymetrix) on the repository; the desktop app and the notebooks run in a browser
  tab with nothing to install.
- **Computer labs and JupyterHub:** install pymetrix once in the lab image or the hub's environment. On a hub,
  students use the notebooks and the Jupyter forms, the same dialogs with their code shown.
- **Pin the version** for the term, so every student gets the same results: see
  [Stability and versions](stability.md).

## In the app

- **Help → Course material…** adds a course folder to the app's help: each lecture or lab then appears on the help
  pages it links to.
- **Guided case studies** (the `pymetrix-guide` plugin, View → Guide) take a student through a workflow one step at
  a time in the real dialogs, with a check at each step. Lab 3 is the first.
- **The AI assistant** can be limited by a course to explaining, with no steps proposed, or switched off.

## Writing your own

- [Teaching a forecasting session](teaching-forecasting.md): one class of two and a half hours, built on two of the
  forecasting labs.
- [Writing a case study](case-studies.md): a guided workflow for the Guide panel.
- [Exercise packs](exercise-packs.md): guided estimation exercises that ship on their own.
