
import pypdftk
import os
import subprocess

RESEARCH_FOLDER = "C:\Users\jonat\OneDrive - Northwestern University\medical_school\~AOSC"


doi_list = [
  "10.1242/dev.191767"
]

for doi in doi_list:
  subprocess.run(['python -m PyPaperBot --doi=' + doi + ' --dwn-dir=os.path.join(RESEARCH_FOLDER, "00_muller_lab") -use-doi-as-filename'], \
    shell=True)


subprocess.run(['python', '-m', 'PyPaperBot'])

