
RESEARCH_FOLDER <- '"C:/Users/jonat/OneDrive - Northwestern University/medical_school/~AOSC/00_muller_lab"'

doi_list <- c(
  "10.1242/dev.191767"
)

for (doi in doi_list) {
  print(paste0("Saving paper w/ DOI ", doi, " ..."))
  system2("python", args = c("-m", "PyPaperBot",
                             "--doi", doi,
                             "--dwn-dir", RESEARCH_FOLDER,
                             "--use-doi-as-filename",
                             "--restrict", "1"
    ))
}
