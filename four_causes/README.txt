-These NLP scripts are built to be able to have LLMs return Aristotle's four causes for a particular thing.

-The LLM, settings, prompt, etc are all stored in the file "Modelfile", which is used via Ollama to create a custom model which can then get run. For example:
SETUP: "ollama create biocauses -f Modelfile"
USE: "ollama run biocauses 'neutrophil'"

-the script "four_causes.sh" can be used to stream the main output and "thinking process" text into output files as the text generates. It also has some custom code at the end to text me the report file!

-In the event a user wants to generate the four causes for a dubious acronym/abbreviation, a very short query is passed to gemini (via API) simply to have gemini search google, tap into its wider breadth of information, etc to return the full spelling-out of the most likely acronym, given the biological context plus any other context provided.
USE: "bash four_causes.sh --abbreviation GDMT cardiology"
