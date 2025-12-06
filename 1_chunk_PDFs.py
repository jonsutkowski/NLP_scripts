
from pypdf import PdfReader, PdfWriter
import os
import glob

# Define input and output folders, along with how big you want the PDFs to be
# split into.
PDF_INPUT_DIR = os.path.join( os.curdir, "input_PDFs")
PDF_OUTPUT_DIR = os.path.join( os.curdir, "output_PDFs")
MAXIMUM_NUM_PAGES = 100


#Great, now that the input above is stored, we need to do two things: 1) take
# the PDFs which are bigger than the specified MAXIMUM_NUM_PAGES and chunk them
# evenly--with a few pages of overlap between each chunk--and 2) merge the smaller
# PDFs together

# Generate a list of 3-item lists, in which the first item of the list is the
# PDF filename and the second is the number of pages, and the third is a boolean
# indicating whether the PDF has been merged/split up and saved in the output directory
list_of_PDF_filenames = glob.glob(os.path.join(PDF_INPUT_DIR, "**\\*.pdf"), recursive=True)

pdf_list = []
for PDF in list_of_PDF_filenames:
  reader = PdfReader(PDF)
  num_pages = len(reader.pages)
  
  pdf_list += [ [PDF, num_pages, False] ]


#Sort the list by decreasing page number
pdf_list = sorted(pdf_list, key=lambda x: x[1], reverse = True)

#Loop through the list and for each file either 1) split up the PDF or 2) attempt
# to merge the PDF with other PDFs which haven't been saved yet.

for i in range(0, len(pdf_list)):
  row = pdf_list[i]
  filename = row[0]
  num_pages = row[1]
  alreadySaved = row[2]

  if alreadySaved:
    #print("[1_chunk_PDFs.py] Already saved", filename + ". Moving on!")
    continue
  
  if num_pages > MAXIMUM_NUM_PAGES:
    # Quick maths to determine how many chunks. added 10 to the max num of
    # pages because we'll add 5 extra pages to either end of each chunk to have
    # some nice overlap.
    num_chunks = int(num_pages / (MAXIMUM_NUM_PAGES-10) ) + 1
    chunk_size = num_pages / num_chunks

    print("[1_chunk_PDFs.py] Splitting PDF into " + str(num_chunks) + " chunks: " + os.path.basename(filename))
    
    # make a list of the page breaks.
    page_break_index_list = [ ]
    for j in range(0, num_chunks):
      page_break_index_list += [ int(j * num_pages / num_chunks) ]
    page_break_index_list += [num_pages]
    
    # make a 2D list where each 'row' is the first & last page number of each
    # chunk.
    chunk_page_ranges = []
    for j in range(1, len(page_break_index_list)):
      start_page = page_break_index_list[j-1]
      end_page = page_break_index_list[j]
      
      # Add 5 pages on either end of the chunk.
      start_page -= 5
      end_page += 5
      
      if start_page < 1:
        start_page = 1
      if end_page > num_pages:
        end_page = num_pages
      
      chunk_page_ranges += [ [start_page, end_page] ]
    
    # Finally, for each page range save a new pdf.
    number_digits_in_last_page_number = len(str( num_pages ))
    try:
      input_pdf = PdfReader(filename)
    except:
      continue

    for page_range in chunk_page_ranges:
      first_page = page_range[0]
      last_page = page_range[1]
      
      first_page_str = str(first_page).rjust(number_digits_in_last_page_number, '0')
      last_page_str = str(last_page).rjust(number_digits_in_last_page_number, '0')
      
      output_filename_basename = os.path.basename(filename)[:-4] + "_pg" + first_page_str + "-" + last_page_str + ".pdf"
      output_filename = os.path.join( PDF_OUTPUT_DIR, os.path.basename(output_filename_basename) )
      
      # Save the chunk as its own brand-spankin-new PDF!
      output_pdf = PdfWriter()
      for page in input_pdf.pages[first_page-1:last_page-1]:
        output_pdf.add_page(page)
      
      x = output_pdf.write(output_filename)
      
    pdf_list[i][2] = False # Note that this PDF how now officialy been saved.

    continue    # move on to next file (ie, don't proceed to below strategy of combining PDFs
  
  # For all other PDFs that don't need to be split, do the same algorithm:
  # make an output pdf, and keep adding in PDFs until no more fit.
  output_pdf = PdfWriter()

  # Before looping through PDFs, generate the name of the output PDF which will have all merged PDFs.
  # Create the next entry in index.txt
  number_digits_in_total_num_pdfs = len(str( len(pdf_list) ))
  index_string =  str(i).rjust(number_digits_in_total_num_pdfs, '0')
  output_pdf_file_basename =  "merged_" + index_string + ".pdf"
  with open( os.path.join(PDF_OUTPUT_DIR, "~index.txt"), 'a+') as f:
    f.write("\n" + output_pdf_file_basename + ":\n")

  print("[1_chunk_PDFs.py] Generating merged PDF: " + output_pdf_file_basename)

  for j in range(i, len(pdf_list)):
    row_j = pdf_list[j]
    num_pages_j = row_j[1]
    file_j = row_j[0]
    
    if (num_pages_j + len(output_pdf.pages)) < MAXIMUM_NUM_PAGES and not pdf_list[j][2]:
      print("[1_chunk_PDFs.py]   --> " + os.path.basename(file_j))
      try:
        input_pdf = PdfReader(file_j)
      except:
        print("[1_chunk_PDFs.py] Error opening " + file_j)
        continue
      for page in input_pdf.pages:
        output_pdf.add_page(page)
      pdf_list[j][2] = True # Note that this PDF has now officially been saved
      # (not saved as a file yet, but saved into "output_pdf" which will eventually
      # get saved as a pdf)

      with open(os.path.join(PDF_OUTPUT_DIR, "~index.txt"), 'a+') as f:
        try:
          basename_j = os.path.basename(file_j)
        except:
          basename_j = file_j

        # clean up the filename for print-out into text file. Some filenames have weird char's that can't be written
        # into text
        basename_j = ''.join(ch if ord(ch) < 128 else '_' for ch in basename_j)

        f.write(" > " + basename_j + "\n")


  # Now, we have output_pdf which should be a merged pdf. Save it using index i
  # in the name to avoid overwriting files.
  output_pdf.write(os.path.join( PDF_OUTPUT_DIR, output_pdf_file_basename ) )

print("[1_chunk_PDFs.py] Finished.")
