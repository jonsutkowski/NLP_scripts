# import libraries

import torch
import os, glob
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook

# Define directories / parameters
input_audio_dir = "input_audio"

# Community-1 open-source speaker diarization pipeline
try:
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token="dummy_token")
except:
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token=input("Enter Hugging Face Access token:"))

# Rig up pipeline with GPU or CPU
pipeline.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

files = sorted(glob.glob(os.path.join(input_audio_dir, "*.mp3")))
files += (sorted(glob.glob(os.path.join(input_audio_dir, "*.wav"))))
for file in files:
    # apply pretrained pipeline (with optional progress hook)
    with ProgressHook() as hook:
        output = pipeline(file, hook=hook)  # runs locally

    # print the result
    for turn, speaker in output.speaker_diarization:
        print(f"start={turn.start:.1f}s stop={turn.end:.1f}s speaker_{speaker}")
    # start=0.2s stop=1.5s speaker_0
    # start=1.8s stop=3.9s speaker_1
    # start=4.2s stop=5.7s speaker_0
    # ...