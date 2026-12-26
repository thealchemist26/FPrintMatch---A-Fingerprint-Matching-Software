# FPrintMatch v1.1: A Fingerprint Matching Software

> **For teaching and research only.** This software has been tested on synthetic ridge patterns, not on real fingerprints. Do not use it to identify people or for casework.

### What's new in v1.1

- **New matching method.** v1.0 gave unrelated synthetic prints scores of 51–53%, about the same as one print compared with a shifted copy of itself (53%). v1.1 lines up the ridge patterns and compares them directly.
- The sample can be shifted, or rotated by up to 20 degrees.
- The notebook has one cell instead of three near-identical copies.
- Added `requirements.txt` and tests.

Scores from v1.0 and v1.1 cannot be compared with each other.

### Version history

| Version | File | Changes |
| --- | --- | --- |
| v1.1 | `Fingerprint_Matching.ipynb` | Changes listed above |
| v1.0 | [`older_versions/Fingerprint_Matching_v1.0.ipynb`](older_versions/Fingerprint_Matching_v1.0.ipynb) | First version |

### Getting started

```bash
pip install -r requirements.txt
jupyter notebook Fingerprint_Matching.ipynb
```


This is a comprehensive implementation of a fingerprint matching system built as an interactive Jupyter notebook application. 
### System Architecture

The system follows a modular design pattern with distinct stages for image processing, feature extraction, and matching. Here's the high-level architecture:

```mermaid
flowchart TD
    subgraph Input["Input Stage"]
        direction TB
        Upload["Image Upload Widgets"]
        RefImg["Reference Image"]
        SampImg["Sample Image"]
        
        Upload --> RefImg
        Upload --> SampImg
    end
    
    subgraph Process["Processing Pipeline"]
        direction TB
        PreProc["Preprocessing
        • Grayscale conversion
        • Histogram equalization"]
        
        Ridge["Ridge Extraction
        • Band-pass filter
        • Even contrast"]
    end
    
    subgraph Output["Output & Analysis"]
        direction TB
        Visual["Visualization
        • Processed images
        • Ridge patterns"]
        
        Match["Matching
        • Rotation and position search
        • Correlation
        • Similarity scoring"]
    end
    
    RefImg --> PreProc
    SampImg --> PreProc
    PreProc --> Ridge
    Ridge --> Visual
    Ridge --> Match
    
    classDef input fill:#93c47d,stroke:#333,color:#000
    classDef process fill:#6fa8dc,stroke:#333,color:#000
    classDef output fill:#e06666,stroke:#333,color:#000
    
    class Upload,RefImg,SampImg input
    class PreProc,Ridge process
    class Visual,Match output
```

The diagram above illustrates the system's workflow, where:

- Green components represent input handling
- Blue components show the core processing pipeline
- Red components indicate output generation and analysis

Each arrow represents data flow between components, with the processing pipeline feeding both visualization and matching stages.

### How it works

1. **Preprocessing.** Each image is converted to greyscale and its histogram is equalized. For matching, both are reduced by the same factor so that the longest side is at most 400 pixels.
2. **Ridge extraction.** A band-pass filter keeps the ridge pattern and evens out the contrast.
3. **Matching.** The centre of the sample is rotated in steps of 2 degrees, up to 20 degrees each way. At each angle it is compared with every position on the reference.
4. **Score.** The best correlation is reported from 0 to 100. It measures how alike the aligned patterns are. It is not a probability that the prints come from the same finger.

On synthetic, noisy patterns, matching pairs scored 83 to 87 and different pairs 14 to 21. Real prints will behave differently.

### Usage Instructions

1. Upload the reference and sample images with the two upload buttons.
2. Click **Process Images** and check the processed images and ridge patterns.
3. Click **Match Fingerprints** to see the similarity score and the rotation that was applied.

### Known limitations

- Both images must be at the same scale (dots per inch).
- The centre of the sample must show an area that is also in the reference.
- Smudged, stretched or partial prints have not been tested.

### Screenshots from v1.0

These show the earlier version, including steps that v1.1 no longer uses.

![image](https://github.com/user-attachments/assets/54b723ab-1f88-4138-90d4-23c3e0ab58d4)

![image](https://github.com/user-attachments/assets/2292481a-04cd-42f7-8de5-ffee11326dc6)

![image](https://github.com/user-attachments/assets/a5694e1a-7ef5-4315-b48c-4eece25486e0)
