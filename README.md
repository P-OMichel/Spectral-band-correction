# Spectral-Band-Correction

A signal processing repository designed to detect and correct localized transient burst events within specific spectral bands of a time-series. 


## Overview

In time-frequency representations (such as spectrograms), some frequency waves can have unwanted localized transient bursts that appear as high-intensity "blobs" that contaminate specific frequency bands. This method isolates and corrects these local artifacts without distorting the underlying, uncontaminated signal dynamics.

![Segmentation-correction](Image/introduction.png)

### Primary Clinical Use Case: Ketamine Anesthesia
The primary motivation for this project is to assist in monitoring the depth of anesthesia when **ketamine** is administered. 
* **The Challenge:** Ketamine induces distinct, localized bursts of activity in the **Beta** frequency band of electroencephalogram (EEG) recordings. These bursts can skew standard depth-of-anesthesia metrics.
* **The Goal:** This repository provides a "ketamine signature corrector" designed with clinical translation in mind, allowing clinicians and monitoring systems to accurately assess anesthesia levels despite drug-induced spectral artifacts.

*Note: While developed for clinical EEG data, this methodology is generalizable and can be applied to any time-series data contaminated by localized transient spectral events.*

## Synthetic Data Generation

To benchmark and validate the correction algorithm against ground-truth signals, this repository includes a synthetic EEG data generator. Realistic background brain activity is modeled using a mixture of **2D Ornstein-Uhlenbeck processes**, simulating the distinct oscillatory behaviors of key EEG frequency bands:
* **Delta wave** ($\delta$)
* **Alpha wave** ($\alpha$)
* **Beta wave** ($\beta$)

---

### Usage
run:
python 'Figure_segmentation.py' to obtain an example of the segmentation routine to isolate the blobs to correct.

run:
python 'Figure_SEF_before_after.py' to visualize the correction of the PSD and the correction of the spectral Edge frequency (SEF which is an indicator used in general anesthesia)

'full_routine' requires trained model for power spectrum bump segmentation contained in 'PSD-segmentation' repository



