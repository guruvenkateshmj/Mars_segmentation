# Mars Terrain Segmentation

Labelling every pixel of a Curiosity rover photo as **soil, bedrock, sand or big rock**, using DeepLabV3+ and NASA's AI4Mars dataset.

A rover needs to know what it is about to drive on. Sand matters most, because that is where wheels get stuck.

## Results

I trained the same model twice with different random seeds. Each cell shows **run 1 / run 2**.

The test set is 322 expert-labelled photos. AI4Mars provides three versions of these labels, which differ in how many of the 3 experts had to agree on a pixel for it to count.

| Test labels | Soil | Bedrock | Sand | Big rock | Mean IoU | Pixels with a label |
|---|---|---|---|---|---|---|
| min1 (at least 1 expert) | 0.908 / 0.900 | 0.803 / 0.796 | 0.857 / 0.856 | 0.112 / 0.090 | **0.670 / 0.660** | 57.5% |
| min2 (at least 2 experts) | 0.958 / 0.947 | 0.883 / 0.875 | 0.928 / 0.923 | 0.094 / 0.074 | **0.716 / 0.705** | 48.4% |
| min3 (all 3 experts) | 0.980 / 0.969 | 0.938 / 0.940 | 0.961 / 0.953 | 0.284 / 0.266 | **0.791 / 0.782** | 34.6% |
| *Always answer "bedrock" (min3)* | *0* | *0.224* | *0* | *0* | *0.056* | |

On my own validation set, 1,606 photos from the latest part of the mission:

| | Soil | Bedrock | Sand | Big rock | Mean IoU |
|---|---|---|---|---|---|
| Validation | 0.888 / 0.898 | 0.813 / 0.822 | 0.721 / 0.692 | 0.317 / 0.257 | **0.684 / 0.668** |

IoU (Intersection over Union) is the overlap between the model's answer and the label: 1 is perfect, 0 is no overlap. I compute IoU and the confusion matrix directly in NumPy instead of using a metrics library.

## What I found

**1. The score depends heavily on which pixels count.** With no change to the model, mean IoU goes from 0.670 to 0.791 in run 1 and from 0.660 to 0.782 in run 2, only because the labels get stricter. That gap of about 0.12 is much larger than the gap of about 0.01 between the two runs. It holds without big rock too: the average of the other three classes goes from 0.856 to 0.960 in run 1 and from 0.851 to 0.954 in run 2. Reporting only min3 would describe the clearest third of the pixels.

**2. Big rock is the weak class, and it gets mixed up with bedrock.** On validation, both models call about 48% of big rock pixels bedrock. The two are often the same material. What separates them is whether the piece is loose.

**3. A very rare class makes IoU fragile.** On min3, run 1 finds 97.5% of big rock pixels, yet its IoU is only 0.284. Big rock is 0.066% of the labelled pixels, so wrongly marking 0.7% of bedrock is enough to outnumber the correct answers.

**4. Sand is sometimes called soil, which is the risky mistake for a rover.** On validation this happens for 12.9% of sand pixels in run 1 and 10.2% in run 2. On the test set it is 0.6% or less, even with the least strict labels. Validation photos come from a later part of the mission and were labelled by volunteers, not experts. I cannot tell which of the two explains the difference.

![The three validation photos with the most missed big rock pixels](big_rock_mistakes.png)

*The three worst validation photos for big rock in run 1, chosen on purpose. Brown is soil, blue is bedrock, gold is sand, red is big rock. In the first, the model splits one boulder in two. In the third, the slab marked as big rock looks similar to the rocks beside it that are marked as bedrock.*

## Method

| Part | Choice |
|---|---|
| Data | AI4Mars v0.6, Curiosity Navcam: 16,064 labelled photos for training and validation, 322 for testing |
| Model | DeepLabV3+ with a ResNet-50 encoder pretrained on ImageNet |
| Input | Resized from 1024 x 1024 to 512 x 512, gray channel copied 3 times |
| Loss | Cross-entropy with class weights, skipping pixels without a label |
| Class weights | Square root of (largest class share / class share): soil 1.23, bedrock 1.00, sand 2.04, big rock 7.29 |
| Augmentation | Random left-right flip, brightness changed by up to 20% |
| Training | AdamW, learning rate 0.0001, batch size 8, 10 epochs on a T4 GPU |
| Final model | The epoch with the best validation score (the 8th of 10 in both runs) |

**Train/validation split.** Rovers often take several photos of the same place, so a random split could put near-identical photos on both sides. I sorted the photos by time and kept the latest 10% for validation. The terrain also changes over the mission, which should make this a harder test than a random split.

**Class balance in the training photos:** bedrock 52.07%, soil 34.38%, sand 12.57%, big rock 0.98% of labelled pixels. About 44% of all pixels have no label.

**Checks before scoring:** every test label has its photo, and no test photo appears in the training or validation data.

## Limitations

- Two training runs show the results are repeatable, but that is too few for a proper error bar.
- Validation mean IoU still moves between epochs (0.608 to 0.684 from the fourth epoch on), so small differences should not be trusted.
- No test photo is a copy of a training photo, but some may show the same place from a similar angle. I did not measure this.
- All scores are computed at 512 x 512. Shrinking removes detail from small rocks.
- About 91% of the training and validation photos come from one camera (NLB), and the test set has no photos from the right-hand cameras.
- Training labels were made by volunteers, and the line between bedrock and big rock is not always clear.
- Tested only on Curiosity Navcam photos, not on other cameras or rovers.

## How to run

1. Open `mars_terrain_segmentation.ipynb` in Google Colab and choose a T4 GPU.
2. Change `drive_folder` in the second code cell to a folder in your own Google Drive.
3. Run the cells from top to bottom. The first time, the notebook downloads AI4Mars v0.6 (about 16 GB) to that folder.

Training takes about 4 hours per run. A checkpoint is saved to Drive after every epoch, so running the training cell again continues after a disconnect.

## Data

AI4Mars, NASA Jet Propulsion Laboratory: [zenodo.org/records/15995036](https://zenodo.org/records/15995036)
