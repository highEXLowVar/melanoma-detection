# Melanoma detection on HAM10000

I trained a model to classify skin lesions from dermoscopic images. When I checked eight melanomas, it called seven of them benign moles. I had chosen the model by overall accuracy, so getting the common cases right counted for much more than recognising melanoma. Of the 10,015 images in [HAM10000](data/labels.csv), 6,705 show benign moles and 1,113 show melanomas.

I had hoped a second output would flag melanomas that the classifier missed. Both outputs used the same image features, and I made the second set of labels by grouping the diagnoses. On [one of the missed melanomas](examples/ISIC_0032425.jpg), the model gave the mole class a score of 0.801 and the positive group a score of just 0.212.

## Missed melanomas

I drew a random sample within each of four diagnoses and kept all 28 images in the [results](results/predictions.csv). At a threshold of 0.5, the second output flagged just one of the seven melanomas that the classifier missed. Its score was 0.505.

| Diagnosis | Images | Correct lesion type | Flagged by the second output |
|---|---:|---:|---:|
| Melanoma | 8 | 1 | 2 |
| Benign mole | 8 | 8 | 0 |
| Basal cell carcinoma | 8 | 4 | 4 |
| Benign keratosis | 4 | 1 | 0 |

These are 28 distinct lesions, but I sampled them from the whole dataset. Reconstructing the original split puts 20 of the 28 images in the training set. This spot check shows how the model made mistakes. It cannot tell me how often it would miss a melanoma in new patients.

I grouped melanoma (`MEL`), basal cell carcinoma (`BCC`) and the `akiec` category (`AK`) together as positive. The other four classes were negative. Always predicting negative would get 8,061 of the 10,015 images right (80.5%). The score measures how closely an image fits that grouping. It is not a calibrated probability of cancer. This project is for research only and should not be used for diagnosis.

## Reproducing the predictions

Run these commands from the repository root in a fresh Python 3.12 environment. Keras downloads the ImageNet weights on the first run. The 28 original JPEGs and the weights I trained are included.

```bash
python -m pip install -r requirements.txt
python -m melanoma examples/ISIC_0032425.jpg
python -m melanoma.evaluate
python -m unittest discover -s tests -v
```

The first command after installation scores one image. The next writes `runs/replay/predictions.csv` and `runs/replay/summary.json`. Compare them with the [saved predictions](results/predictions.csv) and [counts](results/summary.json). Rows of the confusion matrix are diagnoses and columns are predictions. The order is `NV`, `MEL`, `BKL`, `BCC`, `AK`, `VASC`, `DF`. Each prediction counts once per image.

## Saved model

I resized each RGB image to 299 × 299 pixels and divided the pixel values by 255. InceptionV3 extracts the image features. After global average pooling, a shared layer of 256 units with ReLU and 30% dropout feeds two softmax outputs, one with seven classes and one with two.

All 376 weight tensors in the saved InceptionV3 base matched the ImageNet weights exactly. The [remaining weights](melanoma/heads.npz) come from the original Keras checkpoint. Rebuilding the model this way reproduced both outputs on all 28 images. I could not recover the evaluation records behind the overall accuracy figures I originally reported, so the results here come from rerunning the saved model.

## Training with separate lesions

Several images can show the same lesion. The original code split the images at random within each diagnosis. When I repeated that split, 791 of the 2,003 validation images showed one of 725 lesions that also appeared in training.

The [new split](melanoma/data.py) groups photographs by lesion ID first, then divides the 7,470 lesions into training, validation and test sets by diagnosis. This keeps different views of a lesion together. There is no patient identifier in the labels, so different lesions from one patient could still appear in separate sets.

For a new run, extract the ISIC 2018 Task 3 training images into `data/all_images/` with filenames such as `ISIC_0032425.jpg`.[1] Use a new output directory for each run.

```bash
python -m melanoma.train data/all_images runs/experiment --epochs 20 --fine-tune 5
```

The first phase trains the shared dense layer and both outputs. The optional second phase starts from the best first-phase weights and updates the convolutional layers at a lower learning rate. Omitting `--fine-tune` keeps the base frozen. Both phases use cross-entropy, with half the weight on the binary loss.

I changed the selection rule to favour the model that recognises the most validation melanomas. Ties go to the model that calls fewer other lesions melanoma, then to the one with higher overall classification accuracy. The run saves the split, epoch history and best weights, then scores the test images once. The table above describes the original model. I have only exercised the new training procedure on a small sample.

## Core ML export

The following commands build `Lesions.mlpackage` from the saved model in a separate Python 3.12 environment with the main requirements installed. I checked the export on Linux. Core ML Tools warns that it has not tested this TensorFlow version.

```bash
python -m pip install coremltools==8.3.0
python -m melanoma.coreml
```

The package accepts a 299 × 299 RGB image named `image` and applies the scaling internally. `lesion_type` returns seven scores in the order above. `cancer_risk` returns the negative and positive scores in that order. I checked the input and both output shapes, but have not compared predictions on an iPhone. The earlier app used a different network without the shared dense layer.

## Data and attribution

The 28 unmodified images come from the ISIC 2018 Task 3 training archive.[1] I retained only the image ID, lesion ID and diagnosis from the HAM10000 metadata. The images and labels are available under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).[2]

HAM10000 Dataset: © ViDIR Group, Department of Dermatology, Medical University of Vienna. P. Tschandl, C. Rosendahl and H. Kittler (2018), [The HAM10000 dataset](https://doi.org/10.1038/sdata.2018.161), *Scientific Data* 5, 180161. N. Codella et al., [ISIC 2018 challenge](https://arxiv.org/abs/1902.03368).

## Sources

[1] [ISIC 2018, Task 3. Training images and attribution](https://challenge.isic-archive.com/data/)

[2] [ISIC Archive. HAM10000 collection and licence](https://api.isic-archive.com/api/v2/collections/212/)
