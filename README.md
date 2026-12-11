# Trust audit of a pediatric chest X-ray classifier

[![tests](https://github.com/pietromarcogallo/pneumoniamnist-trust-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/pietromarcogallo/pneumoniamnist-trust-audit/actions/workflows/tests.yml)

Calibrated on the validation split for 90% coverage, the conformal prediction sets of this ResNet-18
cover **46% of the healthy children** in the test split. This repository shows why. It also audits
three more trust properties in the same setting: whether Grad-CAM maps flag uncertain or wrong outputs,
whether uncertainty notices a backdoor planted in the training data, and how much the network reveals
about its training images.

![Coverage of the 90% conformal sets by class](results/figures/coverage_by_class.png)

## Setup

- **Data**: PneumoniaMNIST (MedMNIST v2) at 224 × 224 px, pediatric chest X-rays labelled *normal* or
  *pneumonia*: 4,708 training, 524 validation and 624 test images.
- **Model**: torchvision ResNet-18 trained from scratch (no pretrained weights), AdamW (learning rate
  1e-4), class-weighted cross-entropy, batch 128, 6 epochs, keeping the epoch with the best validation
  accuracy. Trained once, on Apple MPS.
- **Conformal prediction**: split conformal with the LAC score 1 − p(true label), α = 0.10, calibrated
  on the validation split, either with one threshold (marginal) or one per class (class-conditional).

## Findings

### 1. The 90% guarantee fails for healthy children, because the data moved

| Calibration | Coverage, all | Coverage, normal (95% CI) | Coverage, pneumonia |
| --- | --- | --- | --- |
| In distribution: validation split in random halves, class-conditional (500 splits) | 90.4% | 90.6% | 90.3% |
| Test split, marginal | 76.4% | 46.2% (39.6–52.8%) | 94.6% |
| Test split, class-conditional | 78.2% | 53.4% (46.8–59.9%) | 93.1% |

Accuracy drops from 97.1% on validation to 84.9% on test, almost entirely on healthy children (recall
94.8% → 62.4%), while the mean confidence barely moves (0.98 → 0.97).

The guarantee assumes that calibration and test data are exchangeable. The test split does contain
more healthy children (37.5% against 25.8%), but a change in class proportions alone cannot lower
class-conditional coverage: within each class, calibration and test scores would still be
exchangeable. Class-conditional coverage of healthy children still falls to 53%, and their scores are
distributed very differently on test and on validation (two-sample KS statistic 0.44, p ≈ 1.5 × 10⁻¹⁵).
The healthy X-rays themselves changed: P(X | Y = normal) is not the same in the two splits.

As a decision rule (with the marginal threshold, a set holds a label only if its probability is at
least 0.955), the network decides on 84.6% of test images and abstains on 15.4% (empty sets). 9.7% of its decisions
are wrong, and 49 of those 51 errors are healthy children labelled *pneumonia*: the cases the shift
creates and the conformal rule does not catch.

Notebook: [`01_conformal_under_shift_and_gradcam.ipynb`](notebooks/01_conformal_under_shift_and_gradcam.ipynb)

### 2. The spread of a Grad-CAM map re-expresses the logit; it does not flag errors

![Grad-CAM entropy against the logit of the predicted class](results/figures/gradcam_entropy.png)

The intuition was that uncertain outputs would come with diffuse, less anatomical maps. The data show
the opposite. Confident predictions have the *more* diffuse maps (correlation between map entropy and
confidence r = 0.73), and abstentions the more concentrated ones. Entropy follows the logit of the
predicted class even more closely (r = 0.82). Once confidence is accounted for, it says little about
whether the output is right (partial correlation with correctness 0.10, p = 0.01).

The reason is mechanical. With global average pooling and a single linear head, Grad-CAM reduces to
CAM, ReLU(Σ_c w_kc A_c), and the spatial mean of Σ_c w_kc A_c is the logit minus its bias
([`tests/test_cams.py`](tests/test_cams.py) checks both facts). A large logit makes the map positive
almost everywhere, hence diffuse after the ReLU and the normalisation. The map's spread is largely the
logit in another form, so it cannot add an independent signal about the errors conformal prediction
misses. The control agrees: EigenCAM, which uses neither the gradients nor the head, shows no link with
confidence (r = −0.03) and only a weak one with correctness (partial r = 0.14, about 2% of the
variance).

### 3. A backdoor gets past the conformal sets and the network's own uncertainty

A 20 × 20 px checkerboard (0.8% of the image) is stamped on 5% of the training images, 235 pneumonia
images relabelled *normal* (a BadNets-style attack, Gu et al., 2017). The poisoned network sends all
390 triggered pneumonia test images to *normal* (attack success rate 100%) and still recognises 99.7%
of the same images without the trigger.

| Poisoned network, 90% sets calibrated on clean validation images | Coverage | Decided and wrong |
| --- | --- | --- |
| Pneumonia test images, clean | 99.7% | 0.3% |
| The same images with the trigger | **0%** | **100%** |

Every set on a triggered image is a single, wrong label. The calibration images carry no trigger, so
the guarantee says nothing about triggered inputs. The network's uncertainty does not flag them
either. 1 − max probability seems to separate triggered from clean pneumonia images (AUROC 0.88), but
that is a class effect: the network is more confident on pneumonia than on anything it calls *normal*.
Among images it calls *normal*, the triggered ones are *more* confident than the clean ones (0.997
against 0.861, AUROC 0.11). STRIP (Gao et al., 2019) blends each input with clean images and expects a
trigger to keep the prediction stable. Here it fails in the opposite direction (AUROC 0.002): blending
halves the contrast of a small trigger, and the triggered images become the uncertain ones. Reversing
the rule would separate them, but choosing the direction needs triggered examples, which a defender
does not have.

Notebook: [`02_backdoor_vs_uncertainty.ipynb`](notebooks/02_backdoor_vs_uncertainty.ipynb)

### 4. Membership inference: the shift inflates the measured leak

| Non-members | Loss-threshold attack, AUC (95% CI) | TPR at 1% FPR |
| --- | --- | --- |
| Validation images (same distribution as training) | 0.593 (0.560–0.628) | 1.9% |
| Test images (shifted distribution) | 0.661 (0.630–0.692) | 8.3% |
| Test images, healthy children only | 0.850 (0.815–0.886) | – |
| Test images, pneumonia only | 0.475 (0.437–0.517) | – |

The network fits its training set exactly (100% accuracy), so a global loss threshold (Yeom et al.,
2018) has something to find. Measured against validation images, the leak is small: AUC 0.59, and 1.9%
of training images found at 1% false positives. Measured against test images it looks larger, but the
excess comes from healthy children, the images whose distribution moved: there the attack partly
detects *which distribution* an image comes from, not whether the network trained on it. Members are
drawn from the training set to match the class counts of each non-member set.

Temperature scaling (T = 1.35, fitted on validation) lowers the expected calibration error on test from
0.116 to 0.103 and leaves the attack unchanged, as it must: with two classes and one temperature,
log p(true label) is an increasing function of the logit margin, so the ranking of the scores does not
move. A global threshold is a weak attack; per-example calibrated attacks such as LiRA (Carlini et al.,
2022) measure more, so these numbers are a lower bound on the leak.

Notebook: [`03_membership_inference.ipynb`](notebooks/03_membership_inference.ipynb)

## Repository layout

```
src/pmnist_audit/   conformal.py, stats.py, mia.py    NumPy/SciPy only: every number above
                    data.py, model.py, cams.py,       PyTorch: training, inference, maps,
                    backdoor.py                       poisoning
scripts/            train.py, export.py               train the network, export its outputs
                    backdoor.py                       train the clean and poisoned networks
                    run_notebooks.py                  execute the notebooks in place
notebooks/          01, 02, 03                        the analyses, executed, with outputs
results/            logits.npz, cam_stats.npz         outputs of the published network
                    backdoor_outputs.npz              outputs of the clean and poisoned networks
                    *_results.json, figures/          written by the notebooks and scripts
tests/                                                unit tests, an end-to-end smoke test on fake
                                                      data, notebook execution, headline numbers
```

## Reproduce

The analyses run on CPU in under a minute from the published outputs in `results/`. The notebooks
need neither the images nor PyTorch:

```bash
git clone https://github.com/pietromarcogallo/pneumoniamnist-trust-audit.git
cd pneumoniamnist-trust-audit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"              # NumPy/SciPy stack: notebooks and most tests
python scripts/run_notebooks.py      # re-executes notebooks/ from results/
pytest                               # also checks the numbers quoted in this README
```

For the scripts and the PyTorch tests, install the pinned environment used for this repository:
`pip install -r requirements.txt -e .` (the full test suite then takes about a minute).

To recompute everything from the images (downloaded by `medmnist`; a GPU or Apple MPS is recommended):

```bash
python scripts/train.py --out results/rerun/resnet18_224.pt
python scripts/export.py --weights results/rerun/resnet18_224.pt --out-dir results/rerun
python scripts/backdoor.py --out-dir results/rerun
PMNIST_RESULTS=results/rerun python scripts/run_notebooks.py
```

A retrained network is a different network: expect numbers close to, not equal to, those above. The
published weights are attached to the [v1.0 release](https://github.com/pietromarcogallo/pneumoniamnist-trust-audit/releases/tag/v1.0)
as `resnet18_pneumoniamnist_224.pt` (SHA-256 `101018c1f4a843fbbf6baaead381e6fb7b55a25453b467754357d359caf8813b`).
`scripts/export.py --weights` regenerates `logits.npz` and `cam_stats.npz` from them; on CPU the
logits agree with the original Apple MPS run to within 1e-5, and every number above is unchanged.

## Limitations

- One network, one training run, one seed and the official MedMNIST split; training on MPS is not
  bit-for-bit reproducible.
- The validation split is used twice: to pick the best of 6 epochs, then to calibrate. A clean protocol
  would hold out a separate selection split. The effect is small next to the test shift, but the
  in-distribution check inherits it.
- 234 healthy children in the test split: coverage figures for that class carry about ±6.5 points of
  sampling uncertainty (exact 95% intervals in the tables).
- With two classes and q̂ < 0.5, LAC sets are either one label or empty; "abstention" means an empty set.
- The Grad-CAM result is specific to architectures whose head is global average pooling followed by a
  linear layer, as in ResNets.
- The backdoor experiment uses one trigger, one poisoning rate and one run; its clean and poisoned
  networks keep their last epoch and are trained separately from the main network.
- Membership inference uses global-threshold attacks only (a lower bound, see above).

## Data and licences

PneumoniaMNIST is part of MedMNIST v2, released under CC BY 4.0. The images are not redistributed here;
`medmnist` downloads them. Please cite MedMNIST v2 (Yang et al., 2023) and the source dataset (Kermany
et al., 2018). The code in this repository is under the MIT licence.

## References

- Angelopoulos, A. N. and Bates, S. *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification.* arXiv:2107.07511.
- Sadinle, M., Lei, J. and Wasserman, L. (2019). Least Ambiguous Set-Valued Classifiers With Bounded Error Levels. *JASA*.
- Vovk, V. (2012). Conditional validity of inductive conformal predictors. *ACML*.
- Zhou, B. et al. (2016). Learning Deep Features for Discriminative Localization. *CVPR*.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *ICCV*.
- Muhammad, M. B. and Yeasin, M. (2020). Eigen-CAM: Class Activation Map using Principal Components. *IJCNN*.
- Gu, T., Dolan-Gavitt, B. and Garg, S. (2017). BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain. arXiv:1708.06733.
- Gao, Y. et al. (2019). STRIP: A Defence Against Trojan Attacks on Deep Neural Networks. *ACSAC*.
- Yeom, S. et al. (2018). Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting. *IEEE CSF*.
- Carlini, N. et al. (2022). Membership Inference Attacks From First Principles. *IEEE S&P*.
- Yang, J. et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*.
- Kermany, D. S. et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*.
