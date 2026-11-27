# Shortcut Learning on Coloured MNIST

**When does a neural network learn the right thing for the wrong reason, and can we stop it?**

We inject a controllable *shortcut* (a colour per digit) into MNIST, measure how much two architectures rely on it, test three mitigation methods, and look inside the models with three explainability methods. PyTorch, 39 trainings, 3 seeds each, fully reproducible with one command.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

Group project for *Algorithms of Artificial Intelligence 2* at Technische Hochschule Ingolstadt (winter 2026/27).

---

## Key result

<img src="results/figures/shortcut_strength.png" width="640" alt="CNN accuracy on aligned and conflicting test images as the shortcut gets stronger">

On the usual test set the model looks perfect (**99.9 %**). When the colour points to the wrong digit, accuracy falls to **58.0 %**, a gap of **42 percentage points** that the usual test set never shows.

| | Aligned (usual test) | Conflicting (colour lies) | Gap |
|---|---|---|---|
| Baseline CNN, p = 0.99 | 99.9 % | 58.0 % | 41.9 pp |
| + augmentation | 98.3 % | **98.3 %** | 0.0 pp |
| + rebalancing | 99.2 % | **98.3 %** | 1.0 pp |
| + reweighting | 99.4 % | 80.8 % | 18.6 pp |

Means over 3 seeds; full tables with standard deviations in [`results/summary.md`](results/summary.md).

---

## The idea

**Shortcut learning** happens when a model solves its training task with an easy feature that is correlated with the label but is not the reason for it (the "Clever Hans" effect). Known cases: wolves recognised by snow in the background, pneumonia detected from hospital-specific markers on X-rays. The model scores well on a normal test set, because that test set has the same shortcut, and fails in the real world.

We make this measurable:

1. **The shortcut:** every digit class gets its own colour (0 red, 1 green, ...). In training, a share *p* of the images gets its class colour, the rest a random one, so the colour matches the digit in 55 %, 91 % or 99.1 % of the training images (p = 0.5, 0.9, 0.99).
2. **Four test sets** built from the *same* 10,000 test digits, so any change in accuracy comes from the colour alone:

| Test set | Colour | What it measures |
|---|---|---|
| aligned | the digit's own colour | the usual test, which hides the shortcut |
| clean | none (white) | can the model read digits without colour? |
| random | random | does it cope when colour is noise? |
| conflicting | the colour of digit *y* + 1 | digit or colour: which does it follow? |

3. **Two metrics:** the **gap** (aligned − conflicting accuracy) and the **shortcut rate** (how often the model predicts exactly the digit the colour points to).

---

## Results

### 1. The shortcut is learned, more strongly by the MLP

<img src="results/figures/architectures.png" width="720" alt="Test accuracy of the MLP and the CNN trained on clean or biased data">

Two networks of the same size (MLP 103,982 vs SmallCNN 106,154 parameters), trained identically. Trained on clean data, neither has a gap. Trained on biased data (p = 0.9), both score 99 %+ on aligned images, but the **MLP's gap is 17.4 pp versus 6.4 pp for the CNN**. Our interpretation: the CNN's shared local filters favour shape; the MLP treats each colour channel as a separate input.

### 2. Data mitigations remove it; loss reweighting reduces it

<img src="results/figures/mitigations.png" width="720" alt="Accuracy of the four mitigation settings at p = 0.9 and p = 0.99">

- **Augmentation:** a new random colour every time a digit is used, so colour carries no information.
- **Rebalancing:** add wrong-colour copies until colour matches the digit only 50 % of the time.
- **Reweighting:** images where the colour lies count 10× in the loss. At p = 0.99 only ~540 such images exist, and a weight of 10 no longer balances the two groups (it would need ~110), so it only partly works.

### 3. Explaining individual predictions

<p>
<img src="results/xai/baseline_gradcam.png" width="420" alt="Grad-CAM of the baseline model, which predicts 6 for an orange 5">
<img src="results/xai/rebalancing_gradcam.png" width="420" alt="Grad-CAM of the rebalanced model, which predicts 5 for an orange 5">
</p>

A **5 painted orange** (the colour of 6). Left: the baseline predicts **6** and its Grad-CAM spreads over the whole stroke. Right: the rebalanced model predicts **5** and focuses on local parts of the shape. Grad-CAM, Integrated Gradients and LIME are all implemented; since the colour sits on the strokes themselves, the counterfactual test sets remain the strongest evidence.

---

## My contribution (Pedro Manchón Campoy)

I was responsible for the **models, training and evaluation**, the code every experiment runs through:

- **`src/models.py`:** the MLP and SmallCNN, matched in size, built from the shape of a real batch so the same code handles grey and colour images.
- **`src/train.py`:** one shared training loop with a pluggable loss function (`loss_fn`), automatic CPU/GPU handling and seeding, so baseline and mitigation runs differ only in what is compared. The reweighting method plugs into it unchanged.
- **`src/evaluate.py`:** accuracy, shortcut rate, gap and confusion matrices on all four test sets.
- **`src/run_architectures.py`:** the MLP-vs-CNN experiment (12 trainings).
- **`src/report.py`:** turns the result CSVs into the summary tables and all result figures (mean ± std over seeds, colour-blind-safe palette).
- **`src/fake_loaders.py`:** interface-compatible fake data, so training and evaluation could be built and tested before the real data pipeline existed.
- Ran the full experiment grid (39 trainings) and presented the models, training and experiments part.

## Team

| Member | Main contribution |
|---|---|
| Pablo Carmona Martinez | data pipeline and shortcut injection, data-side mitigations, experiment grid, `run_all` |
| Pedro Manchón Campoy | models, training loop, evaluation, architecture experiment, results tables and figures |
| Mohamed Amine Fattoumi | sample reweighting, Grad-CAM, Integrated Gradients, interactive demo |
| Barbara Fischer | LIME explanations, written report |
| Hamnah Fahad, Meenakshi Jaiswal | written report and presentation |

---

## Run it

```bash
pip install -r requirements.txt
python -m src.run_all            # everything: data checks, 39 trainings, tables, figures, XAI
python -m src.run_all --quick    # 2-minute check that the code runs (small data, 1 epoch)
```

Run commands from the repository root. MNIST downloads automatically. The full run takes about an hour on a CPU, much less on a GPU.

Step by step:

```bash
python -m src.data_checks        # check the data, save example images
python -m src.run_experiments    # mitigation grid -> results/results.csv
python -m src.run_architectures  # MLP vs CNN -> results/architectures.csv
python -m src.report             # tables (results/summary.md) and figures
python -m src.run_xai            # Grad-CAM, IG, LIME (needs the 4 checkpoints the full run_experiments saves)
```

**Interactive demo:** a small Streamlit app compares the trained models on the same digit in grey, matching and conflicting colours. See [`demo/README.md`](demo/README.md).

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

## Repository structure

```
src/
  shortcuts.py, data.py         colouring rules, the six datasets and their loaders
  data_checks.py                sanity checks and example images
  models.py                     MLP and SmallCNN
  train.py                      shared training loop with pluggable loss
  evaluate.py                   accuracy, shortcut rate, gap, confusion matrix
  mitigations.py                reweighting loss
  data_mitigations.py           augmentation and rebalancing
  run_experiments.py            mitigation grid (27 trainings)
  run_architectures.py          MLP vs CNN (12 trainings)
  report.py                     summary tables and figures
  xai.py, lime_xai.py, run_xai.py   Grad-CAM, Integrated Gradients, LIME
  run_all.py                    the whole pipeline in one command
  compare_*.py, run_reweighting_mnist.py, LIME.ipynb, fake_loaders.py   earlier prototypes
results/                        CSVs, summary.md, figures/, xai/
checkpoints/                    three p = 0.99 models used by the demo (run_experiments saves all four)
demo/                           Streamlit app
report/                         written report (Report.pdf, Quarto source)
```

## Reproducibility

- Every random choice is seeded (weights, colours, shuffling); seeds are stored in the CSVs.
- The data are downloaded and coloured by code; there is no manual step.
- Every table and figure is generated from the CSVs by `report.py`.
- The full grid was run independently on two machines: the averages agree within 1 percentage point on every metric.

## Limitations

- One dataset and one synthetic shortcut; real shortcuts are subtler and usually unknown.
- All three mitigations need to know the shortcut; reweighting needs a shortcut label for every image.
- Rebalancing also enlarges the training set (~110–119k images), so part of its advantage may come from more training steps.
- Small models, 5 epochs, 3 seeds.

## References

- Geirhos et al. (2020). [Shortcut learning in deep neural networks](https://arxiv.org/abs/2004.07780). *Nature Machine Intelligence*.
- Selvaraju et al. (2017). [Grad-CAM: Visual explanations from deep networks via gradient-based localization](https://arxiv.org/abs/1610.02391). *ICCV*.
- Sundararajan, Taly, Yan (2017). [Axiomatic attribution for deep networks](https://arxiv.org/abs/1703.01365). *ICML*.
- Ribeiro, Singh, Guestrin (2016). ["Why should I trust you?": Explaining the predictions of any classifier](https://arxiv.org/abs/1602.04938). *KDD*.
- Liu et al. (2021). [Just Train Twice: Improving group robustness without training group information](https://arxiv.org/abs/2107.09044). *ICML*.

## License

[MIT](LICENSE) © 2026 the project team.
