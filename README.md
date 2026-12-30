# Motion Anomaly Detection with Growing Neural Gas and a Markov Jump Particle Filter

A MATLAB project that learns normal two-dimensional motion from trajectory measurements and identifies departures during testing. The problem is illustrated by a simulated follower moving toward an attractor. A follower can change how it moves through familiar regions while still producing small position corrections. The detector therefore examines both continuous motion and transitions between learned motion patterns.

[Experimental results](#experimental-results) · [Getting started](#getting-started)

## Methodology

### From position measurements to motion features

The **Null Force Filter (NFF)** uses an Unmotivated Kalman Filter (UMKF) to predict position under a static motion model. Its innovation is the difference between the observed and predicted positions. The four-dimensional generalized state combines that residual with the filtered position.

```math
\mathbf{g}_k = [\hat{x}_{k\mid k},\, \hat{y}_{k\mid k},\, e_{x,k},\, e_{y,k}]^{\mathsf{T}},
\qquad \mathbf{e}_k = \mathbf{z}_k - \hat{\mathbf{p}}_{k\mid k-1}.
```

Here $`\mathbf{z}_k`$ is the measured position and $`\hat{\mathbf{p}}_{k\mid k-1}`$ is the predicted position. The innovation retains information about motion that the static model leaves unexplained. The original experiments used process covariance $`Q=0.2^2 I_4`$ and measurement covariance $`R=0.1 I_2`$ in this stage.

### Learning a switching motion model

**Growing Neural Gas (GNG)** clusters standardized generalized states from normal training trajectories. The follower and attractor are trained separately. Each cluster becomes a discrete state in a **Generalized Dynamic Bayesian Network (GDBN)**, with a mean and covariance for the continuous generalized state. A transition matrix estimated within individual trajectories describes how the discrete states follow one another. Residence-time statistics help model how long a state persists.

### Inference and anomaly scoring

A **Markov Jump Particle Filter (MJPF)** uses the follower GDBN to track 20 discrete state hypotheses. Each particle carries a Kalman filter whose dynamics depend on the learned state. The observed generalized state updates the continuous estimate and weights the discrete hypotheses before resampling. The resulting scores describe positional correction, mismatch with the observation or learned state, and mismatch with learned transition behavior.

## System architecture

```mermaid
flowchart TB
    subgraph LEARN["Offline learning"]
        A["Normal training positions"] --> B["UMKF generalized states"]
        B --> C["GNG clustering and GDBN estimation"]
        C --> D["Follower and attractor vocabularies"]
    end
    subgraph SCORE["Follower inference and scoring"]
        E["Testing positions"] --> F["UMKF generalized states"]
        F --> G["Testing scores from the MJPF"]
        H["Training scores from the MJPF"] --> I["Training-calibrated thresholds"]
        G --> J["Threshold exceedances"]
        I --> J
    end
    B -->|Follower training states| H
    D -->|Follower model| H
    D -->|Follower model| G
```

## Dataset

The project uses two simulated trajectory datasets representing follower–attractor motion. The training split contains 60 normal follower trajectories and one attractor trajectory. The test split contains 20 follower trajectories, including deviations from the training patterns, and one attractor trajectory. Each follower trajectory occupies one column in each position matrix. Trailing zero pairs mark the end of variable-length trajectories. [Training data](data/Training_Data.mat) · [Testing data](data/Testing_Data.mat)

| Training split | Testing split |
| :---: | :---: |
| ![Position samples from 60 normal follower trajectories and the training attractor](figures/01_Dataset_Training.png) | ![Position samples from 20 test follower trajectories and the testing attractor](figures/02_Dataset_Testing.png) |

*Follower positions are shown in blue and attractor positions in red.*

## Experimental results

### Selecting the vocabularies

The original parameter study compared candidate vocabulary sizes over five seeded runs per configuration. It measured within-cluster innovation variance using the mean trace of the innovation covariance and measured transition predictability using mean normalized transition entropy. Of the tested sizes in the saved studies, the **25-state follower model** had the lowest transition entropy (0.14135) with mean innovation variance of 0.01992. The **35-state attractor model** had the lowest mean innovation variance (0.04199) with transition entropy of 0.19654. [Follower study](figures/08_GNG_Follower_ParameterStudy.png) · [Attractor study](figures/12_GNG_Attractor_ParameterStudy.png)

![Follower vocabulary projected onto the position plane, colored by cluster](figures/06_GNG_Follower_Vocabulary.png)

*The learned follower vocabulary. Colours indicate cluster assignments, crosses mark cluster mean positions, and arrows show mean innovation vectors.*

### Detecting departures on follower test trajectory 10

For each MJPF score, the original study pooled the samples after initialization across all 60 normal follower training trajectories. The threshold was the pooled sample mean plus three sample standard deviations, $`\tau = \mu_{\mathrm{train}} + 3\sigma_{\mathrm{train}}`$.

| Score | What it measures | Threshold | Test samples above threshold |
| --- | --- | ---: | --- |
| Mean error | Mean absolute positional correction from prediction to update, averaged across both coordinates and all particles | 0.9243 | None |
| CLA | Minimum particle Bhattacharyya distance between the predicted state and the observation distribution | 4.5699 | 87–96 |
| CLB | Minimum particle Bhattacharyya distance between the predicted state and the Gaussian of the preceding discrete state | 1.5562 | 27–40 |
| KLDA | Sum of symmetric KL divergences between learned transition rows and the observation-derived distribution over states, weighted by particle occupancy | 21.9556 | 1–3 and 15–42 |

Sample indices start at the first point after initialization. The position correction stayed below its threshold throughout this run. KLDA signalled early and mid-trajectory departures in transition behavior, CLB signalled a sustained mismatch with the learned state model around the middle, and CLA signalled a late prediction–observation mismatch. The same trajectory thus illustrates how small positional corrections can coexist with departures from learned motion patterns.

![Follower test trajectory 10 overlaid on training positions, with four MJPF score traces](figures/13_MJPF_Anomaly_Measures_Traj10.png)

*Follower test trajectory 10 (blue) against normal follower training positions (red). The lower panels show the saved MJPF scores.* [Threshold plot](figures/15_MJPF_Final_Threshold_Comparison_Traj10.png) · [Training example](figures/16_MJPF_Training_Threshold_Comparison_Traj10.png)

## Repository structure

```text
├── data/                 Supplied training and testing trajectories
├── src/
│   ├── 1_UMKF/           Generalized-state extraction and noise study
│   ├── 2_GNG/            Clustering, vocabulary estimation and parameter study
│   ├── 3_MJPF/           Particle filtering and anomaly scoring
│   └── visualization/   Report figures and summaries
├── results/              Saved outputs from the original experiments
├── figures/              Archived figures
├── third_party/ekfukf/    Bundled Kalman filtering toolbox
├── projectPaths.m        Project paths
└── run_pipeline.m        Reproduction entry point
```

## Getting started

Use **MATLAB R2020a or later** for graphics export. Figures mode uses base MATLAB. Full mode also uses **Statistics and Machine Learning Toolbox** for distances and sampling and **Communications Toolbox** for adding noise to attractor measurements. [MATLAB `exportgraphics` documentation](https://www.mathworks.com/help/matlab/ref/exportgraphics.html)

```bash
git clone https://github.com/Lophiso/motion-anomaly-detection-gng-mjpf.git
cd motion-anomaly-detection-gng-mjpf
```

Set the MATLAB current folder to the cloned `motion-anomaly-detection-gng-mjpf` directory.

```matlab
run_pipeline('figures')  % Default mode reads saved results
run_pipeline('full')     % Refit the models and run inference
```

- **Figures mode** (`run_pipeline()` or `run_pipeline('figures')`) reads `data/` and `results/`, prints the numerical summaries, and writes 16 PNGs to `generated/figures/`.
- **Full mode** recomputes the UMKF outputs, fits both vocabularies, and runs follower MJPF on the 60 training trajectories and on trajectory 10 from each split. It writes results and figures to a new run directory under `generated/full/`. The report reuses the saved GNG parameter studies.

Use the entry point to keep generated files in the Git-ignored `generated/` directory. Standalone stage scripts use their original output locations.

**Verification status.** The figures and MAT files are from the original course experiments. The thresholds and exceedance ranges above were checked directly against those MAT files. The reorganized entry point was reviewed statically. An end-to-end MATLAB run remains unverified in the release review.

## Limitations

The study modeled the follower and attractor separately. A joint interaction model and a comparison with self-organizing maps were outside the project’s scope. The report presents follower test trajectory 10 as a representative example for detailed analysis.

Normal motion can also produce isolated threshold crossings. The report illustrates this with an early KLDA crossing on normal training trajectory 10 and emphasizes the timing and persistence of anomaly signals when interpreting crossings.

## Acknowledgments and references

Developed for the *Cognitive Telecommunication Systems* course. The project code is provided under GPL-2.0-or-later. See the [project license](LICENSE).

- **EKF/UKF Toolbox v1.3** by Simo Särkkä, Jouni Hartikainen, and Arno Solin. The bundled `kf_update.m` was extended to expose the UMKF innovation. [Bundled license](third_party/ekfukf/License.txt) · [Upstream toolbox](https://github.com/EEA-sensors/ekfukf)
- **Growing Neural Gas implementation.** `GrowingNeuralGasNetwork.m` and `PlotResults.m` adapt the MATLAB implementation by Mostapha Kalami Heris (Yarpiz). [Neural Gas and Growing Neural Gas Networks](https://www.mathworks.com/matlabcentral/fileexchange/52866-neural-gas-and-growing-neural-gas-networks)
- **Distance and divergence helpers.** The Bhattacharyya distance helper credits Yi Cao and the Mahalanobis distance helper credits Kardi Teknomo. The release includes an independent implementation of the discrete KL divergence. [Yi Cao’s implementation](https://www.mathworks.com/matlabcentral/fileexchange/18662-bhattacharyya-distance-measure-for-pattern-recognition) · [`KLDiv.m`](src/3_MJPF/MJPF_functions/KLDiv.m)

1. R. E. Kalman. “A New Approach to Linear Filtering and Prediction Problems.” *Journal of Basic Engineering*, 82(1), 35–45, 1960. [DOI](https://doi.org/10.1115/1.3662552)
2. B. Fritzke. “A Growing Neural Gas Network Learns Topologies.” *Advances in Neural Information Processing Systems 7* (NIPS 1994). [Proceedings](https://proceedings.neurips.cc/paper_files/paper/1994/hash/d56b9fc4b0f1be8871f5e1c40c0067e7-Abstract.html)
3. D. Campo et al. “Incremental Learning of Environment Interactive Structures from Trajectories of Individuals.” *IEEE FUSION*, 589–596, 2016. [Author preprint](https://arxiv.org/abs/1909.03980)
4. M. Baydoun et al. “Learning Switching Models for Abnormality Detection for Autonomous Driving.” *IEEE FUSION*, 2606–2613, 2018. [DOI](https://doi.org/10.23919/ICIF.2018.8455592)
5. H. Iqbal et al. “Clustering Optimization for Abnormality Detection in Semi-Autonomous Systems.” *ACM MULEA*, 33–41, 2019. [DOI](https://doi.org/10.1145/3347450.3357657)
6. H. Zaal et al. “Incremental Learning of Abnormalities in Autonomous Systems.” *IEEE AVSS*, 1–8, 2019. [DOI](https://doi.org/10.1109/AVSS.2019.8909827)
