# Quantum Machine Learning

Independent implementations of quantum machine learning (QML), starting with quantum data encoding and progressing towards variational classifiers, trainability, quantum information geometry and optimization. The main objective of this work is to understand how quantum models represent classical data, how their parameters can be trained, and what limitations arise when comparing them with classical machine learning models.

As an undergraduate student in Computer Engineering at Pulchowk Campus, Institute of Engineering (IOE), Nepal, my fifth-semester coursework introduced the foundations of quantum computing. These implementations were individual explorations motivated by personal interest, rather than coursework submissions. I primarily studied from Thomas Wong's *Introduction to Classical and Quantum Computing*, Michael A. Nielsen and Isaac L. Chuang's *Quantum Computation and Quantum Information*, other reference books, and IBM Quantum Learning courses.

## Development timeline

| Period | Work |
| --- | --- |
| Sixth semester (2026) | Data encoding, quantum feature maps, fidelity and quantum SVM |
| Approximately September–October 2026 | Variational quantum circuits, expressivity, gradient variance, QFIM, QNG, kernel alignment, readout mitigation and benchmarking |
| November 2026 | Organization of the implementations into separate notebooks and documentation |
| December 2026 (ongoing) | Quantum metric singularities, noise amplification and geometry-based optimization |

Dates are approximate.

## Repository contents

| Notebook | Main implementation |
| --- | --- |
| [01 — Introduction to QML](01_Introduction_to_QML.ipynb) | Basis, amplitude and angle encoding; ZZ interactions; state fidelity and quantum Gram matrices |
| [02 — Quantum SVM](02_Quantum_SVM.ipynb) | Precomputed quantum kernels, SVM decision function and comparison with the RBF kernel |
| [03 — Variational Quantum Circuits](03_Variational_Quantum_Circuits.ipynb) | Finite differences, parameter shift, shot-based training, architecture comparison and XOR classification |
| [04 — QML Trainability](04_QML_Trainability.ipynb) | Gradient variance as system size increases; local versus global observables |
| [05 — Quantum Optimization](05_Quantum_Optimization.ipynb) | QFIM, regularized QNG, GD comparisons, quantum SVM and kernel alignment |
| [06 — Practical QML](06_Practical_QML.ipynb) | Simulated readout errors and mitigation, classical baselines, validation-based model selection and an optional hardware execution workflow |
| [07 — Quantum Metric Collapse](07_Metric_Collapse.ipynb) | Quantum geometric tensor, metric singularities, noise amplification, regularized QNG and quantum-state distances |

## 1. Data encoding and quantum kernels

I explored how classical features can be represented as quantum states and implemented a feature map using rotation and entangling gates. For two inputs, the fidelity kernel is

$$K(x,z)=|\langle\phi(x)|\phi(z)\rangle|^2,\qquad |\phi(x)\rangle=U(x)|0\rangle.$$

Both statevector fidelity and circuit-based fidelity estimation were explored. The latter uses the probability of the all-zero outcome after applying the inverse feature map of one input to the encoded state of another. I then constructed symmetric Gram matrices and used them with a classical SVM solver.

The following experiment compares quantum kernel similarity with a classical RBF kernel along a one-dimensional path through feature space. The quantum kernel exhibits oscillatory behavior for this encoding; this is a difference in similarity geometry, not evidence of quantum advantage.

![Quantum and RBF kernel comparison](figures/kernel_comparison.png)

## 2. Variational quantum circuits

The classifier uses the expectation of a Pauli observable as its prediction. I implemented squared-error loss and parameter updates using finite differences and the parameter-shift rule, then compared exact statevector expectations with finite-shot estimates. For an individual rotation parameter with a suitable Pauli generator,

$$\partial_{\theta_j} f(\theta)=\frac{f(\theta+\frac{\pi}{2}e_j)-f(\theta-\frac{\pi}{2}e_j)}{2}.$$

I compared a two-parameter circuit (Model A) against a four-parameter circuit with a CNOT (Model B). The XOR experiment used four training and four test examples. The saved run reported 100% and 75% test accuracy, respectively. These tiny datasets are useful for studying representation and optimization, not for establishing generalization. A later evaluation cell also contains different predictions, so the result should not be treated as a robust performance estimate.

![XOR decision surfaces](figures/xor_surfaces.png)

The experiments motivated an important distinction: a more expressive circuit is not necessarily easier to optimize.

## 3. Trainability and gradient variance

I investigated gradient statistics for circuits with 2–10 qubits, four layers and 100 random parameter samples per system size. The saved results compare a global observable with a local observable.

| Qubits | Global gradient variance | Local gradient variance |
| ---: | ---: | ---: |
| 2 | 0.120768 | 0.145284 |
| 4 | 0.028321 | 0.102536 |
| 6 | 0.006762 | 0.104952 |
| 8 | 0.001477 | 0.084984 |
| 10 | 0.000232 | 0.101041 |

![Gradient statistics](figures/gradient_variance.png)

In this experiment the global gradient variance decreases strongly with qubit count, while the local gradient variance remains much larger. This illustrates how observable choice can influence trainability and is consistent with barren-plateau-like behavior in the tested architecture; it is not a proof for arbitrary circuits.

## 4. Quantum Fisher Information and Quantum Natural Gradient

I implemented the pure-state quantum Fisher information matrix using numerical state derivatives:

$$F_{ij}=4\operatorname{Re}\left(\langle\partial_i\psi|\partial_j\psi\rangle-\langle\partial_i\psi|\psi\rangle\langle\psi|\partial_j\psi\rangle\right).$$

The regularized QNG update uses the information geometry rather than treating all parameter directions equally:

$$\theta\leftarrow\theta-\eta(F+\lambda I)^{-1}\nabla L.$$

The notebook compares ordinary gradient descent (GD) and QNG for a single-qubit example and a four-parameter VQC. For the latter, the information matrix is averaged over training examples.

![GD and QNG loss comparison](figures/gd_qng.png)

| Saved experiment | GD | QNG |
| --- | ---: | ---: |
| Single-qubit final loss | 0.000391 | 0.000332 |
| Four-parameter VQC test accuracy | 100% | 100% |
| Four-parameter VQC test MSE | 0.0727 | 0.0728 |
| Four-parameter VQC training time (s) | 1.55 | 3.41 |

QNG can account for parameter-space geometry, but estimating the metric introduces computational overhead. These runs do not establish a universal improvement over GD.

I also computed uncentered kernel-target alignment, using binary labels mapped to ±1:

$$A(K,yy^T)=\frac{\langle K,yy^T\rangle_F}{\|K\|_F\|yy^T\|_F}.$$

On the small make_moons experiment, the quantum kernel had alignment 0.2152, test accuracy 80.95%, and an approximately positive-semidefinite Gram matrix (minimum eigenvalue about −6.84 × 10⁻¹⁵, consistent with numerical roundoff). The classical RBF SVM reached 85.71%. Alignment was evaluated, not optimized.

## 5. Practical QML and classical benchmarking

I simulated independent bit-flip readout errors and applied a probability-matrix correction to recover an estimate of the ZZ expectation. With a readout error probability of 0.12 per qubit, the saved experiment gave:

| Estimate | Mean | Standard deviation |
| --- | ---: | ---: |
| Ideal expectation | 0.6595 | — |
| Unmitigated sampling | 0.3802 | 0.0288 |
| Mitigated sampling | 0.6582 | 0.0499 |

![Readout mitigation experiment](figures/readout_mitigation.png)

Mitigation reduced bias in this simulation at the cost of increased sampling variance.

For a separate make_moons benchmark across three random seeds, the recorded mean test accuracies and sample standard deviations were:

| Model | Mean accuracy | Sample SD |
| --- | ---: | ---: |
| Logistic regression | 80.2% | 4.3 percentage points |
| Classical RBF SVM | 95.1% | 2.1 percentage points |
| VQC | 76.5% | 8.6 percentage points |

The classical RBF model performed best in this experiment. The final notebook also implements a train/validation/test workflow for selecting the VQC learning rate, without further tuning on the test set. An optional IBM hardware workflow is included but was not executed for QML.

## 6. Quantum metric collapse and optimization stability

This investigation evolved from my earlier work on quantum Fisher information and QNG. I wanted to understand what happens when the quantum metric becomes nearly singular, how this affects parameter updates, and whether large changes in parameters actually correspond to large changes in the quantum state.

For a single-qubit circuit with consecutive $R_y(\theta)$ and $R_z(\phi)$ rotations, the Fubini–Study metric is

$$
g(\theta,\phi)=\frac{1}{4}
\begin{pmatrix}
1 & 0 \\
0 & \sin^2\theta
\end{pmatrix}.
$$

Here $g$ is the real part of the quantum geometric tensor; for pure states, the quantum Fisher information matrix is $F=4g$. Near the poles of the Bloch sphere, one eigenvalue approaches zero as the azimuthal parameter becomes locally unidentifiable. This is a singularity of the parametrization, not of the Bloch sphere itself.

I compared ordinary GD, unregularized QNG, pseudoinverse QNG and regularized QNG under artificially introduced Gaussian gradient noise. The saved single-qubit experiment gave the following results after 1,000 iterations:

| Optimizer | Final loss | Maximum update direction norm |
| --- | ---: | ---: |
| GD | 3.17 × 10⁻⁶ | 0.250 |
| QNG | 1.37 × 10⁻¹² | 1.84 × 10¹¹ |
| Pseudoinverse QNG | 1.37 × 10⁻¹² | 1.000 |
| Regularized QNG | 9.84 × 10⁻¹³ | 0.962 |

The unregularized QNG produced very large parameter update directions, whereas the pseudoinverse and regularized versions reduced this instability. However, the objective used here is independent of the azimuthal parameter, so the large updates did not necessarily lead to poor convergence.

I also compared the local metric approximation $\sqrt{\Delta\theta^T g\Delta\theta}$ with the exact Fubini–Study distance between quantum states. In particular, large variations in a nearly singular parameter direction need not produce large physical state displacements. The notebook concludes with a preliminary metric-based trust-region step.

This is an ongoing exploratory study (December 2026). The next steps are to investigate phase-sensitive objectives, multi-qubit parametrizations, finite-shot gradient and metric estimation, and adaptive regularization. The existing results demonstrate parameter-space instability in a controlled simulation rather than a new optimization method or a general convergence guarantee.

## Running the notebooks

Use Python 3.10+ with Jupyter and install the main dependencies:

```bash
python -m pip install jupyter numpy scipy matplotlib qiskit qiskit-aer pylatexenc scikit-learn pandas
```

Open the notebooks in order. Some experiments reuse definitions from earlier cells or notebooks. IBM hardware execution is optional and requires `qiskit-ibm-runtime` and your own account credentials. Exact dependency versions have not been locked.

## Limitations and next directions

- These are small-scale simulation experiments; they do not demonstrate quantum computational advantage.
- Shot noise, initialization, circuit architecture and dataset size affect the reported results.
- Future work could include larger multi-seed benchmarks, trainable kernel alignment, more efficient metric estimation and testing on real quantum hardware.
- The metric-collapse experiment uses additive Gaussian gradient noise, not a hardware-derived noise model; its single-qubit objective is insensitive to azimuthal rotations.

Figures and numerical values above are taken from saved notebook outputs, not newly rerun experiments. The notebooks retain intermediate implementations and observations to show the development process.

## Current Research Interests

- Quantum information geometry
- Quantum metric singularities
- Trainability of variational quantum circuits
- Geometry-aware quantum optimization
- Quantum machine learning
