# Optically-Enhanced Convolutional Spiking Neural Network (OECNN)

This repository contains the implementation of an **Optically-Enhanced Convolutional Spiking Neural Network (OECNN)**. This novel architecture integrates physical optical models—specifically Laguerre-Gaussian (LG) vortex modes—into the front end of a Spiking Neural Network (SNN) to enhance feature extraction for medical image classification (MedMNIST).

## 📖 Overview

Standard Convolutional Neural Networks (CNNs) learn filters from scratch. In contrast, **OECNN** leverages physical laws of optics to perform pre-processing in the optical domain (simulated here via FFT). By using **Laguerre-Gaussian (LG) modes**, the network performs edge detection, high-pass filtering, and texture extraction without needing to learn these kernels, leading to faster convergence and better robustness.

The system utilizes a **Time-Multiplexing** strategy: different optical modes (different topological charges $l$ and radial indices $p$) are fed into the SNN at different time steps, allowing the network to integrate multi-scale physical features over time.

## 🔬 Optical Principle: Laguerre-Gaussian Modes

The core of this project is the **Optical Vortex Layer**, which simulates the propagation of light through a spiral phase plate or spatial light modulator.

### 1. The Physics
The transmission function of a Laguerre-Gaussian mode $LG_p^l$ in the spatial frequency domain is defined as:

$$H(u, v) \propto (\frac{\rho \sqrt{2}}{w_0})^{|l|} \cdot L_p^{|l|}(\frac{2\rho^2}{w_0^2}) \cdot \exp(-\frac{\rho^2}{w_0^2}) \cdot \exp(i \cdot l \cdot \phi)$$

Where:
- $\rho, \phi$: Polar coordinates in the frequency domain.
- $l$: Topological charge (controls the "twist" of the light, acting as an edge detector).
- $p$: Radial index (controls the number of rings, acting as a texture extractor).
- $w_0$: The beam waist radius (a **learnable parameter** in our layer).
- $L_p^{|l|}$: Associated Laguerre polynomials.

### 2. Mechanism in Deep Learning
1.  **FFT:** The input image is converted to the frequency domain via Fast Fourier Transform.
2.  **Filtering:** The frequency spectrum is multiplied by the generated LG filter.
3.  **IFFT:** The result is converted back to the spatial domain.
4.  **Intensity:** We take the magnitude of the complex field to get the intensity image.

This process mathematically simulates an optical 4f correlator system. For example, a mode with $(l=1, p=0)$ acts as an isotropic edge detector (similar to a Sobel or Laplacian operator but physically realizable).

## 📂 File Structure

### 1. Core Modules
* **`OpticalVortexLayer.py`**
    * **Description:** Implements the physics simulation. It inherits from `torch.nn.Module`.
    * **Key Functionality:** Generates Laguerre-Gaussian filters on the fly. It contains the learnable parameter `w0` (waist radius) and handles the differentiable FFT/IFFT pipeline.

* **`SNN_main_demo.py`**
    * **Description:** The full implementation of the **OECNN** model.
    * **Key Functionality:** * Uses `spikingjelly` for the SNN backbone.
        * Implements **Time-Multiplexing**: At time step $t$, it selects a specific optical configuration $(l, p)$ from a predefined list (e.g., Low-pass $\to$ Edge $\to$ Texture).
        * Fuses the raw image and the optical feature before feeding them into the spiking neurons.

* **`SNN_main_demo_small.py`**
    * **Description:** A lightweight version of the OECNN.
    * **Key Functionality:** Reduces the number of channels and parameters in the classification head. Useful for smaller datasets or faster debugging.

* **`Pure_SNN_main_demo.py`**
    * **Description:** The **Baseline** model (Pure SNN).
    * **Key Functionality:** An identical SNN backbone *without* the optical layer. It receives the same raw image at every time step. This serves as the control group to prove the efficacy of the optical enhancement.

### 2. Training Scripts
* **`Pure_train.py`**
    * **Description:** The primary unified training script for comparative analysis.
    * **Usage:** Can train either the proposed `oecnn` or the baseline `pure` model.
    * **Features:** Handles optimizer settings (ensuring `w0` is not decayed) and supports MedMNIST dataset loading.

* **`train.py`**
    * **Description:** A specialized training script for the small model (`SNN_main_demo_small`).
    * **Features:** Optimized for the lightweight architecture, includes validation set evaluation and specific data augmentation.

## 🚀 Usage

### Requirements
* Python 3.8+
* PyTorch
* SpikingJelly (`pip install spikingjelly`)
* MedMNIST (`pip install medmnist`)
* scikit-learn

### Training the Proposed OECNN
To train the optically enhanced model on the `pathmnist` dataset:

```bash
python Pure_train.py --model oecnn --data pathmnist --bs 128 --epochs 100
````

### Training the Baseline (Pure SNN)

To train the baseline for comparison:

```bash
python Pure_train.py --model pure --data pathmnist --bs 128 --epochs 100
```

### Training the Small Model

To train the lightweight version:

```bash
python train.py --data pathmnist --T 6
```

## 📊 Performance Note

The **OECNN** typically outperforms the **PureSNN** because the optical layer creates distinct, physically meaningful views of the data at every time step. This allows the SNN to integrate information not just over time, but over "physical modes," significantly enriching the spatiotemporal feature space.

```
```
