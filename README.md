# LeNet-5 CNN Architecture Demo

A practical implementation of the **LeNet-5 Convolutional Neural Network architecture** using TensorFlow/Keras on the MNIST handwritten digit classification dataset.

The project focuses on understanding the internal structure of a classical CNN, including convolution, average pooling, feature extraction, flattening, and fully connected classification.

---

## Overview

LeNet-5 is one of the foundational CNN architectures introduced by Yann LeCun and collaborators for handwritten digit recognition.

This implementation follows the core architecture of LeNet-5 while adapting the input pipeline for the modern MNIST dataset.

### Architecture

```mermaid
flowchart LR
    A["Input<br/>28 × 28 × 1"]
    B["Zero Padding<br/>32 × 32 × 1"]
    C["Conv2D<br/>6 Filters<br/>5 × 5<br/>tanh"]
    D["Average Pooling<br/>2 × 2<br/>Stride 2"]
    E["Conv2D<br/>16 Filters<br/>5 × 5<br/>tanh"]
    F["Average Pooling<br/>2 × 2<br/>Stride 2"]
    G["Flatten<br/>400"]
    H["Dense<br/>120<br/>tanh"]
    I["Dense<br/>84<br/>tanh"]
    J["Dense<br/>10<br/>softmax"]
    K["Prediction<br/>0–9"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K
```

---

## Dataset

The project uses the **MNIST handwritten digit dataset**.

| Property | Value |
|---|---:|
| Training samples | 60,000 |
| Test samples | 10,000 |
| Image size | 28 × 28 |
| Channels | 1 |
| Classes | 10 |
| Pixel range | 0–255 |

Each image represents a handwritten digit from `0` to `9`.

---

## Data Preprocessing

The original MNIST images have a spatial size of:

```text
28 × 28
```

The LeNet-style implementation uses:

```text
32 × 32 × 1
```

as the CNN input.

The images are therefore:

1. Padded with zeros around the border.
2. Expanded with a channel dimension.
3. Normalized from `0–255` to `0–1`.

### Preprocessing Flow

```mermaid
flowchart LR
    A["MNIST Image<br/>28 × 28"]
    B["Zero Padding<br/>32 × 32"]
    C["Add Channel<br/>32 × 32 × 1"]
    D["Normalization<br/>0–255 → 0–1"]
    E["CNN Input"]

    A --> B --> C --> D --> E
```

---

## CNN Architecture

The network consists of two convolutional stages followed by fully connected layers.

### Layer-by-Layer Structure

| Layer | Configuration | Output Shape |
|---|---|---:|
| Input | MNIST image | 28 × 28 × 1 |
| Zero Padding | Add border | 32 × 32 × 1 |
| Conv2D | 6 filters, 5 × 5, tanh | 28 × 28 × 6 |
| Average Pooling | 2 × 2, stride 2 | 14 × 14 × 6 |
| Conv2D | 16 filters, 5 × 5, tanh | 10 × 10 × 16 |
| Average Pooling | 2 × 2, stride 2 | 5 × 5 × 16 |
| Flatten | — | 400 |
| Dense | 120 neurons, tanh | 120 |
| Dense | 84 neurons, tanh | 84 |
| Output | 10 neurons, softmax | 10 |

---

## Tensor Shape Transformation

One of the main objectives of this project is understanding how the tensor changes as it passes through the network.

```mermaid
flowchart TD
    A["Input<br/>32 × 32 × 1"]
    B["Conv2D<br/>5 × 5 Kernel<br/>6 Filters"]
    C["28 × 28 × 6"]
    D["Average Pooling<br/>2 × 2<br/>Stride 2"]
    E["14 × 14 × 6"]
    F["Conv2D<br/>5 × 5 Kernel<br/>16 Filters"]
    G["10 × 10 × 16"]
    H["Average Pooling<br/>2 × 2<br/>Stride 2"]
    I["5 × 5 × 16"]
    J["Flatten"]
    K["400"]
    L["Dense<br/>120"]
    M["Dense<br/>84"]
    N["Dense<br/>10"]
    O["Softmax"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L --> M --> N --> O
```

---

## Shape Calculations

For a convolution layer using `valid` padding:

```text
Output Size = (Input Size - Kernel Size) / Stride + 1
```

The calculations below show how the spatial dimensions change throughout the network.

### First Convolution

```text
Input:
32 × 32 × 1

Kernel:
5 × 5

Stride:
1

Number of Filters:
6

Calculation:
(32 - 5) / 1 + 1
= 28

Output:
28 × 28 × 6
```

The number of channels changes from `1` to `6` because the layer contains 6 filters.

---

### First Pooling Layer

A `2 × 2` average pooling window with stride `2` is applied.

```text
Input:
28 × 28 × 6

Pooling Window:
2 × 2

Stride:
2

Calculation:
28 / 2
= 14

Output:
14 × 14 × 6
```

The spatial dimensions are reduced by half while the number of feature maps remains `6`.

---

### Second Convolution

```text
Input:
14 × 14 × 6

Kernel:
5 × 5

Stride:
1

Number of Filters:
16

Calculation:
(14 - 5) / 1 + 1
= 10

Output:
10 × 10 × 16
```

The number of feature maps increases from `6` to `16`.

---

### Second Pooling Layer

Again, a `2 × 2` pooling window with stride `2` is applied.

```text
Input:
10 × 10 × 16

Pooling Window:
2 × 2

Stride:
2

Calculation:
10 / 2
= 5

Output:
5 × 5 × 16
```

---

### Flattening

The final feature maps have the shape:

```text
5 × 5 × 16
```

Flattening converts this 3-dimensional representation into a one-dimensional vector.

```text
5 × 5 × 16
= 400
```

Therefore:

```text
Flattened Output:
400
```

### Complete Shape Transformation

```mermaid
flowchart LR
    A["32 × 32 × 1"]
    B["Conv2D<br/>5 × 5<br/>6 Filters"]
    C["28 × 28 × 6"]
    D["Average Pooling<br/>2 × 2<br/>Stride 2"]
    E["14 × 14 × 6"]
    F["Conv2D<br/>5 × 5<br/>16 Filters"]
    G["10 × 10 × 16"]
    H["Average Pooling<br/>2 × 2<br/>Stride 2"]
    I["5 × 5 × 16"]
    J["Flatten"]
    K["400"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K
```

---

## Feature Extraction

The convolutional part of the network progressively extracts increasingly useful representations from the input image.

```mermaid
flowchart LR
    A["Raw Image"]
    B["Low-Level Features<br/>Edges and Local Patterns"]
    C["Intermediate Features<br/>Shapes and Components"]
    D["Compact Representation<br/>5 × 5 × 16"]
    E["Flattened Features<br/>400"]
    F["Classification Layers"]

    A --> B --> C --> D --> E --> F
```

The first convolutional layer learns simple local patterns, while the second convolutional layer combines those patterns into more complex representations.

---

## Convolution and Pooling Flow

```mermaid
flowchart TD
    A["32 × 32 × 1"]
    B["Conv2D<br/>6 Filters"]
    C["28 × 28 × 6"]
    D["Average Pooling<br/>2 × 2"]
    E["14 × 14 × 6"]
    F["Conv2D<br/>16 Filters"]
    G["10 × 10 × 16"]
    H["Average Pooling<br/>2 × 2"]
    I["5 × 5 × 16"]

    A --> B --> C --> D --> E --> F --> G --> H --> I
```

This stage is responsible primarily for **feature extraction**.

---

## Fully Connected Classification

After feature extraction, the `5 × 5 × 16` feature maps are flattened into a vector containing `400` values.

```mermaid
flowchart LR
    A["5 × 5 × 16<br/>Feature Maps"]
    B["Flatten"]
    C["400 Features"]
    D["Dense<br/>120"]
    E["Dense<br/>84"]
    F["Dense<br/>10"]
    G["Softmax"]
    H["Digit 0–9"]

    A --> B --> C --> D --> E --> F --> G --> H
```

The dense layers use the extracted features to perform the final classification.

---

## Parameter Calculation

The model contains **61,706 trainable parameters**.

| Layer | Parameter Calculation | Parameters |
|---|---:|---:|
| Conv2D 1 | `(5 × 5 × 1 × 6) + 6` | 156 |
| Conv2D 2 | `(5 × 5 × 6 × 16) + 16` | 2,416 |
| Dense 1 | `(400 × 120) + 120` | 48,120 |
| Dense 2 | `(120 × 84) + 84` | 10,164 |
| Output | `(84 × 10) + 10` | 850 |
| **Total** | | **61,706** |

Pooling and flattening layers do not contain trainable parameters.

---

## Parameter Distribution

```mermaid
pie title Trainable Parameter Distribution
    "Conv2D Layer 1" : 156
    "Conv2D Layer 2" : 2416
    "Dense Layer 1" : 48120
    "Dense Layer 2" : 10164
    "Output Layer" : 850
```

The majority of the trainable parameters are located in the first fully connected layer because the flattened feature representation contains `400` values that are connected to `120` neurons.

---

## Activation Functions

The convolutional and hidden dense layers use the `tanh` activation function.

```text
tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))
```

Its output range is:

```text
-1 ≤ tanh(z) ≤ 1
```

The final layer uses `softmax` to produce probabilities across the 10 digit classes.

```mermaid
flowchart LR
    A["Neuron Output"]
    B["tanh<br/>Hidden Layers"]
    C["Feature Representation"]
    D["Softmax<br/>Output Layer"]
    E["10 Class Probabilities"]

    A --> B --> C --> D --> E
```

---

## Why Average Pooling?

The original LeNet-5 architecture used average pooling/subsampling.

The pooling operation reduces spatial dimensions while preserving an aggregated representation of the feature maps.

```mermaid
flowchart LR
    A["28 × 28 × 6"]
    B["2 × 2 Average Pooling<br/>Stride 2"]
    C["14 × 14 × 6"]

    A --> B --> C
```

The same process is applied after the second convolution:

```mermaid
flowchart LR
    A["10 × 10 × 16"]
    B["2 × 2 Average Pooling<br/>Stride 2"]
    C["5 × 5 × 16"]

    A --> B --> C
```

---

## Output Layer

The final layer contains 10 neurons, corresponding to the 10 MNIST classes.

```mermaid
flowchart LR
    A["Dense Output<br/>10 Values"]
    B["Softmax"]
    C["Class Probabilities"]
    D["Highest Probability"]
    E["Predicted Digit<br/>0–9"]

    A --> B --> C --> D --> E
```

The output can be interpreted as:

| Neuron | Class |
|---:|---:|
| 0 | Digit 0 |
| 1 | Digit 1 |
| 2 | Digit 2 |
| 3 | Digit 3 |
| 4 | Digit 4 |
| 5 | Digit 5 |
| 6 | Digit 6 |
| 7 | Digit 7 |
| 8 | Digit 8 |
| 9 | Digit 9 |

---

## Training Configuration

| Hyperparameter | Value |
|---|---:|
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Metric | Accuracy |
| Batch Size | 32 |
| Epochs | 10 |

The model was trained using the MNIST training set and evaluated using the test set.

---

## Training Pipeline

```mermaid
flowchart TD
    A["MNIST Dataset"]
    B["Train / Test Split"]
    C["Preprocessing"]
    D["LeNet-5 CNN"]
    E["Forward Propagation"]
    F["Loss Calculation"]
    G["Backpropagation"]
    H["Adam Optimizer"]
    I["Parameter Update"]
    J{"More Epochs?"}
    K["Evaluation"]
    L["Final Prediction"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J
    J -- "Yes" --> E
    J -- "No" --> K --> L
```

---

## Results

After training for 10 epochs, the model achieved approximately:

| Metric | Result |
|---|---:|
| Training Accuracy | ~99.5% |
| Validation/Test Accuracy | ~98.5% |
| Final Recorded Validation Accuracy | **98.47%** |

The results demonstrate that a relatively small classical CNN can achieve strong performance on the MNIST classification task.

---

## Complete Architecture Flow

```mermaid
flowchart TD
    A["MNIST<br/>28 × 28 × 1"]
    B["Zero Padding<br/>32 × 32 × 1"]

    C["Conv2D<br/>6 Filters<br/>5 × 5<br/>tanh"]
    D["28 × 28 × 6"]

    E["Average Pooling<br/>2 × 2<br/>Stride 2"]
    F["14 × 14 × 6"]

    G["Conv2D<br/>16 Filters<br/>5 × 5<br/>tanh"]
    H["10 × 10 × 16"]

    I["Average Pooling<br/>2 × 2<br/>Stride 2"]
    J["5 × 5 × 16"]

    K["Flatten"]
    L["400 Features"]

    M["Dense<br/>120<br/>tanh"]
    N["Dense<br/>84<br/>tanh"]
    O["Dense<br/>10<br/>softmax"]

    P["Prediction<br/>Digit 0–9"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L --> M --> N --> O --> P
```

---

## Project Structure

```text
LeNET_5-CNN-Demo/
│
├── LeNET_5-demo.ipynb
├── README.md
│
└── assets/
    └── lenet5-architecture.png
```

---

## Technologies Used

- Python
- NumPy
- TensorFlow
- Keras
- Jupyter Notebook
- MNIST Dataset

---

